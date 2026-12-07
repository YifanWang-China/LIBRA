"""Privacy-safe Synthetic Multi-Window ICU Ward Blood-Stewardship & Safety Audit Demo.

Demonstrates LIBRA's clinical workflow without any patient-level data:
  - 4 always-observed bedside vitals (cols 0..3, zero acquisition cost, present at B=0.00).
  - 4 unequal-cost organ laboratory panels (cols 4..11: Blood Gas 0.95 ml, Chemistry/Renal 3.50 ml,
    CBC 2.00 ml, Coagulation/Inflammation 2.70 ml; routine full = 9.15 ml/window).
  - Two-round Lagrangian ward allocation across B in {0.0, 0.5, 1.0, 2.0}.
  - Validation-locked tau_90 sensitivity audit on the spared zero-panel subpopulation (O_i = emptyset).
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
import torch

from libra.datasets import _fit_transforms
from libra.mnar import CausalMNARBenchmark, _fit_predictor_core, fit_libra_policy_108

PANEL_NAMES = ("BloodGas", "Chemistry_Renal", "CBC", "Coag_Inflamm")
PANEL_COSTS = np.array([1.00, 1.25, 1.00, 1.50], dtype=np.float32)
PANEL_BLOOD_ML = np.array([0.95, 3.50, 2.00, 2.70], dtype=np.float32)


def _generate_synthetic_icu_ward(n_train: int = 4000, n_val: int = 1200, n_test: int = 2000, seed: int = 42) -> CausalMNARBenchmark:
    rng = np.random.default_rng(seed)
    n_tot = n_train + n_val + n_test

    u_lat = rng.normal(0.0, 1.0, size=n_tot).astype(np.float32)
    x = rng.normal(0.0, 1.0, size=(n_tot, 12)).astype(np.float32)
    x[:, 0] = 0.95 * u_lat + rng.normal(0.0, 0.55, size=n_tot)
    x[:, 1] = -0.65 * u_lat + rng.normal(0.0, 0.70, size=n_tot)

    logit_y = 1.05 * x[:, 0] - 0.65 * x[:, 1] + 1.25 * x[:, 4] + 1.15 * x[:, 6] + 0.60 * x[:, 8] - 1.45
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-logit_y)), size=n_tot).astype(np.int64)

    m = np.ones((n_tot, 12), dtype=np.float32)
    for pi, cols in enumerate([(4, 5), (6, 7), (8, 9), (10, 11)]):
        p_ord = 1.0 / (1.0 + np.exp(-(0.8 * u_lat - 0.2 * pi)))
        ordered = rng.binomial(1, p_ord).astype(np.float32)
        for c in cols:
            m[:n_train + n_val, c] = ordered[:n_train + n_val]

    X_t = torch.from_numpy(x * m)
    Y_t = torch.from_numpy(y)
    M_t = torch.from_numpy(m)
    tr, va, te = slice(0, n_train), slice(n_train, n_train + n_val), slice(n_train + n_val, n_tot)
    s_tr, s_va, s_te, c_tr, c_va, c_te = _fit_transforms(X_t[tr], X_t[va], X_t[te], M_t[tr], M_t[va], M_t[te], 12, 0, seed)
    M_do = torch.ones_like(X_t)

    groups = ((4, 5), (6, 7), (8, 9), (10, 11))
    return CausalMNARBenchmark(
        name="synthetic_icu_ward",
        alpha=0.8,
        seed=seed,
        metric="auroc",
        num_free=4,
        num_total=12,
        num_groups=4,
        groups=groups,
        costs=PANEL_COSTS,
        max_budget=2,
        true_diag_groups=(0, 1),
        spurious_groups=(),
        X_train_std=s_tr,
        X_val_std=s_va,
        X_train_cdf=c_tr,
        X_val_cdf=c_va,
        M_train_obs=M_t[tr],
        M_val_obs=M_t[va],
        y_train=Y_t[tr],
        y_val=Y_t[va],
        X_test_obs_std=s_te,
        X_test_obs_cdf=c_te,
        M_test_obs=M_t[te],
        X_test_true_std=s_te,
        X_test_true_cdf=c_te,
        M_test_do=M_do[te],
        y_test=Y_t[te],
        X_clean_train_std=s_tr,
        X_clean_val_std=s_va,
        X_clean_test_std=s_te,
        X_clean_train_cdf=c_tr,
        X_clean_val_cdf=c_va,
        X_clean_test_cdf=c_te,
        M_clean_train=M_t[tr],
        M_clean_val=M_t[va],
    )


@torch.no_grad()
def _allocate_ward_two_round(agent, xs: torch.Tensor, xc: torch.Tensor, mt: torch.Tensor, bm: CausalMNARBenchmark, budget: float):
    n_win, n_feat = xs.shape
    ng = bm.num_groups
    device = xs.device
    mg_av = torch.ones((n_win, ng), device=device)
    mg_acq = torch.zeros((n_win, ng), device=device)

    def mg_to_mf(mg: torch.Tensor) -> torch.Tensor:
        mf = torch.zeros((n_win, n_feat), device=device)
        mf[:, :bm.num_free] = mt[:, :bm.num_free]
        for gi, cols in enumerate(bm.groups):
            mf[:, cols] = mg[:, gi:gi + 1] * mt[:, cols]
        return mf

    if budget <= 0.0:
        return agent.predict_proba(xs, xc, mg_to_mf(mg_acq)), mg_acq, 0.0

    total_cap = float(budget) * float(n_win)
    costs_np = np.asarray(PANEL_COSTS, dtype=np.float64)

    def greedy_knapsack(sc_np: np.ndarray, elig_np: np.ndarray, cap: float, one_per_row: bool) -> tuple[list[tuple[int, int]], float]:
        rows, cols = np.nonzero(elig_np > 0.5)
        if len(rows) == 0 or cap <= 0.0:
            return [], 0.0
        order = np.argsort(-(sc_np[rows, cols] / costs_np[cols]), kind="mergesort")
        spent, picks, used_r = 0.0, [], set()
        for idx in order:
            r, c = int(rows[idx]), int(cols[idx])
            if one_per_row and r in used_r:
                continue
            cg = float(costs_np[c])
            if spent + cg <= cap + 1e-9:
                picks.append((r, c))
                spent += cg
                if one_per_row:
                    used_r.add(r)
        return picks, spent

    if budget < 0.75:
        sc1, _ = agent.score_groups(xs, xc, mg_to_mf(mg_acq), mg_acq, mg_av, rem_steps=1)
        picks, spent = greedy_knapsack(sc1.cpu().numpy(), (1.0 - mg_acq).cpu().numpy(), total_cap, one_per_row=True)
        for r, c in picks:
            mg_acq[r, c] = 1.0
        return agent.predict_proba(xs, xc, mg_to_mf(mg_acq)), mg_acq, spent / float(n_win)

    sc_r1, _ = agent.score_groups(xs, xc, mg_to_mf(mg_acq), mg_acq, mg_av, rem_steps=2)
    picks1, spent1 = greedy_knapsack(sc_r1.cpu().numpy(), (1.0 - mg_acq).cpu().numpy(), 0.55 * total_cap, one_per_row=True)
    for r, c in picks1:
        mg_acq[r, c] = 1.0

    sc_r2, _ = agent.score_groups(xs, xc, mg_to_mf(mg_acq), mg_acq, mg_av, rem_steps=1)
    picks2, spent2 = greedy_knapsack(sc_r2.cpu().numpy(), (1.0 - mg_acq).cpu().numpy(), max(0.0, total_cap - spent1), one_per_row=False)
    for r, c in picks2:
        mg_acq[r, c] = 1.0
    return agent.predict_proba(xs, xc, mg_to_mf(mg_acq)), mg_acq, (spent1 + spent2) / float(n_win)


def run_synthetic_clinical_stewardship_demo(
    device: torch.device | None = None,
    seed: int = 42,
    epochs_pred: int = 35,
    epochs_policy: int = 20,
) -> dict:
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bm = _generate_synthetic_icu_ward(seed=seed)

    pred = _fit_predictor_core(
        bm.X_train_std.to(dev), bm.X_train_cdf.to(dev), bm.M_train_obs.to(dev), bm.y_train.to(dev),
        bm.X_val_std.to(dev), bm.X_val_cdf.to(dev), bm.M_val_obs.to(dev), bm.y_val.to(dev),
        bm, seed=seed, device=dev, epochs=epochs_pred,
    )
    agent = fit_libra_policy_108(pred, bm, seed=seed, device=dev, deconfound=True, epochs=epochs_policy)

    xv_s, xv_c, mv = bm.X_val_std.to(dev), bm.X_val_cdf.to(dev), bm.M_val_obs.to(dev)
    yv = bm.y_val.numpy()
    p_val_full = agent.predict_proba(xv_s, xv_c, mv)[:, 1].cpu().numpy()
    tau_90 = float(np.percentile(p_val_full[yv == 1], 10.0))

    xs, xc, mt = bm.X_test_true_std.to(dev), bm.X_test_true_cdf.to(dev), bm.M_test_do.to(dev)
    yt = bm.y_test.numpy()
    p_full_te = agent.predict_proba(xs, xc, mt)[:, 1].cpu().numpy()
    full_auroc = float(roc_auc_score(yt, p_full_te))
    routine_ml = float(PANEL_BLOOD_ML.sum())

    budget_rows = []
    for b in (0.0, 0.5, 1.0, 2.0):
        probs, mg_acq, avg_cost = _allocate_ward_two_round(agent, xs, xc, mt, bm, budget=b)
        p1 = probs[:, 1].cpu().numpy()
        mg_np = mg_acq.cpu().numpy()
        blood_ml = float((mg_np @ PANEL_BLOOD_ML).mean())
        spared_mask = mg_np.sum(axis=1) == 0
        spared_pct = float(spared_mask.mean() * 100.0)
        missed_libra_1k = float(((p1[spared_mask] < tau_90) & (yt[spared_mask] == 1)).sum() * 1000.0 / max(1, spared_mask.sum())) if spared_mask.any() else 0.0
        missed_oracle_1k = float(((p_full_te[spared_mask] < tau_90) & (yt[spared_mask] == 1)).sum() * 1000.0 / max(1, spared_mask.sum())) if spared_mask.any() else 0.0

        budget_rows.append({
            "budget": b,
            "auroc": float(roc_auc_score(yt, p1)),
            "auprc": float(average_precision_score(yt, p1)),
            "brier": float(brier_score_loss(yt, p1)),
            "avg_cost": float(avg_cost),
            "blood_ml": blood_ml,
            "blood_reduction_pct": float(100.0 * (1.0 - blood_ml / routine_ml)),
            "spared_pct": spared_pct,
            "spared_missed_per_1k_libra": missed_libra_1k,
            "spared_missed_per_1k_oracle": missed_oracle_1k,
        })

    return {
        "full_oracle_auroc": full_auroc,
        "routine_blood_ml": routine_ml,
        "tau_90": tau_90,
        "budgets": budget_rows,
    }
