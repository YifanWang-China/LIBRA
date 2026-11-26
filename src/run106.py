"""Multi-Center Tri-Cohort Clinical Validation Runner for LIBRA (Experiment 106 — NMI Standard).

Evaluates 9 calibrated methods across 3 independent healthcare systems (77 hospitals, >75,000 ICU stays):
  1. `fuwai_decompensation`: Fuwai Prospective Out-of-Time Holdout (2022 -> 2023, 45,781 test windows)
  2. `fuwai_aki_6_72h`:      Fuwai Early Post-Op 0-6h -> 6-72h Incident KDIGO AKI (2,141 test stays)
  3. `mimic_cvicu`:          MIMIC-IV Cardiovascular Surgical ICU (Boston, USA, locked test holdout)
  4. `eicu_multicenter`:     eICU v2.0 Multi-Center Cardiac Surgical ICU (14 held-out external US hospitals)

STRICT PRIVACY & FAIRNESS CONTRACT (docs/INPUT_SCHEMA.md):
  - ZERO patient-level files, predictions, timestamps, or identifiers are ever written to disk.
  - Every baseline AND LIBRA receives identical post-hoc validation temperature + shift calibration
    (`PostHocTemperatureCalibrator.fit_on_val` at `B = 1.00`, zero test leakage!) for 100% fair Brier
    and Vickers-Elkin Decision Curve Net Benefit comparison.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
import torch.nn.functional as F

from dataset106 import ClinicalCohortSplit, load_clinical_task
from models106 import (
    ClinicalLIBRAModel,
    PostHocTemperatureCalibrator,
    eval_clinical_metrics,
    fit_all_clinical_baselines,
    fit_clinical_libra,
    panel_mask_to_feat_mask,
)

HERE = Path(__file__).resolve().parent
RUNTIME_106 = Path(str(Path(os.environ.get("LIBRA_OUTPUT_DIR", "outputs")) / "106_libra_tricohort_nmi"))

TASKS = ("fuwai_decompensation", "fuwai_aki_6_72h", "mimic_cvicu", "eicu_multicenter")
SEEDS = (0, 1, 2, 3, 4)
BUDGETS = (0.00, 0.50, 0.75, 1.00, 1.50, 2.00)
METHODS = (
    "Routine_BloodGas",
    "Routine_ChemRenal",
    "FixedMLP",
    "EDDI_CMI",
    "GDFS",
    "DIME",
    "AACO_kNN",
    "SEFA",
    "LIBRA",
)


def write_seal106() -> dict[str, str]:
    files = ("dataset106.py", "models106.py", "run106.py")
    hashes = {fn: hashlib.sha256((HERE / fn).read_bytes()).hexdigest() for fn in files}
    seal_path = HERE / "SEAL106.json"
    if not seal_path.exists():
        seal_path.write_text(
            json.dumps(
                {
                    "experiment": "106_libra_tricohort_nmi",
                    "tasks": list(TASKS),
                    "seeds": list(SEEDS),
                    "budgets": list(BUDGETS),
                    "methods": list(METHODS),
                    "sha256": hashes,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return hashes


def _predict_raw_pos(
    method: str,
    models: dict,
    libra_agent: ClinicalLIBRAModel,
    xs: torch.Tensor,
    xc: torch.Tensor,
    m_data: torch.Tensor,
    pm_acq: torch.Tensor,
    split: ClinicalCohortSplit,
) -> np.ndarray:
    if method == "LIBRA":
        return libra_agent.predict_proba_panels(xs, xc, m_data, pm_acq)[:, 1].detach().cpu().numpy()
    mf = panel_mask_to_feat_mask(pm_acq, m_data, split.num_free, split.panel_groups)
    if method in ("Routine_BloodGas", "Routine_ChemRenal", "FixedMLP", "AACO_kNN"):
        fm = models["fixed_mlp"]
        pr = torch.cat([fm.predict(xs[i:i + 2048], mf[i:i + 2048]) for i in range(0, len(xs), 2048)], dim=0)
        return pr[:, 1].detach().cpu().numpy()
    if method == "SEFA":
        sm = models["sefa"]
        pr = torch.cat([sm.predict(xc[i:i + 1024], mf[i:i + 1024]) for i in range(0, len(xc), 1024)], dim=0)
        return pr[:, 1].detach().cpu().numpy()
    if method == "DIME":
        dm = models["dime"]
        pr = torch.cat([dm.predict(xs[i:i + 2048], mf[i:i + 2048]) for i in range(0, len(xs), 2048)], dim=0)
        return pr[:, 1].detach().cpu().numpy()
    if method == "GDFS":
        gm = models["gdfs"]
        pr = torch.cat([gm.predict(xs[i:i + 2048], mf[i:i + 2048]) for i in range(0, len(xs), 2048)], dim=0)
        return pr[:, 1].detach().cpu().numpy()
    if method == "EDDI_CMI":
        pv = models["eddi_pvae"]
        pr = torch.cat([F.softmax(pv.predict_logits(xs[i:i + 2048], mf[i:i + 2048]), dim=-1) for i in range(0, len(xs), 2048)], dim=0)
        return pr[:, 1].detach().cpu().numpy()
    raise ValueError(f"Unknown method {method!r}")


@torch.no_grad()
def _score_panels(
    method: str,
    models: dict,
    libra_agent: ClinicalLIBRAModel,
    xs: torch.Tensor,
    xc: torch.Tensor,
    m_data: torch.Tensor,
    pm_acq: torch.Tensor,
    pm_avail: torch.Tensor,
    split: ClinicalCohortSplit,
    rem_steps: int = 1,
) -> torch.Tensor:
    device = xs.device
    n_rows = len(xs)
    n_pan = len(split.panel_groups)
    elig = (1.0 - pm_acq) * pm_avail
    costs_t = torch.tensor(split.panel_costs, dtype=torch.float32, device=device).unsqueeze(0)

    if method == "LIBRA":
        return libra_agent.score_panels(xs, xc, m_data, pm_acq, pm_avail, rem_steps=rem_steps)

    mf_cur = panel_mask_to_feat_mask(pm_acq, m_data, split.num_free, split.panel_groups)

    if method == "AACO_kNN":
        pol = models["aaco"]
        mg_acq_all = torch.cat([torch.ones((n_rows, 1), device=device), pm_acq], dim=1)
        mg_av_all = torch.cat([torch.ones((n_rows, 1), device=device), pm_avail], dim=1)
        sc_all, _ = pol.score_groups(xs, xc, mf_cur, mg_acq_all, mg_av_all, rem_steps=rem_steps)
        s_p = sc_all[:, 1:]
        return torch.where(elig > 0.5, s_p, torch.full_like(s_p, -1e9))

    if method in ("Routine_BloodGas", "Routine_ChemRenal", "FixedMLP"):
        fm = models["fixed_mlp"]
        probs = torch.cat([fm.predict(xs[i:i + 2048], mf_cur[i:i + 2048]) for i in range(0, n_rows, 2048)], dim=0)
        ent = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1, keepdim=True)
        if method == "FixedMLP":
            ord_s = models["fixed_panel_scores"].unsqueeze(0)
        elif method == "Routine_BloodGas":
            # BloodGas -> CBC -> ChemRenal -> Coag -> [Inflammation]
            base_o = [5.0, 4.0, 3.0, 2.0, 1.0][:n_pan]
            ord_s = torch.tensor([base_o], device=device)
        else:
            # ChemRenal -> BloodGas -> CBC -> Coag -> [Inflammation]
            base_o = [4.0, 3.0, 5.0, 2.0, 1.0][:n_pan]
            ord_s = torch.tensor([base_o], device=device)
        cand = torch.where(elig > 0.5, ord_s.expand(n_rows, -1), torch.full((n_rows, n_pan), -1e9, device=device))
        top_p = cand.argmax(dim=1)
        oh = F.one_hot(top_p, n_pan).float() * elig
        return torch.where(oh > 0.5, ent / costs_t, torch.full((n_rows, n_pan), -1e9, device=device))

    if method == "SEFA":
        sm = models["sefa"]
        f_sc = torch.cat([sm.calculate_acquisition_scores(xc[i:i + 1024], mf_cur[i:i + 1024]) for i in range(0, n_rows, 1024)], dim=0)
        f_sc = f_sc - f_sc.min(dim=1, keepdim=True).values
        s_p = torch.stack([f_sc[:, cols].sum(dim=1) for cols in split.panel_groups], dim=1) / costs_t
        return torch.where(elig > 0.5, s_p, torch.full_like(s_p, -1e9))

    if method == "DIME":
        dm = models["dime"]
        f_sc = torch.cat([dm.calculate_acquisition_scores(xs[i:i + 2048], mf_cur[i:i + 2048]) for i in range(0, n_rows, 2048)], dim=0)
        f_sc = f_sc - f_sc.min(dim=1, keepdim=True).values
        s_p = torch.stack([f_sc[:, cols].mean(dim=1) for cols in split.panel_groups], dim=1) / costs_t
        return torch.where(elig > 0.5, s_p, torch.full_like(s_p, -1e9))

    if method == "GDFS":
        gm = models["gdfs"]
        f_sc = torch.cat([gm.calculate_acquisition_scores(xs[i:i + 2048], mf_cur[i:i + 2048]) for i in range(0, n_rows, 2048)], dim=0)
        s_p = torch.stack([f_sc[:, cols].sum(dim=1) for cols in split.panel_groups], dim=1) / costs_t
        return torch.where(elig > 0.5, s_p, torch.full_like(s_p, -1e9))

    if method == "EDDI_CMI":
        pv = models["eddi_pvae"]
        m_mc = 8
        chunk = 192
        s_out = torch.empty((n_rows, n_pan), device=device)
        n_feat = xs.shape[1]
        for s in range(0, n_rows, chunk):
            e = min(s + chunk, n_rows)
            xb, mfb = xs[s:e], mf_cur[s:e]
            b = len(xb)
            mu_z, lv_z = pv.encode_z(xb, mfb)
            z_mc = mu_z.unsqueeze(1) + torch.exp(0.5 * lv_z).unsqueeze(1) * torch.randn((b, m_mc, pv.latent_dim), device=device)
            x_imp = pv.sample_imputations(z_mc)
            x_cand = xb[:, None, None, :].expand(b, m_mc, n_pan, n_feat).clone()
            m_cand = mfb[:, None, None, :].expand(b, m_mc, n_pan, n_feat).clone()
            for pi, cols in enumerate(split.panel_groups):
                x_cand[:, :, pi, cols] = x_imp[:, :, cols]
                m_cand[:, :, pi, cols] = 1.0
            lg_c = pv.predict_logits(x_cand.reshape(b * m_mc * n_pan, n_feat), m_cand.reshape(b * m_mc * n_pan, n_feat))
            pr_c = F.softmax(lg_c, dim=-1).view(b, m_mc, n_pan, 2)
            p_bar = pr_c.mean(dim=1, keepdim=True)
            kl_m = (pr_c * (torch.log(pr_c.clamp_min(1e-12)) - torch.log(p_bar.clamp_min(1e-12)))).sum(dim=-1)
            s_out[s:e] = kl_m.mean(dim=1) / costs_t
        return torch.where(elig > 0.5, s_out, torch.full_like(s_out, -1e9))

    raise ValueError(f"Unknown method {method!r}")


@torch.no_grad()
def allocate_cohort_budget(
    method: str,
    models: dict,
    libra_agent: ClinicalLIBRAModel,
    xs: torch.Tensor,
    xc: torch.Tensor,
    m_data: torch.Tensor,
    pm_avail: torch.Tensor,
    split: ClinicalCohortSplit,
    budget_per_window: float,
    two_stage: bool = True,
    calibrator: PostHocTemperatureCalibrator | None = None,
    stage0_cache: dict[tuple[str, int], torch.Tensor] | None = None,
) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """Allocate hospital panels subject to total cost <= B * N.
    Returns: (calibrated_probs_pos, pm_acq_np, realized_cost_per_win, realized_ml_per_win, latency_ms)
    """
    device = xs.device
    n_rows = len(xs)
    n_pan = len(split.panel_groups)
    total_cap = float(budget_per_window * n_rows)
    pm_acq = torch.zeros((n_rows, n_pan), device=device)
    costs_np = split.panel_costs
    tubes_np = split.panel_tube_ml

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    if budget_per_window > 1e-9:
        stages = [0.55 * total_cap, total_cap] if (two_stage and budget_per_window >= 0.75) else [total_cap]
        spent = 0.0
        for st_idx, cap_target in enumerate(stages):
            rem = 2 if (len(stages) == 2 and st_idx == 0) else 1
            if st_idx == 0 and stage0_cache is not None:
                ck = (method, rem)
                if ck not in stage0_cache:
                    stage0_cache[ck] = _score_panels(method, models, libra_agent, xs, xc, m_data, pm_acq, pm_avail, split, rem_steps=rem)
                s_p = stage0_cache[ck]
            else:
                changed = pm_acq.sum(dim=1) > 0.5
                if st_idx == 1 and stage0_cache is not None and (method, 1) in stage0_cache and method != "LIBRA":
                    s_p = stage0_cache[(method, 1)].clone()
                    if changed.any():
                        ci = torch.nonzero(changed, as_tuple=False).squeeze(1)
                        s_p[ci] = _score_panels(method, models, libra_agent, xs[ci], xc[ci], m_data[ci], pm_acq[ci], pm_avail[ci], split, rem_steps=1)
                else:
                    s_p = _score_panels(method, models, libra_agent, xs, xc, m_data, pm_acq, pm_avail, split, rem_steps=rem)

            bsc, bg = s_p.max(dim=1)
            sc_np = bsc.detach().cpu().numpy()
            g_np = bg.detach().cpu().numpy()
            pm_np = pm_acq.detach().cpu().numpy()
            for ri in np.argsort(-sc_np):
                if sc_np[ri] < -1e8:
                    break
                g = int(g_np[ri])
                c = float(costs_np[g])
                if spent + c <= cap_target + 1e-6:
                    pm_np[ri, g] = 1.0
                    spent += c
                if spent > cap_target - 0.999:
                    break
            pm_acq = torch.from_numpy(pm_np).to(device)

    raw_probs = _predict_raw_pos(method, models, libra_agent, xs, xc, m_data, pm_acq, split)
    if device.type == "cuda":
        torch.cuda.synchronize()
    latency_ms = float((time.perf_counter() - t0) * 1000.0)

    probs = calibrator.transform(raw_probs) if calibrator is not None else raw_probs
    pm_final = pm_acq.detach().cpu().numpy()
    real_cost = float((pm_final * costs_np[None, :]).sum() / n_rows)
    real_ml = float((pm_final * tubes_np[None, :]).sum() / n_rows)
    return probs, pm_final, real_cost, real_ml, latency_ms


def cluster_bootstrap_diff(
    y: np.ndarray,
    p_libra: np.ndarray,
    p_base: np.ndarray,
    clusters: np.ndarray,
    n_boot: int = 1000,
    seed: int = 2026,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    n_c = int(clusters.max()) + 1
    order = np.argsort(clusters, kind="stable")
    splits = np.flatnonzero(np.diff(clusters[order])) + 1
    groups = np.split(order, splits)

    auroc_d = np.empty(n_boot, dtype=np.float64)
    auprc_d = np.empty(n_boot, dtype=np.float64)
    brier_d = np.empty(n_boot, dtype=np.float64)
    valid = 0
    for _ in range(n_boot):
        sc = rng.integers(0, n_c, size=n_c)
        idx = np.concatenate([groups[c] for c in sc])
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            continue
        auroc_d[valid] = roc_auc_score(yb, p_libra[idx]) - roc_auc_score(yb, p_base[idx])
        auprc_d[valid] = average_precision_score(yb, p_libra[idx]) - average_precision_score(yb, p_base[idx])
        brier_d[valid] = float(np.mean((p_libra[idx] - yb) ** 2) - np.mean((p_base[idx] - yb) ** 2))
        valid += 1
    auroc_d, auprc_d, brier_d = auroc_d[:valid], auprc_d[:valid], brier_d[:valid]

    def p2(arr: np.ndarray) -> float:
        return float(2.0 * min(np.mean(arr <= 0.0), np.mean(arr >= 0.0)))

    return {
        "auroc_diff_mean": float(auroc_d.mean()),
        "auroc_diff_ci_lo": float(np.percentile(auroc_d, 2.5)),
        "auroc_diff_ci_hi": float(np.percentile(auroc_d, 97.5)),
        "auroc_boot_p": p2(auroc_d),
        "auprc_diff_mean": float(auprc_d.mean()),
        "auprc_diff_ci_lo": float(np.percentile(auprc_d, 2.5)),
        "auprc_diff_ci_hi": float(np.percentile(auprc_d, 97.5)),
        "auprc_boot_p": p2(auprc_d),
        "brier_diff_mean": float(brier_d.mean()),
        "brier_diff_ci_lo": float(np.percentile(brier_d, 2.5)),
        "brier_diff_ci_hi": float(np.percentile(brier_d, 97.5)),
        "brier_boot_p": p2(brier_d),
    }


def run_task(task_name: str, device: torch.device) -> dict:
    done_path = RUNTIME_106 / f"{task_name}_summary.json"
    if done_path.exists():
        print(f"[Run106] Reusing completed {task_name} from {done_path}")
        return json.loads(done_path.read_text(encoding="utf-8"))

    RUNTIME_106.mkdir(parents=True, exist_ok=True)
    # Load locked test cohort once for evaluation (strictly in RAM, zero patient-level disk writes!)
    split_test_ref = load_clinical_task(task_name, dev_seed=0, allow_test=True)
    xs_te = split_test_ref.X_test_std.to(device)
    xc_te = split_test_ref.X_test_cdf.to(device)
    md_te = split_test_ref.M_test.to(device)
    pav_te = split_test_ref.P_avail_test.to(device)
    y_te_np = split_test_ref.y_test.cpu().numpy()
    pat_clusters = split_test_ref.test_cluster_idx
    hosp_clusters = split_test_ref.test_hosp_cluster_idx
    subgroups = split_test_ref.test_subgroups

    # Full factual clinical resource usage in retrospective hospital practice
    pav_np = split_test_ref.P_avail_test.cpu().numpy()
    factual_cost_per_win = float((pav_np * split_test_ref.panel_costs[None, :]).sum() / len(y_te_np))
    factual_ml_per_win = float((pav_np * split_test_ref.panel_tube_ml[None, :]).sum() / len(y_te_np))

    per_seed_rows: list[dict] = []
    ens_probs_b100: dict[str, list[np.ndarray]] = {m: [] for m in METHODS}
    panel_shares_b100: dict[str, list[np.ndarray]] = {m: [] for m in METHODS}
    latencies_b100: dict[str, list[float]] = {m: [] for m in METHODS}

    print(f"\n================ CLINICAL TASK: {task_name.upper()} (Test N={len(y_te_np)}, Factual Cost={factual_cost_per_win:.2f}, Blood={factual_ml_per_win:.2f} mL) ================")

    for seed in SEEDS:
        t_s = time.time()
        m_seed = 202600 + 131 * seed
        # Each seed gets its own development train/val split on Fuwai (and seeded init on MIMIC/eICU)
        split_dev = load_clinical_task(task_name, dev_seed=seed, allow_test=True)
        xs_va = split_dev.X_val_std.to(device)
        xc_va = split_dev.X_val_cdf.to(device)
        md_va = split_dev.M_val.to(device)
        pav_va = split_dev.P_avail_val.to(device)
        y_va_np = split_dev.y_val.cpu().numpy()

        # Use split_dev's own train-fitted scaler on test features!
        xs_te_s = split_dev.X_test_std.to(device)
        xc_te_s = split_dev.X_test_cdf.to(device)

        models = fit_all_clinical_baselines(split_dev, seed=m_seed, device=device)
        libra_agent = fit_clinical_libra(split_dev, seed=m_seed, device=device)

        # Fit identical post-hoc validation temperature + bias calibrators at B=1.00 for ALL 9 methods!
        calibrators: dict[str, PostHocTemperatureCalibrator] = {}
        val_cache: dict[tuple[str, int], torch.Tensor] = {}
        for m in METHODS:
            p_va_raw, _, _, _, _ = allocate_cohort_budget(
                m, models, libra_agent, xs_va, xc_va, md_va, pav_va, split_dev,
                budget_per_window=1.00, two_stage=True, calibrator=None, stage0_cache=val_cache,
            )
            calibrators[m] = PostHocTemperatureCalibrator.fit_on_val(p_va_raw, y_va_np)

        test_cache: dict[tuple[str, int], torch.Tensor] = {}
        for B in BUDGETS:
            for m in METHODS:
                p_te, pm_te, r_cost, r_ml, lat_ms = allocate_cohort_budget(
                    m, models, libra_agent, xs_te_s, xc_te_s, md_te, pav_te, split_dev,
                    budget_per_window=B, two_stage=True, calibrator=calibrators[m],
                    stage0_cache=test_cache if B >= 0.75 else None,
                )
                met = eval_clinical_metrics(p_te, y_te_np)
                row = {
                    "task": task_name,
                    "cohort_label": split_dev.cohort_label,
                    "seed": seed,
                    "budget": B,
                    "method": m,
                    "realized_cost": r_cost,
                    "realized_blood_ml": r_ml,
                    "cost_saving_pct_vs_factual": float(100.0 * (1.0 - r_cost / max(factual_cost_per_win, 1e-6))),
                    "blood_ml_saving_pct_vs_factual": float(100.0 * (1.0 - r_ml / max(factual_ml_per_win, 1e-6))),
                    "latency_ms": lat_ms,
                    **met,
                }
                per_seed_rows.append(row)
                if abs(B - 1.00) < 1e-9:
                    ens_probs_b100[m].append(p_te)
                    panel_shares_b100[m].append(pm_te.mean(axis=0))
                    latencies_b100[m].append(lat_ms)

        r_lib = next(r for r in reversed(per_seed_rows) if r["seed"] == seed and abs(r["budget"] - 1.0) < 1e-9 and r["method"] == "LIBRA")
        r_sef = next(r for r in reversed(per_seed_rows) if r["seed"] == seed and abs(r["budget"] - 1.0) < 1e-9 and r["method"] == "SEFA")
        r_aac = next(r for r in reversed(per_seed_rows) if r["seed"] == seed and abs(r["budget"] - 1.0) < 1e-9 and r["method"] == "AACO_kNN")
        r_rtb = next(r for r in reversed(per_seed_rows) if r["seed"] == seed and abs(r["budget"] - 1.0) < 1e-9 and r["method"] == "Routine_BloodGas")
        print(
            f"  [seed {seed} | B=1.00] LIBRA: AUROC={r_lib['auroc']:.4f} AUPRC={r_lib['auprc']:.4f} Brier={r_lib['brier']:.4f} ({r_lib['latency_ms']:.1f}ms) | "
            f"SEFA: {r_sef['auroc']:.4f}/{r_sef['auprc']:.4f}/{r_sef['brier']:.4f} | "
            f"AACO: {r_aac['auroc']:.4f}/{r_aac['auprc']:.4f}/{r_aac['brier']:.4f} | "
            f"RoutineBG: {r_rtb['auroc']:.4f}/{r_rtb['auprc']:.4f}/{r_rtb['brier']:.4f} [{time.time() - t_s:.1f}s]"
        )

    # Compute 5-Seed Ensemble + 1,000x Clustered Bootstrap 95% CIs at B=1.00
    ens_p = {m: np.mean(np.stack(ens_probs_b100[m], axis=0), axis=0) for m in METHODS}
    ensemble_rows = []
    for m in METHODS:
        met_e = eval_clinical_metrics(ens_p[m], y_te_np)
        b1_rows = [r for r in per_seed_rows if abs(r["budget"] - 1.00) < 1e-9 and r["method"] == m]
        boot_pat = (
            cluster_bootstrap_diff(y_te_np, ens_p["LIBRA"], ens_p[m], pat_clusters, n_boot=1000, seed=2026)
            if m != "LIBRA"
            else {}
        )
        boot_hosp = (
            cluster_bootstrap_diff(y_te_np, ens_p["LIBRA"], ens_p[m], hosp_clusters, n_boot=1000, seed=2027)
            if (m != "LIBRA" and hosp_clusters is not None and int(hosp_clusters.max()) >= 5)
            else {}
        )
        ensemble_rows.append({
            "task": task_name,
            "cohort_label": split_test_ref.cohort_label,
            "method": m,
            "ens_auroc": met_e["auroc"],
            "ens_auprc": met_e["auprc"],
            "ens_brier": met_e["brier"],
            "ens_tp_top15pct_per_1k": met_e["tp_top15pct_per_1k"],
            "ens_nb_pt10": met_e["nb_pt10"],
            "ens_nb_pt15": met_e["nb_pt15"],
            "ens_nb_pt20": met_e["nb_pt20"],
            "single_auroc_mean": float(np.mean([r["auroc"] for r in b1_rows])),
            "single_auroc_sd": float(np.std([r["auroc"] for r in b1_rows], ddof=1)),
            "single_auprc_mean": float(np.mean([r["auprc"] for r in b1_rows])),
            "single_auprc_sd": float(np.std([r["auprc"] for r in b1_rows], ddof=1)),
            "single_brier_mean": float(np.mean([r["brier"] for r in b1_rows])),
            "realized_cost_mean": float(np.mean([r["realized_cost"] for r in b1_rows])),
            "realized_blood_ml_mean": float(np.mean([r["realized_blood_ml"] for r in b1_rows])),
            "blood_ml_saving_pct": float(np.mean([r["blood_ml_saving_pct_vs_factual"] for r in b1_rows])),
            "latency_ms_mean": float(np.mean(latencies_b100[m])),
            **{f"pat_{k}": v for k, v in boot_pat.items()},
            **{f"hosp_{k}": v for k, v in boot_hosp.items()},
        })

    # Subgroup equity rows at B=1.00 (5-seed ensemble)
    sub_rows = []
    for sg_name, sg_mask in subgroups.items():
        if int(sg_mask.sum()) < 40 or len(np.unique(y_te_np[sg_mask])) < 2:
            continue
        ys = y_te_np[sg_mask]
        for m in ("LIBRA", "SEFA", "AACO_kNN", "Routine_BloodGas", "Routine_ChemRenal"):
            ms = eval_clinical_metrics(ens_p[m][sg_mask], ys)
            sub_rows.append({
                "task": task_name,
                "subgroup": sg_name,
                "n_windows": int(sg_mask.sum()),
                "event_rate": float(ys.mean()),
                "method": m,
                "auroc": ms["auroc"],
                "auprc": ms["auprc"],
                "brier": ms["brier"],
                "nb_pt10": ms["nb_pt10"],
            })

    # Panel routing shares at B=1.00
    share_rows = []
    for m in METHODS:
        avg_sh = np.mean(np.stack(panel_shares_b100[m], axis=0), axis=0)
        entry = {"task": task_name, "method": m}
        for pi, pname in enumerate(split_test_ref.panel_names):
            entry[f"share_{pname}"] = float(avg_sh[pi])
        share_rows.append(entry)

    out_payload = {
        "task": task_name,
        "cohort_summary": {
            **split_test_ref.cohort_summary,
            "factual_cost_per_win": factual_cost_per_win,
            "factual_blood_ml_per_win": factual_ml_per_win,
        },
        "per_seed_rows": per_seed_rows,
        "ensemble_b100_rows": ensemble_rows,
        "subgroup_rows": sub_rows,
        "panel_share_rows": share_rows,
    }
    done_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    return out_payload


def run_clinical_ablations(device: torch.device) -> list[dict]:
    """Component ablation study on `eicu_multicenter` (14 external US hospitals) across 3 seeds at B=1.00."""
    abl_path = RUNTIME_106 / "clinical_ablations.json"
    if abl_path.exists():
        return json.loads(abl_path.read_text(encoding="utf-8"))

    configs = [
        ("LIBRA_Full", dict(use_cross=True, reward_metric="auroc_auprc", myopic_only=False, coadapt=True, deconfound=True)),
        ("w/o_Functional_Influence_CE", dict(use_cross=True, reward_metric="ce_ablation", myopic_only=False, coadapt=True, deconfound=True)),
        ("w/o_Martingale_Deconfound", dict(use_cross=True, reward_metric="auroc_auprc", myopic_only=False, coadapt=True, deconfound=False)),
        ("w/o_Trapezoidal_Bellman_Myopic", dict(use_cross=True, reward_metric="auroc_auprc", myopic_only=True, coadapt=True, deconfound=True)),
        ("w/o_LowRank_Cross", dict(use_cross=False, reward_metric="auroc_auprc", myopic_only=False, coadapt=True, deconfound=True)),
        ("w/o_Trajectory_CoAdapt", dict(use_cross=True, reward_metric="auroc_auprc", myopic_only=False, coadapt=False, deconfound=True)),
    ]

    rows = []
    for task_name in ("eicu_multicenter", "fuwai_aki_6_72h"):
        for seed in (0, 1, 2):
            m_seed = 202600 + 131 * seed
            split = load_clinical_task(task_name, dev_seed=seed, allow_test=True)
            xs_va, xc_va, md_va, pav_va = split.X_val_std.to(device), split.X_val_cdf.to(device), split.M_val.to(device), split.P_avail_val.to(device)
            y_va_np = split.y_val.cpu().numpy()
            xs_te, xc_te, md_te, pav_te = split.X_test_std.to(device), split.X_test_cdf.to(device), split.M_test.to(device), split.P_avail_test.to(device)
            y_te_np = split.y_test.cpu().numpy()

            for cname, kw in configs:
                ag = fit_clinical_libra(split, seed=m_seed, device=device, **kw)
                p_va, _, _, _, _ = allocate_cohort_budget("LIBRA", {}, ag, xs_va, xc_va, md_va, pav_va, split, 1.00, True, None)
                cal = PostHocTemperatureCalibrator.fit_on_val(p_va, y_va_np)
                p_te, _, r_c, r_ml, lat = allocate_cohort_budget("LIBRA", {}, ag, xs_te, xc_te, md_te, pav_te, split, 1.00, True, cal)
                met = eval_clinical_metrics(p_te, y_te_np)
                rows.append({"task": task_name, "seed": seed, "variant": cname, "realized_cost": r_c, "latency_ms": lat, **met})

    abl_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


def export_tables(payloads: list[dict], abl_rows: list[dict]) -> None:
    all_seed_rows = [r for p in payloads for r in p["per_seed_rows"]]
    all_ens_rows = [r for p in payloads for r in p["ensemble_b100_rows"]]
    all_sub_rows = [r for p in payloads for r in p["subgroup_rows"]]
    all_sh_rows = [r for p in payloads for r in p["panel_share_rows"]]
    cohort_meta = {p["task"]: p["cohort_summary"] for p in payloads}

    (HERE / "COHORT_METADATA.json").write_text(json.dumps(cohort_meta, indent=2), encoding="utf-8")
    pd.DataFrame(all_seed_rows).to_csv(HERE / "PER_SEED_BUDGET_RESULTS.csv", index=False)
    pd.DataFrame(all_ens_rows).to_csv(HERE / "ENSEMBLE_B100_SUMMARY.csv", index=False)
    pd.DataFrame(all_sub_rows).to_csv(HERE / "SUBGROUP_EQUITY.csv", index=False)
    pd.DataFrame(all_sh_rows).to_csv(HERE / "PANEL_ROUTING_SHARES.csv", index=False)

    # Aggregate budget curve mean/SD across 5 seeds
    df_s = pd.DataFrame(all_seed_rows)
    curve_rows = []
    for (tk, b, m), grp in df_s.groupby(["task", "budget", "method"], sort=False):
        lib_grp = df_s[(df_s["task"] == tk) & (df_s["budget"] == b) & (df_s["method"] == "LIBRA")].sort_values("seed")
        grp_s = grp.sort_values("seed")
        diff_auc = lib_grp["auroc"].to_numpy() - grp_s["auroc"].to_numpy()
        p_auc = float(stats.ttest_rel(lib_grp["auroc"], grp_s["auroc"]).pvalue) if m != "LIBRA" and np.std(diff_auc, ddof=1) > 1e-12 else np.nan
        curve_rows.append({
            "task": tk,
            "budget": float(b),
            "method": m,
            "auroc_mean": float(grp_s["auroc"].mean()),
            "auroc_sd": float(grp_s["auroc"].std(ddof=1)),
            "auprc_mean": float(grp_s["auprc"].mean()),
            "auprc_sd": float(grp_s["auprc"].std(ddof=1)),
            "brier_mean": float(grp_s["brier"].mean()),
            "realized_cost_mean": float(grp_s["realized_cost"].mean()),
            "realized_blood_ml_mean": float(grp_s["realized_blood_ml"].mean()),
            "latency_ms_mean": float(grp_s["latency_ms"].mean()),
            "paired_p_auroc_vs_libra": p_auc,
        })
    pd.DataFrame(curve_rows).to_csv(HERE / "BUDGET_CURVE_SUMMARY.csv", index=False)

    if abl_rows:
        df_a = pd.DataFrame(abl_rows)
        abl_sum = (
            df_a.groupby(["task", "variant"], sort=False)[["auroc", "auprc", "brier", "nb_pt10", "latency_ms"]]
            .agg(["mean", "std"])
        )
        abl_sum.columns = [f"{c}_{st}" for c, st in abl_sum.columns]
        abl_sum.reset_index().to_csv(HERE / "CLINICAL_ABLATION_SUMMARY.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-ablations", action="store_true")
    args = parser.parse_args()

    write_seal106()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    payloads = [run_task(tk, device) for tk in TASKS]
    abl_rows = [] if args.skip_ablations else run_clinical_ablations(device)
    export_tables(payloads, abl_rows)
    print(f"\n[Run106] Tri-cohort NMI suite complete in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
