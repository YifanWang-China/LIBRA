"""Experiment 112 Runner: Clinical Tabular GBDT Ceiling, High-Sensitivity Safety Audit & Iso-Accuracy Compression.

Strict Zero-Leakage Protocol:
  - Enforces single-threaded PyArrow/BLAS IO when reading clinical parquets.
  - Part A (`Clinical GBDT Ceiling & Cross-Backend Routing`):
    Trains native-NaN `LightGBM` (`LGBMClassifier`) and `XGBoost` (`XGBClassifier`, `tree_method="hist"`)
    per `(task, seed)` across 4 clinical cohorts (`fuwai_decompensation`, `fuwai_aki_6_72h`,
    `mimic_cvicu`, `eicu_multicenter`) x 5 seeds (`0..4`):
      * `B0_Baseline` (baseline features only, `pm=0`)
      * `Routine_BloodGas_B100`, `GreedyStatic_B100`, `LIBRA_Routed_B100` (mask-augmented GBDT at `B=1.00`)
      * `FullOracle` (unbudgeted all-available-panels GBDT ceiling)
    alongside Stage-1 `DualScaleCrossResPredictor` (`StrongPred`) reference ladder (`B=0`, `Routine`,
    `LIBRA_B050`, `LIBRA_B100`, `FullOracle`). Zero patient-level data or weights written to repo.
  - Part B (`Clinical Safety, Calibration, Net Benefit & Stratified Spared-Window Harm Audit`):
    Uses validation-locked high-sensitivity thresholds (`tau_85`, `tau_90` from `val` positives ONLY)
    to audit FNR, missed events per 1k windows, alert rate, PPV, 10-bin ECE, O/E ratio, calibration slope,
    and Decision-Curve Net Benefit (`pt in {0.05, 0.10, 0.15, 0.20}`), plus stratified
    `Spared_ZeroPanel` vs `Acquired_Panel` safety comparing `LIBRA_Policy_SameStrong` (`B=0.50`, `B=1.00`)
    against `Routine_BloodGas_B100` and `StrongPred_FullOracle`.
  - Part C (`Iso-Accuracy Compression`):
    Quantifies exact realized mL & cost savings of `LIBRA` in `106/BUDGET_CURVE_SUMMARY.csv` relative
    to `B=2.00` comparators.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
import xgboost as xgb

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
warnings.filterwarnings("ignore", message="X does not have valid feature names")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP100 = ROOT / "experiments" / "100_scope_public_benchmarks"
EXP106 = ROOT / "experiments" / "106_libra_tricohort_nmi"
EXP107 = ROOT / "experiments" / "107_libra_clinical_decoupling_and_transfer"
EXP110 = ROOT / "experiments" / "110_libra_policy_forensics_and_transfer_ablation"

for _p in (str(HERE), str(EXP100), str(EXP106), str(EXP107), str(EXP110)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from forensics110 import safe_load_clinical_task  # noqa: E402
from models106 import (  # noqa: E402
    PostHocTemperatureCalibrator,
    eval_clinical_metrics,
    panel_mask_to_feat_mask,
    sample_clinical_panel_masks,
)
from run106 import cluster_bootstrap_diff  # noqa: E402
from run107 import _allocate_same_pred, _score_same_strong  # noqa: E402
from samepred_models107 import (  # noqa: E402
    compute_greedy_static_panel_order,
    fit_libra_policy_on_frozen_predictor,
    fit_stage1_strong_predictor,
)

CLINICAL_TASKS = ("fuwai_decompensation", "fuwai_aki_6_72h", "mimic_cvicu", "eicu_multicenter")

RUNTIME_112 = Path(str(Path(os.environ.get("LIBRA_OUTPUT_DIR", "outputs")) / "112_clinical_gbdt_and_safety_audit"))
RUNTIME_112.mkdir(parents=True, exist_ok=True)
EXP106_BUDGET_CSV = EXP106 / "BUDGET_CURVE_SUMMARY.csv"
EXP106_ENSEMBLE_CSV = EXP106 / "ENSEMBLE_B100_SUMMARY.csv"

SEEDS = (0, 1, 2, 3, 4)

ALL_MODELS = (
    "StrongPred_B0",
    "StrongPred_Routine_BloodGas_B100",
    "StrongPred_GreedyStatic_B100",
    "StrongPred_LIBRA_B050",
    "StrongPred_LIBRA_B100",
    "StrongPred_FullOracle",
    "LGBM_B0",
    "LGBM_Routine_BloodGas_B100",
    "LGBM_GreedyStatic_B100",
    "LGBM_LIBRA_Routed_B100",
    "LGBM_FullOracle",
    "XGB_B0",
    "XGB_Routine_BloodGas_B100",
    "XGB_GreedyStatic_B100",
    "XGB_LIBRA_Routed_B100",
    "XGB_FullOracle",
)


def write_seal112() -> dict[str, str]:
    files = ("run112.py", "multiplicity112.py", "verify112.py")
    hashes = {fn: hashlib.sha256((HERE / fn).read_bytes()).hexdigest() for fn in files}
    seal_path = HERE / "SEAL112.json"
    if not seal_path.exists():
        seal_path.write_text(
            json.dumps(
                {
                    "experiment": "112_clinical_gbdt_and_safety_audit",
                    "tasks": list(CLINICAL_TASKS),
                    "seeds": list(SEEDS),
                    "models": list(ALL_MODELS),
                    "sha256": hashes,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return hashes


# ------------------------------------------------------------------------------
# Native-NaN GBDT Helpers
# ------------------------------------------------------------------------------
def _to_nan_matrix(x_std: torch.Tensor, mf: torch.Tensor) -> np.ndarray:
    arr = x_std.detach().cpu().numpy().astype(np.float32, copy=True)
    m_np = mf.detach().cpu().numpy()
    arr[m_np < 0.5] = np.nan
    return arr


def _fit_gbdt_pair(
    kind: str,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    seed: int,
):
    if kind == "lgbm":
        model = lgb.LGBMClassifier(
            n_estimators=700,
            learning_rate=0.04,
            num_leaves=47,
            subsample_for_bin=50000,
            min_child_samples=40,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.80,
            reg_alpha=1.0,
            reg_lambda=2.0,
            n_jobs=4,
            random_state=seed,
            verbose=-1,
        )
        model.fit(
            x_tr,
            y_tr,
            eval_set=[(x_va, y_va)],
            eval_metric="binary_logloss",
            callbacks=[lgb.early_stopping(45, verbose=False)],
        )
        return model

    if kind == "xgb":
        model = xgb.XGBClassifier(
            n_estimators=700,
            learning_rate=0.04,
            max_depth=6,
            min_child_weight=20.0,
            subsample=0.85,
            colsample_bytree=0.80,
            reg_alpha=1.0,
            reg_lambda=2.0,
            tree_method="hist",
            device="cpu",
            n_jobs=4,
            early_stopping_rounds=45,
            eval_metric="logloss",
            random_state=seed,
        )
        model.fit(x_tr, y_tr, eval_set=[(x_va, y_va)], verbose=False)
        return model

    raise ValueError(f"Unknown GBDT kind {kind!r}")


def _build_masked_gbdt_dataset(
    xs: torch.Tensor,
    md: torch.Tensor,
    pav: torch.Tensor,
    y: torch.Tensor,
    split,
    copies: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = torch.Generator(device="cpu").manual_seed(seed)
    n = len(xs)
    xs_list, y_list = [], []
    y_np = y.cpu().numpy()
    n_pan = len(split.panel_groups)
    for c in range(copies):
        if c == 0:
            pm = torch.zeros((n, n_pan), dtype=torch.float32)
        elif c == 1:
            pm = pav.clone()
        else:
            # Uniform random panel subsets conditioned on availability
            k_pick = torch.randint(0, n_pan + 1, (n, 1), generator=rng).float()
            rnd = torch.rand((n, n_pan), generator=rng) * pav - 1e3 * (1.0 - pav)
            ranks = torch.argsort(torch.argsort(rnd, dim=1, descending=True), dim=1)
            pm = ((ranks.float() < k_pick) & (pav > 0.5)).float()
        mf = panel_mask_to_feat_mask(pm, md, split.num_free, split.panel_groups)
        xs_list.append(_to_nan_matrix(xs, mf))
        y_list.append(y_np)
    return np.concatenate(xs_list, axis=0), np.concatenate(y_list, axis=0)


def _gbdt_pred_fn_factory(model):
    def _pred_fn(xs: torch.Tensor, _xc: torch.Tensor, mf: torch.Tensor) -> np.ndarray:
        x_in = _to_nan_matrix(xs, mf)
        return model.predict_proba(x_in)[:, 1].astype(np.float64)

    return _pred_fn


def _allocate_fixed_panels(
    pred_fn,
    xs: torch.Tensor,
    xc: torch.Tensor,
    md: torch.Tensor,
    pm_fixed: torch.Tensor,
    split,
    calibrator: PostHocTemperatureCalibrator | None = None,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    mf = panel_mask_to_feat_mask(pm_fixed, md, split.num_free, split.panel_groups)
    raw = pred_fn(xs, xc, mf)
    probs = calibrator.transform(raw) if calibrator is not None else raw
    pm_np = pm_fixed.detach().cpu().numpy()
    costs = np.asarray(split.panel_costs, dtype=np.float64)
    tubes = np.asarray(split.panel_tube_ml, dtype=np.float64)
    n = len(xs)
    return probs, raw, float((pm_np * costs[None, :]).sum() / n), float((pm_np * tubes[None, :]).sum() / n)


# ------------------------------------------------------------------------------
# Safety, Calibration, Decision-Curve & Stratified Harm Helpers
# ------------------------------------------------------------------------------
def compute_safety_and_calibration(
    probs: np.ndarray,
    y_true: np.ndarray,
    tau_85: float,
    tau_90: float,
) -> dict[str, float]:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y = np.asarray(y_true, dtype=np.int64)
    n = len(y)
    n_pos = max(int(y.sum()), 1)
    n_neg = max(n - int(y.sum()), 1)

    base = eval_clinical_metrics(p, y)

    # 10-bin ECE & O/E ratio
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (p >= b0) & (p <= b1 if b1 == 1.0 else p < b1)
        if np.any(m):
            ece += (float(np.sum(m)) / float(n)) * abs(float(y[m].mean()) - float(p[m].mean()))
    oe_ratio = float(y.sum() / max(p.sum(), 1e-9))

    # Logistic calibration slope & intercept on logit(p)
    logits = np.log(p / (1.0 - p)).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500)
    lr.fit(logits, y)
    cal_slope = float(lr.coef_[0, 0])
    cal_intercept = float(lr.intercept_[0])

    out = {
        **base,
        "ece_10bin": float(ece),
        "oe_ratio": float(oe_ratio),
        "cal_slope": float(cal_slope),
        "cal_intercept": float(cal_intercept),
    }

    for tag, tau in (("t85", tau_85), ("t90", tau_90)):
        pred = p >= tau
        tp = int(np.sum(pred & (y == 1)))
        fn = int(np.sum((~pred) & (y == 1)))
        fp = int(np.sum(pred & (y == 0)))
        sens = float(tp / n_pos)
        spec = float((n_neg - fp) / n_neg)
        fnr = float(fn / n_pos)
        ppv = float(tp / max(tp + fp, 1))
        alert_rate = float(np.mean(pred))
        missed_per_1k = float(1000.0 * fn / n)
        out.update({
            f"tau_{tag}": float(tau),
            f"sens_{tag}": sens,
            f"spec_{tag}": spec,
            f"fnr_{tag}": fnr,
            f"ppv_{tag}": ppv,
            f"alert_rate_{tag}": alert_rate,
            f"missed_per_1k_{tag}": missed_per_1k,
        })

    # Net Benefit ladder & Treated-All comparator
    prev = float(y.mean())
    for pt in (0.05, 0.10, 0.15, 0.20):
        pred = p >= pt
        tp = float(np.sum(pred & (y == 1)))
        fp = float(np.sum(pred & (y == 0)))
        nb = (tp / n) - (fp / n) * (pt / (1.0 - pt))
        nb_all = prev - (1.0 - prev) * (pt / (1.0 - pt))
        pt_tag = f"{int(round(pt * 100)):02d}"
        out[f"nb_pt{pt_tag}"] = float(nb)
        out[f"nb_all_pt{pt_tag}"] = float(nb_all)

    return out


def _stratified_spared_metrics(
    stratum_mask: np.ndarray,
    y_true: np.ndarray,
    preds_by_model: dict[str, tuple[np.ndarray, float, float]],  # name -> (probs, tau_85, tau_90)
) -> list[dict]:
    rows = []
    n_s = int(stratum_mask.sum())
    if n_s == 0:
        return rows
    ys = y_true[stratum_mask]
    has_both = (ys.sum() > 0) and (ys.sum() < len(ys))
    for mname, (probs, t85, t90) in preds_by_model.items():
        ps = probs[stratum_mask]
        auroc = float(roc_auc_score(ys, ps)) if has_both else np.nan
        auprc = float(average_precision_score(ys, ps)) if ys.sum() > 0 else np.nan
        n_pos = int(ys.sum())
        pred90 = ps >= t90
        pred85 = ps >= t85
        fn90 = int(np.sum((~pred90) & (ys == 1)))
        fn85 = int(np.sum((~pred85) & (ys == 1)))
        rows.append({
            "model": mname,
            "n_windows": n_s,
            "n_events": n_pos,
            "event_rate": float(ys.mean()),
            "auroc": auroc,
            "auprc": auprc,
            "fnr_t90": float(fn90 / max(n_pos, 1)) if n_pos > 0 else np.nan,
            "missed_per_1k_t90": float(1000.0 * fn90 / n_s),
            "alert_rate_t90": float(np.mean(pred90)),
            "fnr_t85": float(fn85 / max(n_pos, 1)) if n_pos > 0 else np.nan,
            "missed_per_1k_t85": float(1000.0 * fn85 / n_s),
        })
    return rows


# ------------------------------------------------------------------------------
# Main Per-Cohort Stage
# ------------------------------------------------------------------------------
def run_cohort_stage(task_name: str, device: torch.device) -> dict:
    done_path = RUNTIME_112 / f"stage_{task_name}.json"
    if done_path.exists():
        print(f"[Run112] Reusing completed stage ({task_name})", flush=True)
        return json.loads(done_path.read_text(encoding="utf-8"))

    split_ref = safe_load_clinical_task(task_name, dev_seed=0, allow_test=True)
    md_te = split_ref.M_test.to(device)
    pav_te = split_ref.P_avail_test.to(device)
    y_te_np = split_ref.y_test.cpu().numpy()
    pat_cl = split_ref.test_cluster_idx
    hosp_cl = split_ref.test_hosp_cluster_idx
    n_te = len(y_te_np)
    n_pan = len(split_ref.panel_groups)

    per_seed_rows: list[dict] = []
    spared_seed_rows: list[dict] = []
    ens_preds: dict[str, list[np.ndarray]] = {m: [] for m in ALL_MODELS}
    tau85_by_m: dict[str, list[float]] = {m: [] for m in ALL_MODELS}
    tau90_by_m: dict[str, list[float]] = {m: [] for m in ALL_MODELS}

    print(f"\n=== Exp 112 (GBDT Ceiling + Safety Audit): {task_name.upper()} (Test N={n_te}) ===", flush=True)
    for seed in SEEDS:
        t0 = time.time()
        m_seed = 211200 + 131 * seed
        split = safe_load_clinical_task(task_name, dev_seed=seed, allow_test=True)
        xs_tr, xc_tr, md_tr, pav_tr, y_tr = split.X_train_std, split.X_train_cdf, split.M_train, split.P_avail_train, split.y_train
        xs_va, xc_va = split.X_val_std.to(device), split.X_val_cdf.to(device)
        md_va, pav_va = split.M_val.to(device), split.P_avail_val.to(device)
        y_va_np = split.y_val.cpu().numpy()
        xs_te, xc_te = split.X_test_std.to(device), split.X_test_cdf.to(device)

        # 1. Neural Stage-1 StrongPred & LIBRA Policy
        predictor = fit_stage1_strong_predictor(split, seed=m_seed, device=device)

        def pfn_strong(xs, xc, mf):
            return predictor.predict_proba(xs, xc, mf)[:, 1].cpu().numpy()

        greedy_strong = compute_greedy_static_panel_order(
            pfn_strong, xs_tr.to(device), xc_tr.to(device), md_tr.to(device), pav_tr.to(device), y_tr.numpy(), split
        )
        libra_agent = fit_libra_policy_on_frozen_predictor(predictor, split, seed=m_seed, device=device, deconfound=True)
        ex_s = {"greedy_scores": greedy_strong, "libra_agent": libra_agent}

        def sfn_strong(m, x_s, x_c, md, pma, pmav, rem, c_ov):
            return _score_same_strong(m, predictor, ex_s, x_s, x_c, md, pma, pmav, split, rem, c_ov)

        # 2. Native-NaN GBDTs (LightGBM + XGBoost): B0, Masked (for B=1.00 routing), FullOracle
        zero_pm_tr = torch.zeros((len(xs_tr), n_pan))
        zero_pm_va = torch.zeros((len(xs_va), n_pan), device=device)
        x_tr_b0 = _to_nan_matrix(xs_tr, panel_mask_to_feat_mask(zero_pm_tr, md_tr, split.num_free, split.panel_groups))
        x_va_b0 = _to_nan_matrix(xs_va, panel_mask_to_feat_mask(zero_pm_va, md_va, split.num_free, split.panel_groups))
        x_tr_full = _to_nan_matrix(xs_tr, panel_mask_to_feat_mask(pav_tr, md_tr, split.num_free, split.panel_groups))
        x_va_full = _to_nan_matrix(xs_va, panel_mask_to_feat_mask(pav_va, md_va, split.num_free, split.panel_groups))

        x_tr_msk, y_tr_msk = _build_masked_gbdt_dataset(xs_tr, md_tr, pav_tr, y_tr, split, copies=4, seed=m_seed + 11)
        x_va_msk, y_va_msk = _build_masked_gbdt_dataset(
            split.X_val_std, split.M_val, split.P_avail_val, split.y_val, split, copies=2, seed=m_seed + 22
        )

        y_tr_np = y_tr.numpy()
        lgbm_b0 = _fit_gbdt_pair("lgbm", x_tr_b0, y_tr_np, x_va_b0, y_va_np, m_seed + 1)
        lgbm_full = _fit_gbdt_pair("lgbm", x_tr_full, y_tr_np, x_va_full, y_va_np, m_seed + 2)
        lgbm_msk = _fit_gbdt_pair("lgbm", x_tr_msk, y_tr_msk, x_va_msk, y_va_msk, m_seed + 3)

        xgb_b0 = _fit_gbdt_pair("xgb", x_tr_b0, y_tr_np, x_va_b0, y_va_np, m_seed + 4)
        xgb_full = _fit_gbdt_pair("xgb", x_tr_full, y_tr_np, x_va_full, y_va_np, m_seed + 5)
        xgb_msk = _fit_gbdt_pair("xgb", x_tr_msk, y_tr_msk, x_va_msk, y_va_msk, m_seed + 6)

        del x_tr_b0, x_va_b0, x_tr_full, x_va_full, x_tr_msk, y_tr_msk, x_va_msk, y_va_msk
        gc.collect()

        pfn_lgb_b0 = _gbdt_pred_fn_factory(lgbm_b0)
        pfn_lgb_full = _gbdt_pred_fn_factory(lgbm_full)
        pfn_lgb_msk = _gbdt_pred_fn_factory(lgbm_msk)
        pfn_xgb_b0 = _gbdt_pred_fn_factory(xgb_b0)
        pfn_xgb_full = _gbdt_pred_fn_factory(xgb_full)
        pfn_xgb_msk = _gbdt_pred_fn_factory(xgb_msk)

        greedy_lgb = compute_greedy_static_panel_order(
            pfn_lgb_msk, xs_tr.to(device), xc_tr.to(device), md_tr.to(device), pav_tr.to(device), y_tr_np, split
        )
        greedy_xgb = compute_greedy_static_panel_order(
            pfn_xgb_msk, xs_tr.to(device), xc_tr.to(device), md_tr.to(device), pav_tr.to(device), y_tr_np, split
        )
        ex_lgb = {"greedy_scores": greedy_lgb, "libra_agent": libra_agent}
        ex_xgb = {"greedy_scores": greedy_xgb, "libra_agent": libra_agent}

        def _make_gbdt_sfn(pfn_m, ex_m):
            @torch.no_grad()
            def _s(method_tag, x_s, x_c, md, pma, pmav, _rem, _cov):
                elig = (1.0 - pma) * pmav
                mf_c = panel_mask_to_feat_mask(pma, md, split.num_free, split.panel_groups)
                pr = torch.tensor(pfn_m(x_s, x_c, mf_c), dtype=torch.float32, device=x_s.device).clamp(1e-6, 1.0 - 1e-6)
                ent = -(pr * torch.log(pr) + (1.0 - pr) * torch.log(1.0 - pr)).unsqueeze(1)
                if method_tag == "GreedyStatic_SameStrong":
                    ord_s = ex_m["greedy_scores"].unsqueeze(0)
                elif method_tag == "Routine_BloodGas_SameStrong":
                    ord_s = torch.tensor([[5.0, 4.0, 3.0, 2.0, 1.0][:n_pan]], device=x_s.device)
                else:
                    raise ValueError(method_tag)
                costs_t = torch.tensor(split.panel_costs, dtype=torch.float32, device=x_s.device).unsqueeze(0)
                cand = torch.where(elig > 0.5, ord_s.expand(len(x_s), -1), torch.full((len(x_s), n_pan), -1e9, device=x_s.device))
                oh = F_one_hot_safe(cand.argmax(dim=1), n_pan, x_s.device) * elig
                return torch.where(oh > 0.5, ent / costs_t, torch.full((len(x_s), n_pan), -1e9, device=x_s.device))

            return _s

        sfn_lgb = _make_gbdt_sfn(pfn_lgb_msk, ex_lgb)
        sfn_xgb = _make_gbdt_sfn(pfn_xgb_msk, ex_xgb)

        # 3. Allocate on `val` strictly to fit calibrators & locked tau_85 / tau_90
        pm_te_lib050 = None
        pm_te_lib100 = None
        zero_te = torch.zeros((n_te, n_pan), device=device)

        # Compute LIBRA validation & test panel allocations once (reused identically for StrongPred, LGBM_LIBRA_Routed, XGB_LIBRA_Routed!)
        _, _, pm_va_lib050, _, _, _ = _allocate_same_pred(sfn_strong, pfn_strong, "LIBRA_Policy_SameStrong", xs_va, xc_va, md_va, pav_va, split, 0.50, None, {})
        _, _, pm_va_lib100, _, _, _ = _allocate_same_pred(sfn_strong, pfn_strong, "LIBRA_Policy_SameStrong", xs_va, xc_va, md_va, pav_va, split, 1.00, None, {})
        _, _, pm_te_lib050_t, rc_l050, rml_l050, _ = _allocate_same_pred(sfn_strong, pfn_strong, "LIBRA_Policy_SameStrong", xs_te, xc_te, md_te, pav_te, split, 0.50, None, {})
        _, _, pm_te_lib100_t, rc_l100, rml_l100, _ = _allocate_same_pred(sfn_strong, pfn_strong, "LIBRA_Policy_SameStrong", xs_te, xc_te, md_te, pav_te, split, 1.00, None, {})
        pm_va_lib050_t = torch.from_numpy(pm_va_lib050).to(device)
        pm_va_lib100_t = torch.from_numpy(pm_va_lib100).to(device)
        pm_te_lib050 = torch.from_numpy(pm_te_lib050_t).to(device)
        pm_te_lib100 = torch.from_numpy(pm_te_lib100_t).to(device)

        # Helper to fit calibrator + validation tau + evaluate test
        seed_test_store: dict[str, tuple[np.ndarray, float, float, float, float]] = {}
        va_sc0_strong, te_sc0_strong = {}, {}
        va_sc0_lgb, te_sc0_lgb = {}, {}
        va_sc0_xgb, te_sc0_xgb = {}, {}

        def _eval_and_record(
            mname: str,
            va_raw: np.ndarray,
            te_raw: np.ndarray,
            r_cost: float,
            r_ml: float,
        ) -> None:
            cal = PostHocTemperatureCalibrator.fit_on_val(va_raw, y_va_np)
            p_va_c = cal.transform(va_raw)
            p_te_c = cal.transform(te_raw)
            pos_va = p_va_c[y_va_np == 1]
            tau_85 = float(np.quantile(pos_va, 0.15))
            tau_90 = float(np.quantile(pos_va, 0.10))
            met = compute_safety_and_calibration(p_te_c, y_te_np, tau_85, tau_90)
            per_seed_rows.append({
                "task": task_name, "seed": seed, "model": mname,
                "realized_cost": float(r_cost), "realized_blood_ml": float(r_ml), **met,
            })
            ens_preds[mname].append(p_te_c)
            tau85_by_m[mname].append(tau_85)
            tau90_by_m[mname].append(tau_90)
            seed_test_store[mname] = (p_te_c, tau_85, tau_90, r_cost, r_ml)

        # StrongPred ladder
        _, vr, _, _ = _allocate_fixed_panels(pfn_strong, xs_va, xc_va, md_va, zero_pm_va, split)
        _, tr, rc, rml = _allocate_fixed_panels(pfn_strong, xs_te, xc_te, md_te, zero_te, split)
        _eval_and_record("StrongPred_B0", vr, tr, rc, rml)

        for mtag, subname in (("Routine_BloodGas_SameStrong", "StrongPred_Routine_BloodGas_B100"), ("GreedyStatic_SameStrong", "StrongPred_GreedyStatic_B100")):
            vr, _, _, _, _, _ = _allocate_same_pred(sfn_strong, pfn_strong, mtag, xs_va, xc_va, md_va, pav_va, split, 1.00, None, va_sc0_strong)
            tr, _, _, rc, rml, _ = _allocate_same_pred(sfn_strong, pfn_strong, mtag, xs_te, xc_te, md_te, pav_te, split, 1.00, None, te_sc0_strong)
            _eval_and_record(subname, vr, tr, rc, rml)

        _, vr, _, _ = _allocate_fixed_panels(pfn_strong, xs_va, xc_va, md_va, pm_va_lib050_t, split)
        _, tr, rc, rml = _allocate_fixed_panels(pfn_strong, xs_te, xc_te, md_te, pm_te_lib050, split)
        _eval_and_record("StrongPred_LIBRA_B050", vr, tr, rc_l050, rml_l050)

        _, vr, _, _ = _allocate_fixed_panels(pfn_strong, xs_va, xc_va, md_va, pm_va_lib100_t, split)
        _, tr, rc, rml = _allocate_fixed_panels(pfn_strong, xs_te, xc_te, md_te, pm_te_lib100, split)
        _eval_and_record("StrongPred_LIBRA_B100", vr, tr, rc_l100, rml_l100)

        _, vr, _, _ = _allocate_fixed_panels(pfn_strong, xs_va, xc_va, md_va, pav_va, split)
        _, tr, rc, rml = _allocate_fixed_panels(pfn_strong, xs_te, xc_te, md_te, pav_te, split)
        _eval_and_record("StrongPred_FullOracle", vr, tr, rc, rml)

        # LightGBM & XGBoost families
        for prefix, pfn0, pfnf, pfnm, sfnm, vsc, tsc in (
            ("LGBM", pfn_lgb_b0, pfn_lgb_full, pfn_lgb_msk, sfn_lgb, va_sc0_lgb, te_sc0_lgb),
            ("XGB", pfn_xgb_b0, pfn_xgb_full, pfn_xgb_msk, sfn_xgb, va_sc0_xgb, te_sc0_xgb),
        ):
            _, vr, _, _ = _allocate_fixed_panels(pfn0, xs_va, xc_va, md_va, zero_pm_va, split)
            _, tr, rc, rml = _allocate_fixed_panels(pfn0, xs_te, xc_te, md_te, zero_te, split)
            _eval_and_record(f"{prefix}_B0", vr, tr, rc, rml)

            for mtag, sub in (("Routine_BloodGas_SameStrong", f"{prefix}_Routine_BloodGas_B100"), ("GreedyStatic_SameStrong", f"{prefix}_GreedyStatic_B100")):
                vr, _, _, _, _, _ = _allocate_same_pred(sfnm, pfnm, mtag, xs_va, xc_va, md_va, pav_va, split, 1.00, None, vsc)
                tr, _, _, rc, rml, _ = _allocate_same_pred(sfnm, pfnm, mtag, xs_te, xc_te, md_te, pav_te, split, 1.00, None, tsc)
                _eval_and_record(sub, vr, tr, rc, rml)

            _, vr, _, _ = _allocate_fixed_panels(pfnm, xs_va, xc_va, md_va, pm_va_lib100_t, split)
            _, tr, _, _ = _allocate_fixed_panels(pfnm, xs_te, xc_te, md_te, pm_te_lib100, split)
            _eval_and_record(f"{prefix}_LIBRA_Routed_B100", vr, tr, rc_l100, rml_l100)

            _, vr, _, _ = _allocate_fixed_panels(pfnf, xs_va, xc_va, md_va, pav_va, split)
            _, tr, rc, rml = _allocate_fixed_panels(pfnf, xs_te, xc_te, md_te, pav_te, split)
            _eval_and_record(f"{prefix}_FullOracle", vr, tr, rc, rml)

        # Stratified Spared-Window vs Acquired-Panel Safety & Harm Audit (per seed)
        for b_tag, pm_t in (("B050", pm_te_lib050_t), ("B100", pm_te_lib100_t)):
            spared_m = pm_t.sum(axis=1) < 0.5
            acq_m = ~spared_m
            cmp_dict = {
                "StrongPred_B0": seed_test_store["StrongPred_B0"][:3],
                "Routine_BloodGas_B100": seed_test_store["StrongPred_Routine_BloodGas_B100"][:3],
                f"LIBRA_Policy_{b_tag}": seed_test_store[f"StrongPred_LIBRA_{b_tag}"][:3],
                "StrongPred_FullOracle": seed_test_store["StrongPred_FullOracle"][:3],
            }
            for st_name, st_mask in (("Spared_ZeroPanel", spared_m), ("Acquired_Panel", acq_m)):
                for row in _stratified_spared_metrics(st_mask, y_te_np, cmp_dict):
                    spared_seed_rows.append({"task": task_name, "seed": seed, "budget_regime": b_tag, "stratum": st_name, **row})

        print(
            f"  [{task_name:18s} s={seed}] LIBRA_B100={seed_test_store['StrongPred_LIBRA_B100'][0].shape[0]} "
            f"AUROC(LIBRA={roc_auc_score(y_te_np, seed_test_store['StrongPred_LIBRA_B100'][0]):.4f}, "
            f"LGB_B0={roc_auc_score(y_te_np, seed_test_store['LGBM_B0'][0]):.4f}, "
            f"LGB_LIBRA={roc_auc_score(y_te_np, seed_test_store['LGBM_LIBRA_Routed_B100'][0]):.4f}, "
            f"LGB_Full={roc_auc_score(y_te_np, seed_test_store['LGBM_FullOracle'][0]):.4f}, "
            f"XGB_Full={roc_auc_score(y_te_np, seed_test_store['XGB_FullOracle'][0]):.4f}) [{time.time()-t0:.1f}s]",
            flush=True,
        )
        del split, predictor, libra_agent, lgbm_b0, lgbm_full, lgbm_msk, xgb_b0, xgb_full, xgb_msk
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Ensemble summaries + cluster bootstrap vs StrongPred_LIBRA_B100 and internal B0/Routine
    ens_p = {m: np.mean(np.stack(ens_preds[m], axis=0), axis=0) for m in ALL_MODELS}
    ens_rows: list[dict] = []
    for m in ALL_MODELS:
        t85 = float(np.mean(tau85_by_m[m]))
        t90 = float(np.mean(tau90_by_m[m]))
        met = compute_safety_and_calibration(ens_p[m], y_te_np, t85, t90)
        boot_p = cluster_bootstrap_diff(y_te_np, ens_p["StrongPred_LIBRA_B100"], ens_p[m], pat_cl, 1000, 2112) if m != "StrongPred_LIBRA_B100" else {}
        boot_h = cluster_bootstrap_diff(y_te_np, ens_p["StrongPred_LIBRA_B100"], ens_p[m], hosp_cl, 1000, 2113) if (m != "StrongPred_LIBRA_B100" and hosp_cl is not None and int(hosp_cl.max()) >= 5) else {}
        ens_rows.append({
            "task": task_name, "model": m, **{f"ens_{k}": v for k, v in met.items()},
            **{f"vs_libra_pat_{k}": v for k, v in boot_p.items()},
            **{f"vs_libra_hosp_{k}": v for k, v in boot_h.items()},
        })

    payload = {"per_seed": per_seed_rows, "spared_seed": spared_seed_rows, "ensemble": ens_rows}
    done_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    del split_ref, md_te, pav_te
    gc.collect()
    return payload


def F_one_hot_safe(idx: torch.Tensor, num_classes: int, device: torch.device) -> torch.Tensor:
    return torch.nn.functional.one_hot(idx, num_classes).to(dtype=torch.float32, device=device)


# ------------------------------------------------------------------------------
# Iso-Accuracy Budget Compression from Exp 106
# ------------------------------------------------------------------------------
def compute_iso_accuracy_table() -> pd.DataFrame:
    df_bc = pd.read_csv(EXP106_BUDGET_CSV)
    df_e100 = pd.read_csv(EXP106_ENSEMBLE_CSV)
    rows = []

    # Check every task present in BUDGET_CURVE_SUMMARY.csv and every baseline comparator
    for tk, tk_grp in df_bc.groupby("task", sort=False):
        lib = tk_grp[tk_grp["method"] == "LIBRA"].sort_values("budget")
        if lib.empty:
            continue
        lib_b = lib["budget"].to_numpy(dtype=np.float64)
        lib_a = lib["auroc_mean"].to_numpy(dtype=np.float64)
        lib_ml = lib["realized_blood_ml_mean"].to_numpy(dtype=np.float64)
        lib_cost = lib["realized_cost_mean"].to_numpy(dtype=np.float64)

        b_max = float(tk_grp["budget"].max())
        base_bmax = tk_grp[(tk_grp["method"] != "LIBRA") & (np.isclose(tk_grp["budget"], b_max))]
        for _, brow in base_bmax.iterrows():
            target_auc = float(brow["auroc_mean"])
            target_ml = float(brow["realized_blood_ml_mean"])
            target_cost = float(brow["realized_cost_mean"])

            # Discrete smallest tested budget achieving >= target_auc
            hits = lib[lib["auroc_mean"] >= target_auc - 1e-12]
            if not hits.empty:
                h0 = hits.iloc[0]
                b_disc = float(h0["budget"])
                ml_disc = float(h0["realized_blood_ml_mean"])
                cost_disc = float(h0["realized_cost_mean"])
                auc_disc = float(h0["auroc_mean"])
                ml_sav_disc = float(100.0 * (target_ml - ml_disc) / max(target_ml, 1e-9))
                cost_sav_disc = float(100.0 * (target_cost - cost_disc) / max(target_cost, 1e-9))
            else:
                b_disc, ml_disc, cost_disc, auc_disc, ml_sav_disc, cost_sav_disc = np.nan, np.nan, np.nan, np.nan, np.nan, np.nan

            # Continuous linear-interpolated iso-AUROC budget / blood mL if achieved inside grid
            b_iso = np.nan
            ml_iso = np.nan
            if target_auc <= lib_a[0]:
                b_iso, ml_iso = float(lib_b[0]), float(lib_ml[0])
            else:
                for i in range(len(lib_a) - 1):
                    if lib_a[i] <= target_auc <= lib_a[i + 1] and lib_a[i + 1] > lib_a[i] + 1e-12:
                        frac = (target_auc - lib_a[i]) / (lib_a[i + 1] - lib_a[i])
                        b_iso = float(lib_b[i] + frac * (lib_b[i + 1] - lib_b[i]))
                        ml_iso = float(lib_ml[i] + frac * (lib_ml[i + 1] - lib_ml[i]))
                        break
            ml_sav_iso = float(100.0 * (target_ml - ml_iso) / max(target_ml, 1e-9)) if not np.isnan(ml_iso) else np.nan

            rows.append({
                "task": tk,
                "comparator": str(brow["method"]),
                "comparator_budget": b_max,
                "comparator_auroc": target_auc,
                "comparator_blood_ml": target_ml,
                "comparator_cost": target_cost,
                "libra_min_tested_budget_ge_comp": b_disc,
                "libra_auc_at_min_tested": auc_disc,
                "libra_blood_ml_at_min_tested": ml_disc,
                "discrete_blood_ml_savings_pct": ml_sav_disc,
                "discrete_cost_savings_pct": cost_sav_disc,
                "interp_iso_budget": b_iso,
                "interp_iso_blood_ml": ml_iso,
                "interp_blood_ml_savings_pct": ml_sav_iso,
            })

    df_iso = pd.DataFrame(rows)
    df_iso.to_csv(HERE / "ISO_ACCURACY_EFFICIENCY.csv", index=False)
    return df_iso


def export_all_112() -> None:
    stage_files = [RUNTIME_112 / f"stage_{tk}.json" for tk in CLINICAL_TASKS]
    if all(p.exists() for p in stage_files):
        res = [json.loads(p.read_text(encoding="utf-8")) for p in stage_files]
        df_per = pd.DataFrame([r for d in res for r in d["per_seed"]])
        df_sp = pd.DataFrame([r for d in res for r in d["spared_seed"]])
        df_ens = pd.DataFrame([r for d in res for r in d["ensemble"]])

        df_per.to_csv(HERE / "GBDT_AND_SAFETY_PER_SEED.csv", index=False)
        df_sp.to_csv(HERE / "CLINICAL_SPARED_WINDOW_HARM_PER_SEED.csv", index=False)
        df_ens.to_csv(HERE / "CLINICAL_SAFETY_AND_CALIBRATION_ENSEMBLE.csv", index=False)

        # Summarize GBDT + StrongPred 5-seed Mean/SD + paired t-tests
        sum_rows = []
        for (tk, m), grp in df_per.groupby(["task", "model"], sort=False):
            gs = grp.sort_values("seed")
            lb = df_per[(df_per["task"] == tk) & (df_per["model"] == "StrongPred_LIBRA_B100")].sort_values("seed")
            da = lb["auroc"].to_numpy() - gs["auroc"].to_numpy()
            dp = lb["auprc"].to_numpy() - gs["auprc"].to_numpy()
            sum_rows.append({
                "task": tk, "model": m,
                "auroc_mean": float(gs["auroc"].mean()), "auroc_sd": float(gs["auroc"].std(ddof=1)),
                "auprc_mean": float(gs["auprc"].mean()), "auprc_sd": float(gs["auprc"].std(ddof=1)),
                "brier_mean": float(gs["brier"].mean()),
                "ece_10bin_mean": float(gs["ece_10bin"].mean()),
                "oe_ratio_mean": float(gs["oe_ratio"].mean()),
                "sens_t90_mean": float(gs["sens_t90"].mean()),
                "fnr_t90_mean": float(gs["fnr_t90"].mean()),
                "missed_per_1k_t90_mean": float(gs["missed_per_1k_t90"].mean()),
                "alert_rate_t90_mean": float(gs["alert_rate_t90"].mean()),
                "ppv_t90_mean": float(gs["ppv_t90"].mean()),
                "realized_cost_mean": float(gs["realized_cost"].mean()),
                "realized_blood_ml_mean": float(gs["realized_blood_ml"].mean()),
                "paired_p_auroc_vs_strong_libra_b100": float(stats.ttest_rel(lb["auroc"], gs["auroc"]).pvalue) if m != "StrongPred_LIBRA_B100" and np.std(da, ddof=1) > 1e-12 else np.nan,
                "paired_p_auprc_vs_strong_libra_b100": float(stats.ttest_rel(lb["auprc"], gs["auprc"]).pvalue) if m != "StrongPred_LIBRA_B100" and np.std(dp, ddof=1) > 1e-12 else np.nan,
            })
        pd.DataFrame(sum_rows).to_csv(HERE / "GBDT_CEILING_SUMMARY.csv", index=False)

        # Summarize Spared-Window Harm Audit across seeds
        sp_sum = []
        for (tk, b_tag, st, m), grp in df_sp.groupby(["task", "budget_regime", "stratum", "model"], sort=False):
            sp_sum.append({
                "task": tk, "budget_regime": b_tag, "stratum": st, "model": m,
                "n_windows_mean": float(grp["n_windows"].mean()),
                "n_events_mean": float(grp["n_events"].mean()),
                "event_rate_mean": float(grp["event_rate"].mean()),
                "auroc_mean": float(grp["auroc"].mean()),
                "auprc_mean": float(grp["auprc"].mean()),
                "fnr_t90_mean": float(grp["fnr_t90"].mean()),
                "missed_per_1k_t90_mean": float(grp["missed_per_1k_t90"].mean()),
                "alert_rate_t90_mean": float(grp["alert_rate_t90"].mean()),
                "fnr_t85_mean": float(grp["fnr_t85"].mean()),
                "missed_per_1k_t85_mean": float(grp["missed_per_1k_t85"].mean()),
            })
        pd.DataFrame(sp_sum).to_csv(HERE / "CLINICAL_SPARED_WINDOW_HARM_AUDIT.csv", index=False)

    if EXP106_BUDGET_CSV.exists():
        compute_iso_accuracy_table()


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 112: GBDT Ceiling, Clinical Safety Audit & Iso-Accuracy Compression.")
    parser.add_argument("--stage", type=str, default=None, help="Single isolated clinical cohort to run.")
    parser.add_argument("--iso-only", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--seal", action="store_true")
    args = parser.parse_args()

    write_seal112()
    if args.seal:
        print("[Run112] SEAL112 written.", flush=True)
        return
    if args.iso_only:
        compute_iso_accuracy_table()
        print("[Run112] ISO_ACCURACY_EFFICIENCY.csv exported.", flush=True)
        return
    if args.summarize_only:
        export_all_112()
        print("[Run112] Summarized completed outputs.", flush=True)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Run112] Device={device}", flush=True)

    if args.stage is not None:
        run_cohort_stage(args.stage, device)
        export_all_112()
        return

    for tk in CLINICAL_TASKS:
        run_cohort_stage(tk, device)
    export_all_112()
    print("\n[Run112] ALL COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
