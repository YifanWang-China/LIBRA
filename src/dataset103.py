"""Read-only, seasonality-balanced 2022 -> 2023 prospective loader for Experiment 103 (NMI v2).

STRICT DATA GOVERNANCE & ANTI-LEAKAGE:
  - Reads read-only parquets from LIBRA_DATA_DIR
  - ZERO patient-level files, IDs, or model weights are ever written inside `cost_aware_acquisition/`.
  - All 2023 surgical admissions (`decision_anchor >= 2023-01-01`) form the LOCKED prospective
    out-of-time external test cohort (`17,991` admissions / `45,781` windows for `critical_decompensation`;
    `2,141` admissions / `337` incident 6-72h AKI cases for `future_aki_6_72h`), withheld when `allow_test=False`.
  - Within 2022 admissions (`< 2023-01-01`), splits strictly by `patient_id` (zero patient overlap!)
    stratified by `(admission_month, any_event)` (85% train / 15% val) so validation covers all 12 months
    of 2022 without the Nov-Dec 2022 single-wave Covid prevalence spike distorting calibration.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORKSPACE = ROOT.parent
PERIOP_REV_DIR = WORKSPACE / "experiments" / "periop_lab_agent" / "revision_20260920"
PUB_EXP_DIR = ROOT / "experiments" / "100_scope_public_benchmarks"
EXP101_DIR = ROOT / "experiments" / "101_scope_periop_nmi"

for _p in (str(PUB_EXP_DIR), str(EXP101_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dataset101 import BASELINE_COLS, PANELS, PANEL_ANALYTES, PANEL_COSTS, PeriopCohortSplit  # noqa: E402
from datasets100 import _fit_transforms  # noqa: E402


def load_periop_cohort_v2(
    task: str = "critical_decompensation",
    dev_seed: int = 0,
    allow_test: bool = False,
) -> PeriopCohortSplit:
    cohort_pq = PERIOP_REV_DIR / "cohort.parquet"
    feat_pq = PERIOP_REV_DIR / "features_corrected.parquet"
    assert cohort_pq.is_file() and feat_pq.is_file()

    cohort_df = pd.read_parquet(cohort_pq, columns=["patient_id", "decision_anchor"])
    df = pd.read_parquet(feat_pq)
    df = df.merge(cohort_df, on="patient_id", how="inner")

    if task == "future_aki_6_72h":
        w0 = df[df["window"] == "w0_6"].copy()
        later = df[df["window"].isin(["w6_24", "w24_72"])]
        later_cr_max = later.groupby("patient_id", sort=False)["panel_chem_renal_creatinine_max"].max()
        w0["later_cr_max"] = w0["patient_id"].map(later_cr_max)
        base_cr = w0["state_creatinine_last"]
        w0_cr = w0["panel_chem_renal_creatinine_max"]
        already_aki_0_6 = (
            base_cr.notna() & w0_cr.notna() & ((w0_cr - base_cr >= 26.5) | (w0_cr >= 1.5 * base_cr))
        )
        elig_aki = base_cr.notna() & w0["later_cr_max"].notna() & (~already_aki_0_6)
        sub = w0[elig_aki].copy().reset_index(drop=True)
        sub["target_y"] = (
            ((sub["later_cr_max"] - sub["state_creatinine_last"]) >= 26.5)
            | (sub["later_cr_max"] >= 1.5 * sub["state_creatinine_last"])
        ).astype(np.int64)
    elif task == "critical_decompensation":
        sub = df.copy().reset_index(drop=True)
        sub["target_y"] = sub["event"].astype(np.int64)
    else:
        raise ValueError(f"Unknown task {task!r}")

    anchor_ts = pd.to_datetime(sub["decision_anchor"])
    t_test_cut = pd.Timestamp("2023-01-01")
    is_2022 = (anchor_ts >= pd.Timestamp("2022-01-01")) & (anchor_ts < t_test_cut)
    is_te = anchor_ts >= t_test_cut

    # Patient-grouped, month+outcome stratified 85/15 split strictly inside 2022!
    sub_2022 = sub.loc[is_2022, ["patient_id", "decision_anchor", "target_y"]].copy()
    sub_2022["month"] = pd.to_datetime(sub_2022["decision_anchor"]).dt.month
    adm_2022 = sub_2022.groupby("patient_id", sort=True).agg(
        month=("month", "first"),
        y_any=("target_y", "max"),
    ).reset_index()
    strata = adm_2022["month"].astype(str) + "_" + adm_2022["y_any"].astype(str)
    # Fallback for any tiny stratum < 2
    vc = strata.value_counts()
    rare = set(vc[vc < 2].index)
    if rare:
        strata = strata.where(~strata.isin(rare), adm_2022["y_any"].astype(str))

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=202201 + 37 * dev_seed)
    tr_adm_idx, va_adm_idx = next(sss.split(adm_2022["patient_id"], strata))
    tr_pids = set(adm_2022.iloc[tr_adm_idx]["patient_id"])
    va_pids = set(adm_2022.iloc[va_adm_idx]["patient_id"])

    tr_m = (is_2022 & sub["patient_id"].isin(tr_pids)).to_numpy()
    va_m = (is_2022 & sub["patient_id"].isin(va_pids)).to_numpy()
    te_m = is_te.to_numpy()

    state_val_cols = sorted([c for c in sub.columns if c.startswith("state_") and not c.endswith("_missing")])
    free_cols = list(BASELINE_COLS) + state_val_cols
    num_free = len(free_cols)

    x_free_list, m_free_list = [], []
    for col in free_cols:
        arr = sub[col].to_numpy(dtype=np.float32)
        if col.startswith("state_") and col.endswith(("_last", "_min", "_max")):
            key_mid = col[len("state_"):].rsplit("_", 1)[0]
            obs = (1.0 - sub[f"state_{key_mid}_missing"].to_numpy(dtype=np.float32)) * (~np.isnan(arr)).astype(np.float32)
        elif col.startswith("state_") and col.endswith("_age_h"):
            obs = (arr < 900.0).astype(np.float32)
        else:
            obs = (~np.isnan(arr)).astype(np.float32)
        x_free_list.append(np.where(obs > 0.5, arr, 0.0))
        m_free_list.append(obs)

    panel_groups: list[tuple[int, ...]] = []
    x_pan_list, m_pan_list, p_avail_list = [], [], []
    cur_idx = num_free

    for p_name in PANELS:
        act = (sub[f"actual_{p_name}"].to_numpy(dtype=np.float32) > 0.5).astype(np.float32)
        g_indices = []
        has_any_numeric = np.zeros(len(sub), dtype=np.float32)
        for a_key in PANEL_ANALYTES[p_name]:
            vals = sub[f"next_{p_name}_{a_key}"].to_numpy(dtype=np.float32)
            miss = sub[f"next_missing_{p_name}_{a_key}"].to_numpy(dtype=np.float32)
            obs = act * (1.0 - miss) * (~np.isnan(vals)).astype(np.float32)
            has_any_numeric = np.maximum(has_any_numeric, obs)
            x_pan_list.append(np.where(obs > 0.5, vals, 0.0))
            m_pan_list.append(obs)
            g_indices.append(cur_idx)
            cur_idx += 1
        panel_groups.append(tuple(g_indices))
        p_avail_list.append(act * has_any_numeric)

    X_all = torch.from_numpy(np.column_stack(x_free_list + x_pan_list).astype(np.float32))
    M_all = torch.from_numpy(np.column_stack(m_free_list + m_pan_list).astype(np.float32))
    P_all = torch.from_numpy(np.column_stack(p_avail_list).astype(np.float32))
    Y_all = torch.from_numpy(sub["target_y"].to_numpy(dtype=np.int64))

    te_sub = sub.loc[te_m]
    _, anon_cluster = np.unique(te_sub["patient_id"].to_numpy(), return_inverse=True)
    subgroups = {
        "All_2023_Holdout": np.ones(len(te_sub), dtype=bool),
        "Window_0_6h": (te_sub["window"] == "w0_6").to_numpy(),
        "Window_6_24h": (te_sub["window"] == "w6_24").to_numpy(),
        "Window_24_72h": (te_sub["window"] == "w24_72").to_numpy(),
        "CABG_Surgery": (te_sub["proc_cabg"] > 0.5).to_numpy(),
        "Valve_Surgery": (te_sub["proc_valve"] > 0.5).to_numpy(),
        "Aortic_Surgery": (te_sub["proc_aorta"] > 0.5).to_numpy(),
        "Comorbid_Diabetes": (te_sub["dx_diabetes"] > 0.5).to_numpy(),
        "Renal_Risk_CKD_or_CrHi": (
            (te_sub["dx_ckd"] > 0.5) | (te_sub["state_creatinine_last"].fillna(0) >= 106.0)
        ).to_numpy(),
    }

    summary = {
        "train_windows": int(tr_m.sum()),
        "val_windows": int(va_m.sum()),
        "test_windows": int(te_m.sum()),
        "train_admissions": int(len(tr_pids)),
        "val_admissions": int(len(va_pids)),
        "test_admissions": int(sub.loc[te_m, "patient_id"].nunique()),
        "train_event_rate": float(Y_all[tr_m].float().mean().item()),
        "val_event_rate": float(Y_all[va_m].float().mean().item()),
        "test_event_rate": float(Y_all[te_m].float().mean().item()),
        "num_free_features": int(num_free),
        "num_panel_features": int(X_all.shape[1] - num_free),
        "num_total_features": int(X_all.shape[1]),
    }
    del df, cohort_df, sub, sub_2022, adm_2022, te_sub

    s_tr, s_va, s_te, c_tr, c_va, c_te = _fit_transforms(
        X_all[tr_m], X_all[va_m], X_all[te_m],
        M_all[tr_m], M_all[va_m], M_all[te_m],
        num_con=X_all.shape[1], num_cat=0, seed=202603 + dev_seed,
        size_normal=1e-5, ratio_uniform=0.05,
    )

    return PeriopCohortSplit(
        task_name=task,
        num_free=num_free,
        num_total_features=X_all.shape[1],
        panel_names=PANELS,
        panel_groups=tuple(panel_groups),
        panel_costs=PANEL_COSTS.copy(),
        X_train_std=s_tr,
        X_val_std=s_va,
        X_test_std=s_te if allow_test else None,
        X_train_cdf=c_tr,
        X_val_cdf=c_va,
        X_test_cdf=c_te if allow_test else None,
        M_train=M_all[tr_m],
        M_val=M_all[va_m],
        M_test=M_all[te_m] if allow_test else None,
        P_avail_train=P_all[tr_m],
        P_avail_val=P_all[va_m],
        P_avail_test=P_all[te_m] if allow_test else None,
        y_train=Y_all[tr_m],
        y_val=Y_all[va_m],
        y_test=Y_all[te_m] if allow_test else None,
        test_cluster_idx=anon_cluster if allow_test else None,
        test_subgroups=subgroups if allow_test else None,
        cohort_summary=summary,
    )
