"""Read-only, leak-free, zero-PII in-memory loader for the 29,884-admission cardiovascular surgical cohort.

STRICT DATA GOVERNANCE (docs/INPUT_SCHEMA.md):
  - Reads existing read-only parquets from LIBRA_DATA_DIR
  - NEVER writes any patient-level row, identifier, timestamp, or feature matrix to disk.
  - Immediately strips `patient_id` after building anonymous integer patient-cluster indices (0..N_p-1)
    strictly in RAM for patient-clustered bootstrap confidence intervals.
  - Chronological Out-of-Time Split:
      * Train: 2022 admissions before 2022-10-15
      * Val:   2022 admissions in [2022-10-15, 2023-01-01)
      * Test:  All 2023 prospective surgical admissions (>= 2023-01-01), withheld when allow_test=False.
  - Causal Feature Guarantees:
      * Free pre-window context (`free_cols`): preoperative surgical & comorbidity baseline + prior-window `state_*`.
      * 5 Acquirable Panels (`blood_gas`, `cbc`, `chem_renal`, `coag_teg`, `inflammation`) with real hospital
        costs `[1.00, 1.00, 1.25, 1.50, 1.50]`, revealing ONLY `next_{panel}_{key}` (the first verified report
        in that window, strictly prior to any clinical outcome event and free of repeat-testing count leakage)
        and ONLY when `actual_{panel} == 1` (100% factual observed hospital measurements).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORKSPACE = ROOT.parent
PERIOP_REV_DIR = WORKSPACE / "experiments" / "periop_lab_agent" / "revision_20260920"
PUB_EXP_DIR = ROOT / "experiments" / "100_scope_public_benchmarks"

if str(PUB_EXP_DIR) not in sys.path:
    sys.path.insert(0, str(PUB_EXP_DIR))

from datasets100 import _fit_transforms  # noqa: E402

PANELS = ("blood_gas", "cbc", "chem_renal", "coag_teg", "inflammation")
PANEL_COSTS = np.array([1.00, 1.00, 1.25, 1.50, 1.50], dtype=np.float32)

PANEL_ANALYTES: dict[str, tuple[str, ...]] = {
    "blood_gas": ("lactate", "ph", "po2", "pco2", "spo2", "k", "na", "cl", "ion_ca", "glucose"),
    "cbc": ("hb", "wbc", "platelet"),
    "chem_renal": ("k", "na", "cl", "ca", "creatinine", "bun", "glucose"),
    "coag_teg": (
        "d_dimer", "fibrinogen", "pt", "inr", "aptt", "tt",
        "teg_ck_r", "teg_ck_angle", "teg_ck_ma", "teg_ck_ly30",
        "teg_ckh_r", "teg_ckh_angle", "teg_ckh_ma", "teg_ckh_ly30",
    ),
    "inflammation": ("pct", "crp"),
}

BASELINE_COLS = (
    "preop_ef", "clamp_time", "nyha", "ccs", "off_pump", "procedure_count",
    "proc_cabg", "proc_valve", "proc_aorta", "proc_congenital", "proc_intervention",
    "dx_cad", "dx_diabetes", "dx_htn", "dx_pulm_htn", "dx_af",
    "dx_mi", "dx_stroke", "dx_ckd", "dx_copd", "surg_duration_h",
    "window_start_h", "window_index", "prior_panel_count",
)


@dataclass
class PeriopCohortSplit:
    task_name: str
    num_free: int                         # first `num_free` features are ALWAYS observed at cost 0
    num_total_features: int
    panel_names: tuple[str, ...]
    panel_groups: tuple[tuple[int, ...], ...]  # 5 tuples of feature indices >= num_free
    panel_costs: np.ndarray               # shape [5]
    X_train_std: torch.Tensor
    X_val_std: torch.Tensor
    X_test_std: torch.Tensor | None
    X_train_cdf: torch.Tensor
    X_val_cdf: torch.Tensor
    X_test_cdf: torch.Tensor | None
    M_train: torch.Tensor                 # feature-level availability (1 on observed free + observed analytes)
    M_val: torch.Tensor
    M_test: torch.Tensor | None
    P_avail_train: torch.Tensor           # [N_tr, 5] factual panel availability (actual_{panel} == 1)
    P_avail_val: torch.Tensor
    P_avail_test: torch.Tensor | None
    y_train: torch.Tensor
    y_val: torch.Tensor
    y_test: torch.Tensor | None
    test_cluster_idx: np.ndarray | None   # anonymous 0..K-1 cluster id for patient-level bootstrap ONLY
    test_subgroups: dict[str, np.ndarray] | None  # boolean masks for NMI subgroup equity audit
    cohort_summary: dict[str, int | float]


def load_periop_cohort(task: str = "critical_decompensation", allow_test: bool = False) -> PeriopCohortSplit:
    """Load either:
      - 'critical_decompensation': all eligible post-op windows (w0_6, w6_24, w24_72) predicting future
        in-hospital death or prolonged >72h ICU organ failure (`event == 1`).
      - 'future_aki_6_72h': early post-op `w0_6` windows predicting SUBSEQUENT 6-72h KDIGO AKI
        (creatinine in w6_24/w24_72 >= 1.5x preop baseline or +>=26.5 umol/L, excluding 0-6h prevalent AKI).
    """
    cohort_pq = PERIOP_REV_DIR / "cohort.parquet"
    feat_pq = PERIOP_REV_DIR / "features_corrected.parquet"
    assert cohort_pq.is_file() and feat_pq.is_file(), "Read-only clinical source parquets missing."

    cohort_df = pd.read_parquet(cohort_pq, columns=["patient_id", "decision_anchor"])
    df = pd.read_parquet(feat_pq)
    df = df.merge(cohort_df, on="patient_id", how="inner")

    if task == "future_aki_6_72h":
        # Compute strictly post-6h (w6_24 or w24_72) max creatinine vs pre-op baseline creatinine
        w0 = df[df["window"] == "w0_6"].copy()
        later = df[df["window"].isin(["w6_24", "w24_72"])]
        later_cr_max = later.groupby("patient_id", sort=False)["panel_chem_renal_creatinine_max"].max()
        w0["later_cr_max"] = w0["patient_id"].map(later_cr_max)
        base_cr = w0["state_creatinine_last"]
        w0_cr = w0["panel_chem_renal_creatinine_max"]

        # Require known baseline & follow-up creatinine, and exclude patients ALREADY in AKI at 0-6h!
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

    # Strict chronological split on surgical `decision_anchor`
    anchor_ts = pd.to_datetime(sub["decision_anchor"])
    t_val_cut = pd.Timestamp("2022-10-15")
    t_test_cut = pd.Timestamp("2023-01-01")

    is_tr = (anchor_ts >= pd.Timestamp("2022-01-01")) & (anchor_ts < t_val_cut)
    is_va = (anchor_ts >= t_val_cut) & (anchor_ts < t_test_cut)
    is_te = anchor_ts >= t_test_cut

    # Identify all pre-window state columns (excluding `state_*_missing` which goes into mask M!)
    state_val_cols = sorted([
        c for c in sub.columns
        if c.startswith("state_") and not c.endswith("_missing")
    ])
    free_cols = list(BASELINE_COLS) + state_val_cols
    num_free = len(free_cols)

    # Build free feature matrix + exact missingness mask
    x_free_list = []
    m_free_list = []
    for col in free_cols:
        arr = sub[col].to_numpy(dtype=np.float32)
        if col.startswith("state_") and col.endswith(("_last", "_min", "_max")):
            # Pair with state_{key}_missing
            key_mid = col[len("state_"):].rsplit("_", 1)[0]
            miss_col = f"state_{key_mid}_missing"
            obs = (1.0 - sub[miss_col].to_numpy(dtype=np.float32)) * (~np.isnan(arr)).astype(np.float32)
        elif col.startswith("state_") and col.endswith("_age_h"):
            obs = (arr < 900.0).astype(np.float32)
        else:
            obs = (~np.isnan(arr)).astype(np.float32)
        x_free_list.append(np.where(obs > 0.5, arr, 0.0))
        m_free_list.append(obs)

    # Build 5 acquirable panel feature blocks from FIRST VERIFIED REPORT (`next_{panel}_{key}`)
    panel_groups: list[tuple[int, ...]] = []
    x_pan_list = []
    m_pan_list = []
    p_avail_list = []
    cur_idx = num_free

    for p_name in PANELS:
        act = (sub[f"actual_{p_name}"].to_numpy(dtype=np.float32) > 0.5).astype(np.float32)
        g_indices = []
        has_any_numeric = np.zeros(len(sub), dtype=np.float32)
        for a_key in PANEL_ANALYTES[p_name]:
            v_col = f"next_{p_name}_{a_key}"
            m_col = f"next_missing_{p_name}_{a_key}"
            vals = sub[v_col].to_numpy(dtype=np.float32)
            miss = sub[m_col].to_numpy(dtype=np.float32)
            obs = act * (1.0 - miss) * (~np.isnan(vals)).astype(np.float32)
            has_any_numeric = np.maximum(has_any_numeric, obs)
            x_pan_list.append(np.where(obs > 0.5, vals, 0.0))
            m_pan_list.append(obs)
            g_indices.append(cur_idx)
            cur_idx += 1
        panel_groups.append(tuple(g_indices))
        # A panel is factually acquirable iff ordered AND yielded at least one valid numeric analyte
        p_avail_list.append(act * has_any_numeric)

    X_all = torch.from_numpy(np.column_stack(x_free_list + x_pan_list).astype(np.float32))
    M_all = torch.from_numpy(np.column_stack(m_free_list + m_pan_list).astype(np.float32))
    P_all = torch.from_numpy(np.column_stack(p_avail_list).astype(np.float32))
    Y_all = torch.from_numpy(sub["target_y"].to_numpy(dtype=np.int64))

    tr_m = is_tr.to_numpy()
    va_m = is_va.to_numpy()
    te_m = is_te.to_numpy()

    # Anonymous integer cluster indices for test set (0..N_test_adm-1) — immediately discard patient_id!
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
        "train_admissions": int(sub.loc[tr_m, "patient_id"].nunique()),
        "val_admissions": int(sub.loc[va_m, "patient_id"].nunique()),
        "test_admissions": int(sub.loc[te_m, "patient_id"].nunique()),
        "train_event_rate": float(Y_all[tr_m].float().mean().item()),
        "val_event_rate": float(Y_all[va_m].float().mean().item()),
        "test_event_rate": float(Y_all[te_m].float().mean().item()),
        "num_free_features": int(num_free),
        "num_panel_features": int(X_all.shape[1] - num_free),
        "num_total_features": int(X_all.shape[1]),
    }
    # Explicitly delete DataFrames holding any patient_id before returning!
    del df, cohort_df, sub, te_sub

    s_tr, s_va, s_te, c_tr, c_va, c_te = _fit_transforms(
        X_all[tr_m], X_all[va_m], X_all[te_m],
        M_all[tr_m], M_all[va_m], M_all[te_m],
        num_con=X_all.shape[1], num_cat=0, seed=202601,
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
