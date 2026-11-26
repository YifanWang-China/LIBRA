"""Read-Only, Zero-PII Tri-Cohort Clinical Loader for Experiment 106 (NMI Multi-Center Suite).

Covers 3 Independent Healthcare Systems across 2 Countries and 77 Hospitals (>75,000 ICU Admissions):
  1. `fuwai_decompensation`: Fuwai Cardiovascular Surgical Cohort (2022 dev -> 2023 prospective holdout,
                             45,781 test windows, 5 dynamic organ panels, non-uniform costs [1.0..1.5]).
  2. `fuwai_aki_6_72h`:      Fuwai Early Post-Op (0-6h) Dynamic Testing -> 6-72h Incident KDIGO AKI
                             (2,141 2023 prospective surgical admissions, 5 dynamic organ panels).
  3. `mimic_cvicu`:          MIMIC-IV Cardiovascular Surgical ICU (Beth Israel Deaconess Medical Center,
                             Boston, USA; 14,802 stays / 43,080 windows; 4 dynamic organ panels).
  4. `eicu_multicenter`:     eICU v2.0 Multi-Center Cardiac Surgical ICU (30,810 stays / 83,573 windows
                             across 75 US hospitals; locked test = 5,788 stays from 14 completely unseen
                             external US hospitals; 4 dynamic organ panels).

STRICT PRIVACY & CAUSAL GOVERNANCE (docs/INPUT_SCHEMA.md):
  - Strictly read-only access to existing workspace parquets; ZERO patient-level files, identifiers,
    timestamps, or predictions are ever written to disk.
  - All `patient_id` / `hospitalid` strings are immediately converted to anonymous 0..K-1 integer cluster
    indices in RAM (for clustered bootstrap 95% CIs) and deleted before returning.
  - Strictly causal pre-window baseline context (`< window_start_h`) + FIRST verified specimen report
    per `(patient_id, window, panel)` (eliminating repeat-order count/extremum leakage).
  - When `allow_test=False` (default during validation checks), all test tensors are withheld (`None`).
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
NPJ_V2_DIR = WORKSPACE / "experiments" / "periop_lab_agent" / "npj_dm_v2_20261117"
EXP100_DIR = ROOT / "experiments" / "100_scope_public_benchmarks"
EXP103_DIR = ROOT / "experiments" / "103_scope_v2_periop_nmi"

for _p in (str(EXP100_DIR), str(EXP103_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dataset103 import load_periop_cohort_v2  # noqa: E402
from datasets100 import _fit_transforms  # noqa: E402

TUBE_ML_MAP = {
    "blood_gas": 1.5,
    "cbc": 2.0,
    "chem_renal": 3.5,
    "coag_teg": 2.7,
    "coag": 2.7,
    "inflammation": 3.0,
}
REL_COST_MAP = {
    "blood_gas": 1.00,
    "cbc": 1.00,
    "chem_renal": 1.25,
    "coag_teg": 1.50,
    "coag": 1.50,
    "inflammation": 1.50,
}

FOUR_PANELS = ("blood_gas", "cbc", "chem_renal", "coag")
MIMIC_PANEL_ANALYTES: dict[str, tuple[str, ...]] = {
    "blood_gas": ("lactate", "ph", "pao2", "paco2", "base_excess", "k", "na", "cl", "glucose", "ion_ca"),
    "cbc": ("hb", "hct", "wbc", "platelet"),
    "chem_renal": ("creatinine", "bun", "k", "na", "cl", "bicarbonate", "anion_gap", "glucose", "ca"),
    "coag": ("inr", "pt", "aptt", "fibrinogen"),
}
EICU_PANEL_ANALYTES: dict[str, tuple[str, ...]] = {
    "blood_gas": ("lactate", "ph", "pao2", "paco2", "base_excess", "ion_ca"),
    "cbc": ("hb", "hct", "wbc", "platelet"),
    "chem_renal": ("creatinine", "bun", "k", "na", "cl", "bicarbonate", "anion_gap", "glucose", "ca"),
    "coag": ("inr", "pt", "aptt", "fibrinogen"),
}


@dataclass
class ClinicalCohortSplit:
    task_name: str
    cohort_label: str
    num_free: int
    num_total_features: int
    panel_names: tuple[str, ...]
    panel_groups: tuple[tuple[int, ...], ...]
    panel_costs: np.ndarray                 # shape [P]
    panel_tube_ml: np.ndarray               # shape [P] phlebotomy blood volume in mL
    X_train_std: torch.Tensor
    X_val_std: torch.Tensor
    X_test_std: torch.Tensor | None
    X_train_cdf: torch.Tensor
    X_val_cdf: torch.Tensor
    X_test_cdf: torch.Tensor | None
    M_train: torch.Tensor
    M_val: torch.Tensor
    M_test: torch.Tensor | None
    P_avail_train: torch.Tensor             # [N_tr, P]
    P_avail_val: torch.Tensor
    P_avail_test: torch.Tensor | None
    y_train: torch.Tensor
    y_val: torch.Tensor
    y_test: torch.Tensor | None
    test_cluster_idx: np.ndarray | None     # anonymous patient cluster 0..N_p-1
    test_hosp_cluster_idx: np.ndarray | None  # anonymous hospital cluster 0..N_h-1 (eICU 14 hospitals)
    test_subgroups: dict[str, np.ndarray] | None
    cohort_summary: dict[str, int | float]


def _load_external_icu_cohort(cohort_key: str, dev_seed: int = 0, allow_test: bool = False) -> ClinicalCohortSplit:
    """Strictly causal read-only loader for `mimic` (MIMIC-IV CVICU) and `eicu` (eICU 75 US Hospitals)."""
    folder = NPJ_V2_DIR / cohort_key
    assert (folder / "windows.parquet").is_file() and (folder / "events.parquet").is_file()

    windows = pd.read_parquet(folder / "windows.parquet").reset_index(drop=True)
    events = pd.read_parquet(folder / "events.parquet")
    reports = pd.read_parquet(folder / "reports.parquet")

    windows["patient_id"] = windows["patient_id"].astype(str)
    events["patient_id"] = events["patient_id"].astype(str)
    reports["patient_id"] = reports["patient_id"].astype(str)

    panels = FOUR_PANELS
    panel_analytes = MIMIC_PANEL_ANALYTES if cohort_key == "mimic" else EICU_PANEL_ANALYTES
    periods = ["pre_op", "w0_6", "w6_24", "w24_72"]
    win_names = ["w0_6", "w6_24", "w24_72"]
    win_starts = {"w0_6": 0.0, "w6_24": 6.0, "w24_72": 24.0}

    pids = pd.Index(windows["patient_id"].drop_duplicates())
    all_keys = sorted(set(k for ks in panel_analytes.values() for k in ks))
    n_pat, n_per, n_key = len(pids), len(periods), len(all_keys)

    # Sort events strictly chronologically to build (a) pre-window history and (b) FIRST-report panel values
    ev = events[events["panel"].isin(panels) & events["window"].isin(periods) & events["key"].isin(all_keys)].copy()
    ev = ev.sort_values("rel_h", kind="stable")
    ev["seq_ord"] = np.arange(len(ev), dtype=np.int32)

    # 1. Pre-window longitudinal analyte state tensors (n_pat, 4_periods, n_key)
    hist_grp = ev.groupby(["patient_id", "window", "key"], observed=True).agg(
        last=("value", "last"),
        minimum=("value", "min"),
        maximum=("value", "max"),
        hours=("rel_h", "last"),
        order=("seq_ord", "last"),
    ).reset_index()

    p_ix = pids.get_indexer(hist_grp["patient_id"])
    w_ix = hist_grp["window"].map({w: i for i, w in enumerate(periods)}).to_numpy(int)
    k_ix = hist_grp["key"].map({k: i for i, k in enumerate(all_keys)}).to_numpy(int)

    t_last = np.full((n_pat, n_per, n_key), np.nan, dtype=np.float32)
    t_min = np.full((n_pat, n_per, n_key), np.inf, dtype=np.float32)
    t_max = np.full((n_pat, n_per, n_key), -np.inf, dtype=np.float32)
    t_hrs = np.full((n_pat, n_per, n_key), np.nan, dtype=np.float32)
    t_ord = np.full((n_pat, n_per, n_key), -1, dtype=np.int32)

    t_last[p_ix, w_ix, k_ix] = hist_grp["last"].to_numpy(np.float32)
    t_min[p_ix, w_ix, k_ix] = hist_grp["minimum"].to_numpy(np.float32)
    t_max[p_ix, w_ix, k_ix] = hist_grp["maximum"].to_numpy(np.float32)
    t_hrs[p_ix, w_ix, k_ix] = hist_grp["hours"].to_numpy(np.float32)
    t_ord[p_ix, w_ix, k_ix] = hist_grp["order"].to_numpy(np.int32)

    # Prior report count per (patient_id, period)
    rep_sub = reports[reports["panel"].isin(panels) & reports["window"].isin(periods)].drop_duplicates(
        ["patient_id", "window", "panel", "report_id"]
    )
    rep_cnt_grp = rep_sub.groupby(["patient_id", "window"], observed=True).size().reset_index(name="cnt")
    t_repcnt = np.zeros((n_pat, n_per), dtype=np.float32)
    t_repcnt[
        pids.get_indexer(rep_cnt_grp["patient_id"]),
        rep_cnt_grp["window"].map({w: i for i, w in enumerate(periods)}).to_numpy(int),
    ] = rep_cnt_grp["cnt"].to_numpy(np.float32)

    # Assemble free baseline matrix per window row (strictly periods 0..stg, i.e. < w_lo!)
    n_rows = len(windows)
    row_pat = pids.get_indexer(windows["patient_id"])
    row_stg = windows["window"].map({w: i for i, w in enumerate(win_names)}).to_numpy(int)

    if cohort_key == "mimic":
        stat_cols = ["age", "female", "csurg_flag", "cvicu_flag", "adm_emergency", "adm_elective", "window_start_h"]
    else:
        stat_cols = ["age", "female", "cabg_flag", "valve_flag", "csicu_flag", "teaching", "window_start_h"]

    x_stat = windows[stat_cols].to_numpy(dtype=np.float32)
    m_stat = (~np.isnan(x_stat)).astype(np.float32)
    x_stat = np.where(m_stat > 0.5, x_stat, 0.0)

    stg_oh = np.zeros((n_rows, 3), dtype=np.float32)
    stg_oh[np.arange(n_rows), row_stg] = 1.0
    m_stg = np.ones((n_rows, 3), dtype=np.float32)

    prior_rc = np.zeros((n_rows, 1), dtype=np.float32)
    last_mat = np.zeros((n_rows, n_key), dtype=np.float32)
    min_mat = np.zeros((n_rows, n_key), dtype=np.float32)
    max_mat = np.zeros((n_rows, n_key), dtype=np.float32)
    age_mat = np.zeros((n_rows, n_key), dtype=np.float32)
    obs_mat = np.zeros((n_rows, n_key), dtype=np.float32)

    for stg in range(3):
        rm = row_stg == stg
        ri = np.flatnonzero(rm)
        pi = row_pat[ri]
        # Slice periods 0..stg inclusive (where 0=pre_op, 1=w0_6, 2=w6_24 -> strictly prior to stg+1!)
        ord_s = t_ord[pi, :stg + 1, :]  # [len, stg+1, n_key]
        best_p = ord_s.argmax(axis=1)
        has_obs = ord_s.max(axis=1) >= 0  # [len, n_key]
        obs_f = has_obs.astype(np.float32)

        lv = np.take_along_axis(t_last[pi, :stg + 1, :], best_p[:, None, :], axis=1)[:, 0]
        lh = np.take_along_axis(t_hrs[pi, :stg + 1, :], best_p[:, None, :], axis=1)[:, 0]
        mnv = t_min[pi, :stg + 1, :].min(axis=1)
        mxv = t_max[pi, :stg + 1, :].max(axis=1)
        agv = np.clip(win_starts[win_names[stg]] - lh, 0.0, 720.0)

        obs_mat[ri] = obs_f
        last_mat[ri] = np.where(has_obs & np.isfinite(lv), lv, 0.0)
        min_mat[ri] = np.where(has_obs & np.isfinite(mnv), mnv, 0.0)
        max_mat[ri] = np.where(has_obs & np.isfinite(mxv), mxv, 0.0)
        age_mat[ri] = np.where(has_obs & np.isfinite(agv), agv, 0.0)
        prior_rc[ri, 0] = t_repcnt[pi, :stg + 1].sum(axis=1)

    x_free = np.concatenate([x_stat, stg_oh, prior_rc, last_mat, min_mat, max_mat, age_mat], axis=1).astype(np.float32)
    m_free = np.concatenate([m_stat, m_stg, np.ones((n_rows, 1), dtype=np.float32), obs_mat, obs_mat, obs_mat, obs_mat], axis=1).astype(np.float32)
    num_free = x_free.shape[1]

    # 2. First-Report Causal Acquirable Panel Features in Current Window
    post_ev = ev[ev["window"].isin(win_names)].copy()
    first_grp = post_ev.groupby(["patient_id", "window", "panel", "key"], observed=True)["value"].first().unstack(["panel", "key"])
    win_mindex = pd.MultiIndex.from_frame(windows[["patient_id", "window"]])
    first_aligned = first_grp.reindex(win_mindex)

    panel_groups: list[tuple[int, ...]] = []
    x_pan_list, m_pan_list, p_avail_list = [], [], []
    cur_idx = num_free

    for p_name in panels:
        g_indices = []
        has_any = np.zeros(n_rows, dtype=np.float32)
        for a_key in panel_analytes[p_name]:
            if (p_name, a_key) in first_aligned.columns:
                vals = first_aligned[(p_name, a_key)].to_numpy(dtype=np.float32)
                obs = np.isfinite(vals).astype(np.float32)
                vals_clean = np.where(obs > 0.5, vals, 0.0)
            else:
                vals_clean = np.zeros(n_rows, dtype=np.float32)
                obs = np.zeros(n_rows, dtype=np.float32)
            has_any = np.maximum(has_any, obs)
            x_pan_list.append(vals_clean)
            m_pan_list.append(obs)
            g_indices.append(cur_idx)
            cur_idx += 1
        panel_groups.append(tuple(g_indices))
        p_avail_list.append(has_any)

    X_all = torch.from_numpy(np.column_stack([x_free] + x_pan_list).astype(np.float32))
    M_all = torch.from_numpy(np.column_stack([m_free] + m_pan_list).astype(np.float32))
    P_all = torch.from_numpy(np.column_stack(p_avail_list).astype(np.float32))
    Y_all = torch.from_numpy(windows["event"].to_numpy(dtype=np.int64))

    tr_m = (windows["partition"] == "development").to_numpy()
    va_m = (windows["partition"] == "calibration").to_numpy()
    te_m = (windows["partition"] == "test").to_numpy()

    te_win = windows.loc[te_m]
    _, anon_pat_cluster = np.unique(te_win["patient_id"].to_numpy(), return_inverse=True)
    if "hospitalid" in te_win.columns:
        _, anon_hosp_cluster = np.unique(te_win["hospitalid"].astype(str).to_numpy(), return_inverse=True)
        n_test_hosps = int(te_win["hospitalid"].nunique())
    else:
        anon_hosp_cluster = None
        n_test_hosps = 1

    subgroups: dict[str, np.ndarray] = {
        "All_Holdout": np.ones(len(te_win), dtype=bool),
        "Window_0_6h": (te_win["window"] == "w0_6").to_numpy(),
        "Window_6_24h": (te_win["window"] == "w6_24").to_numpy(),
        "Window_24_72h": (te_win["window"] == "w24_72").to_numpy(),
        "Age_ge_70": (te_win["age"] >= 70.0).to_numpy(),
        "Age_lt_70": (te_win["age"] < 70.0).to_numpy(),
        "Female": (te_win["female"] > 0.5).to_numpy(),
        "Male": (te_win["female"] <= 0.5).to_numpy(),
    }
    if cohort_key == "eicu":
        subgroups["Teaching_Hospital"] = (te_win["teaching"] > 0.5).to_numpy()
        subgroups["NonTeaching_Hospital"] = (te_win["teaching"] <= 0.5).to_numpy()

    summary = {
        "train_windows": int(tr_m.sum()),
        "val_windows": int(va_m.sum()),
        "test_windows": int(te_m.sum()),
        "train_admissions": int(windows.loc[tr_m, "patient_id"].nunique()),
        "val_admissions": int(windows.loc[va_m, "patient_id"].nunique()),
        "test_admissions": int(te_win["patient_id"].nunique()),
        "test_hospitals": n_test_hosps,
        "train_event_rate": float(Y_all[tr_m].float().mean().item()),
        "val_event_rate": float(Y_all[va_m].float().mean().item()),
        "test_event_rate": float(Y_all[te_m].float().mean().item()),
        "num_free_features": int(num_free),
        "num_panel_features": int(X_all.shape[1] - num_free),
        "num_total_features": int(X_all.shape[1]),
    }

    del windows, events, reports, ev, post_ev, first_grp, first_aligned, te_win

    s_tr, s_va, s_te, c_tr, c_va, c_te = _fit_transforms(
        X_all[tr_m], X_all[va_m], X_all[te_m],
        M_all[tr_m], M_all[va_m], M_all[te_m],
        num_con=X_all.shape[1], num_cat=0, seed=202610 + dev_seed,
        size_normal=1e-5, ratio_uniform=0.05,
    )

    costs = np.array([REL_COST_MAP[p] for p in panels], dtype=np.float32)
    tubes = np.array([TUBE_ML_MAP[p] for p in panels], dtype=np.float32)
    label = "MIMIC-IV CVICU (Boston, USA)" if cohort_key == "mimic" else "eICU v2.0 (14 External US Hospitals)"
    tname = "mimic_cvicu" if cohort_key == "mimic" else "eicu_multicenter"

    return ClinicalCohortSplit(
        task_name=tname,
        cohort_label=label,
        num_free=num_free,
        num_total_features=X_all.shape[1],
        panel_names=panels,
        panel_groups=tuple(panel_groups),
        panel_costs=costs,
        panel_tube_ml=tubes,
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
        test_cluster_idx=anon_pat_cluster if allow_test else None,
        test_hosp_cluster_idx=anon_hosp_cluster if allow_test else None,
        test_subgroups=subgroups if allow_test else None,
        cohort_summary=summary,
    )


def load_clinical_task(task_name: str, dev_seed: int = 0, allow_test: bool = False) -> ClinicalCohortSplit:
    """Unified entry point for all 4 clinical tasks across Fuwai, MIMIC-IV, and eICU v2.0."""
    key = task_name.lower().strip()
    if key in ("fuwai_decompensation", "critical_decompensation"):
        sp = load_periop_cohort_v2("critical_decompensation", dev_seed=dev_seed, allow_test=allow_test)
        tubes = np.array([TUBE_ML_MAP[p] for p in sp.panel_names], dtype=np.float32)
        return ClinicalCohortSplit(
            task_name="fuwai_decompensation",
            cohort_label="Fuwai Prospective Holdout (2022->2023)",
            num_free=sp.num_free,
            num_total_features=sp.num_total_features,
            panel_names=sp.panel_names,
            panel_groups=sp.panel_groups,
            panel_costs=sp.panel_costs,
            panel_tube_ml=tubes,
            X_train_std=sp.X_train_std,
            X_val_std=sp.X_val_std,
            X_test_std=sp.X_test_std,
            X_train_cdf=sp.X_train_cdf,
            X_val_cdf=sp.X_val_cdf,
            X_test_cdf=sp.X_test_cdf,
            M_train=sp.M_train,
            M_val=sp.M_val,
            M_test=sp.M_test,
            P_avail_train=sp.P_avail_train,
            P_avail_val=sp.P_avail_val,
            P_avail_test=sp.P_avail_test,
            y_train=sp.y_train,
            y_val=sp.y_val,
            y_test=sp.y_test,
            test_cluster_idx=sp.test_cluster_idx,
            test_hosp_cluster_idx=None,
            test_subgroups=sp.test_subgroups,
            cohort_summary={**sp.cohort_summary, "test_hospitals": 1},
        )

    if key in ("fuwai_aki_6_72h", "future_aki_6_72h"):
        sp = load_periop_cohort_v2("future_aki_6_72h", dev_seed=dev_seed, allow_test=allow_test)
        tubes = np.array([TUBE_ML_MAP[p] for p in sp.panel_names], dtype=np.float32)
        return ClinicalCohortSplit(
            task_name="fuwai_aki_6_72h",
            cohort_label="Fuwai Incident 6-72h KDIGO AKI (2022->2023)",
            num_free=sp.num_free,
            num_total_features=sp.num_total_features,
            panel_names=sp.panel_names,
            panel_groups=sp.panel_groups,
            panel_costs=sp.panel_costs,
            panel_tube_ml=tubes,
            X_train_std=sp.X_train_std,
            X_val_std=sp.X_val_std,
            X_test_std=sp.X_test_std,
            X_train_cdf=sp.X_train_cdf,
            X_val_cdf=sp.X_val_cdf,
            X_test_cdf=sp.X_test_cdf,
            M_train=sp.M_train,
            M_val=sp.M_val,
            M_test=sp.M_test,
            P_avail_train=sp.P_avail_train,
            P_avail_val=sp.P_avail_val,
            P_avail_test=sp.P_avail_test,
            y_train=sp.y_train,
            y_val=sp.y_val,
            y_test=sp.y_test,
            test_cluster_idx=sp.test_cluster_idx,
            test_hosp_cluster_idx=None,
            test_subgroups=sp.test_subgroups,
            cohort_summary={**sp.cohort_summary, "test_hospitals": 1},
        )

    if key == "mimic_cvicu":
        return _load_external_icu_cohort("mimic", dev_seed=dev_seed, allow_test=allow_test)

    if key == "eicu_multicenter":
        return _load_external_icu_cohort("eicu", dev_seed=dev_seed, allow_test=allow_test)

    raise ValueError(f"Unknown clinical task {task_name!r}")
