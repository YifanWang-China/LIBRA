"""Harmonized Cross-System Clinical Data Loader & Mechanistic Stratifier (Experiment 107).

Supports:
  1. Zero-Shot Cross-Healthcare-System Transfer (`mimic_to_eicu` and `eicu_to_mimic`):
     - Harmonized 122-feature schema (99 shared baseline/longitudinal features + 23 analytes across
       the 4 shared organ panels: BloodGas[6], CBC[4], Chem/Renal[9], Coag[4]).
     - Strict Zero-Label Target Standardization:
       * Source (train/val) standardized via source `train` Standardizer + VectorEmpiricalCDF.
       * Target locked test standardized ONLY via target UNLABELED `development` (`tr_m`) mean/SD
         & empirical CDF quantiles (0 target labels, 0 target test rows touched!), resolving unit
         shift (e.g., MIMIC `ion_ca` mmol/L 1.14 vs eICU mg/dL 4.30) without label leakage.
  2. Anonymous boolean test subgroup extractor (`get_lactate_recency_mask`) for mechanistic
     routing interpretability on `eicu_multicenter` and `mimic_cvicu`.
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
EXP100_DIR = ROOT / "experiments" / "100_scope_public_benchmarks"
EXP106_DIR = ROOT / "experiments" / "106_libra_tricohort_nmi"

for _p in (str(EXP100_DIR), str(EXP106_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dataset106 import EICU_PANEL_ANALYTES, FOUR_PANELS, NPJ_V2_DIR, REL_COST_MAP, TUBE_ML_MAP  # noqa: E402
from datasets100 import _fit_transforms  # noqa: E402

SHARED_PANEL_ANALYTES: dict[str, tuple[str, ...]] = {
    p: tuple(EICU_PANEL_ANALYTES[p]) for p in FOUR_PANELS
}


@dataclass
class CrossSystemTransferSplit:
    direction: str
    source_label: str
    target_label: str
    num_free: int
    num_total_features: int
    panel_names: tuple[str, ...]
    panel_groups: tuple[tuple[int, ...], ...]
    panel_costs: np.ndarray
    panel_tube_ml: np.ndarray
    # Source (training & validation strictly on Source)
    X_src_train_std: torch.Tensor
    X_src_val_std: torch.Tensor
    X_src_train_cdf: torch.Tensor
    X_src_val_cdf: torch.Tensor
    M_src_train: torch.Tensor
    M_src_val: torch.Tensor
    P_avail_src_train: torch.Tensor
    P_avail_src_val: torch.Tensor
    y_src_train: torch.Tensor
    y_src_val: torch.Tensor
    # Target locked test (withheld when allow_test=False; standardized using target unlabeled dev ONLY!)
    X_tgt_test_std: torch.Tensor | None
    X_tgt_test_cdf: torch.Tensor | None
    M_tgt_test: torch.Tensor | None
    P_avail_tgt_test: torch.Tensor | None
    y_tgt_test: torch.Tensor | None
    tgt_cluster_idx: np.ndarray | None
    tgt_hosp_cluster_idx: np.ndarray | None
    tgt_subgroups: dict[str, np.ndarray] | None
    metadata: dict[str, int | float]


def _extract_harmonized_raw(cohort_key: str) -> dict:
    folder = NPJ_V2_DIR / cohort_key
    assert (folder / "windows.parquet").is_file() and (folder / "events.parquet").is_file()

    windows = pd.read_parquet(folder / "windows.parquet").reset_index(drop=True)
    events = pd.read_parquet(folder / "events.parquet")
    reports = pd.read_parquet(folder / "reports.parquet")

    windows["patient_id"] = windows["patient_id"].astype(str)
    events["patient_id"] = events["patient_id"].astype(str)
    reports["patient_id"] = reports["patient_id"].astype(str)

    panels = FOUR_PANELS
    periods = ["pre_op", "w0_6", "w6_24", "w24_72"]
    win_names = ["w0_6", "w6_24", "w24_72"]
    win_starts = {"w0_6": 0.0, "w6_24": 6.0, "w24_72": 24.0}

    pids = pd.Index(windows["patient_id"].drop_duplicates())
    all_keys = sorted(set(k for ks in SHARED_PANEL_ANALYTES.values() for k in ks))
    assert len(all_keys) == 23, f"Expected 23 shared analytes, got {len(all_keys)}"
    n_pat, n_per, n_key = len(pids), len(periods), len(all_keys)

    ev = events[events["panel"].isin(panels) & events["window"].isin(periods) & events["key"].isin(all_keys)].copy()
    ev = ev.sort_values("rel_h", kind="stable")
    ev["seq_ord"] = np.arange(len(ev), dtype=np.int32)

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

    rep_sub = reports[reports["panel"].isin(panels) & reports["window"].isin(periods)].drop_duplicates(
        ["patient_id", "window", "panel", "report_id"]
    )
    rep_cnt_grp = rep_sub.groupby(["patient_id", "window"], observed=True).size().reset_index(name="cnt")
    t_repcnt = np.zeros((n_pat, n_per), dtype=np.float32)
    t_repcnt[
        pids.get_indexer(rep_cnt_grp["patient_id"]),
        rep_cnt_grp["window"].map({w: i for i, w in enumerate(periods)}).to_numpy(int),
    ] = rep_cnt_grp["cnt"].to_numpy(np.float32)

    n_rows = len(windows)
    row_pat = pids.get_indexer(windows["patient_id"])
    row_stg = windows["window"].map({w: i for i, w in enumerate(win_names)}).to_numpy(int)

    # Strictly shared static schema across MIMIC and eICU: [age, female, window_start_h] + 3 stage one-hot + prior_rc
    stat_cols = ["age", "female", "window_start_h"]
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
        ord_s = t_ord[pi, :stg + 1, :]
        best_p = ord_s.argmax(axis=1)
        has_obs = ord_s.max(axis=1) >= 0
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
    assert num_free == 99, f"Expected 99 harmonized free features, got {num_free}"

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
        for a_key in SHARED_PANEL_ANALYTES[p_name]:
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
    assert X_all.shape[1] == 122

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

    subgroups = {
        "All_Holdout": np.ones(len(te_win), dtype=bool),
        "Age_ge_70": (te_win["age"] >= 70.0).to_numpy(),
        "Age_lt_70": (te_win["age"] < 70.0).to_numpy(),
        "Female": (te_win["female"] > 0.5).to_numpy(),
        "Male": (te_win["female"] <= 0.5).to_numpy(),
    }
    if cohort_key == "eicu":
        subgroups["Teaching_Hospital"] = (te_win["teaching"] > 0.5).to_numpy()
        subgroups["NonTeaching_Hospital"] = (te_win["teaching"] <= 0.5).to_numpy()

    del windows, events, reports, ev, post_ev, first_grp, first_aligned, te_win
    return {
        "X_all": X_all,
        "M_all": M_all,
        "P_all": P_all,
        "Y_all": Y_all,
        "tr_m": tr_m,
        "va_m": va_m,
        "te_m": te_m,
        "num_free": num_free,
        "panel_groups": tuple(panel_groups),
        "pat_clusters": anon_pat_cluster,
        "hosp_clusters": anon_hosp_cluster,
        "subgroups": subgroups,
        "n_test_hosps": n_test_hosps,
    }


def load_harmonized_transfer_task(direction: str, dev_seed: int = 0, allow_test: bool = False) -> CrossSystemTransferSplit:
    """Load strictly aligned cross-system transfer task with ZERO-LABEL target standardization."""
    key = direction.lower().strip()
    if key == "mimic_to_eicu":
        src_key, tgt_key = "mimic", "eicu"
        src_lbl = "MIMIC-IV CVICU (Boston, USA)"
        tgt_lbl = "eICU v2.0 (14 External US Hospitals)"
    elif key == "eicu_to_mimic":
        src_key, tgt_key = "eicu", "mimic"
        src_lbl = "eICU v2.0 (61 Source US Hospitals)"
        tgt_lbl = "MIMIC-IV CVICU (Boston, USA)"
    else:
        raise ValueError(f"Unknown direction {direction!r}")

    src = _extract_harmonized_raw(src_key)
    tgt = _extract_harmonized_raw(tgt_key)

    # 1. Source standardization fit strictly on Source train
    s_tr, s_va, _, c_tr, c_va, _ = _fit_transforms(
        src["X_all"][src["tr_m"]], src["X_all"][src["va_m"]], src["X_all"][src["va_m"]],
        src["M_all"][src["tr_m"]], src["M_all"][src["va_m"]], src["M_all"][src["va_m"]],
        num_con=122, num_cat=0, seed=202700 + dev_seed,
        size_normal=1e-5, ratio_uniform=0.05,
    )
    # 2. Target test standardization fit ONLY on Target UNLABELED development partition (`tr_m`, 0 labels, 0 test rows!)
    _, _, s_tgt_te, _, _, c_tgt_te = _fit_transforms(
        tgt["X_all"][tgt["tr_m"]], tgt["X_all"][tgt["va_m"]], tgt["X_all"][tgt["te_m"]],
        tgt["M_all"][tgt["tr_m"]], tgt["M_all"][tgt["va_m"]], tgt["M_all"][tgt["te_m"]],
        num_con=122, num_cat=0, seed=202700 + dev_seed,
        size_normal=1e-5, ratio_uniform=0.05,
    )

    costs = np.array([REL_COST_MAP[p] for p in FOUR_PANELS], dtype=np.float32)
    tubes = np.array([TUBE_ML_MAP[p] for p in FOUR_PANELS], dtype=np.float32)
    meta = {
        "src_train_windows": int(src["tr_m"].sum()),
        "src_val_windows": int(src["va_m"].sum()),
        "tgt_unlabeled_dev_windows": int(tgt["tr_m"].sum()),
        "tgt_test_windows": int(tgt["te_m"].sum()),
        "tgt_test_hospitals": int(tgt["n_test_hosps"]),
        "src_event_rate": float(src["Y_all"][src["tr_m"]].float().mean().item()),
        "tgt_test_event_rate": float(tgt["Y_all"][tgt["te_m"]].float().mean().item()) if allow_test else -1.0,
    }

    return CrossSystemTransferSplit(
        direction=key,
        source_label=src_lbl,
        target_label=tgt_lbl,
        num_free=99,
        num_total_features=122,
        panel_names=FOUR_PANELS,
        panel_groups=src["panel_groups"],
        panel_costs=costs,
        panel_tube_ml=tubes,
        X_src_train_std=s_tr,
        X_src_val_std=s_va,
        X_src_train_cdf=c_tr,
        X_src_val_cdf=c_va,
        M_src_train=src["M_all"][src["tr_m"]],
        M_src_val=src["M_all"][src["va_m"]],
        P_avail_src_train=src["P_all"][src["tr_m"]],
        P_avail_src_val=src["P_all"][src["va_m"]],
        y_src_train=src["Y_all"][src["tr_m"]],
        y_src_val=src["Y_all"][src["va_m"]],
        X_tgt_test_std=s_tgt_te if allow_test else None,
        X_tgt_test_cdf=c_tgt_te if allow_test else None,
        M_tgt_test=tgt["M_all"][tgt["te_m"]] if allow_test else None,
        P_avail_tgt_test=tgt["P_all"][tgt["te_m"]] if allow_test else None,
        y_tgt_test=tgt["Y_all"][tgt["te_m"]] if allow_test else None,
        tgt_cluster_idx=tgt["pat_clusters"] if allow_test else None,
        tgt_hosp_cluster_idx=tgt["hosp_clusters"] if allow_test else None,
        tgt_subgroups=tgt["subgroups"] if allow_test else None,
        metadata=meta,
    )


def get_lactate_recency_test_masks(task_name: str) -> dict[str, np.ndarray]:
    """Return strictly anonymous boolean masks over test windows indicating prior lactate recency (<= 6h)."""
    key = task_name.lower().strip()
    cohort_key = "mimic" if key == "mimic_cvicu" else "eicu"
    folder = NPJ_V2_DIR / cohort_key
    windows = pd.read_parquet(folder / "windows.parquet", columns=["patient_id", "partition", "window", "window_start_h"]).reset_index(drop=True)
    events = pd.read_parquet(folder / "events.parquet", columns=["patient_id", "window", "key", "rel_h"])
    events = events[events["key"] == "lactate"].copy()
    events["patient_id"] = events["patient_id"].astype(str)
    windows["patient_id"] = windows["patient_id"].astype(str)

    pids = pd.Index(windows["patient_id"].drop_duplicates())
    periods = ["pre_op", "w0_6", "w6_24", "w24_72"]
    win_names = ["w0_6", "w6_24", "w24_72"]
    win_starts = {"w0_6": 0.0, "w6_24": 6.0, "w24_72": 24.0}
    grp = events.groupby(["patient_id", "window"], observed=True)["rel_h"].max().reset_index()

    last_h = np.full((len(pids), 4), np.nan, dtype=np.float32)
    last_h[
        pids.get_indexer(grp["patient_id"]),
        grp["window"].map({w: i for i, w in enumerate(periods)}).to_numpy(int),
    ] = grp["rel_h"].to_numpy(np.float32)

    te_m = (windows["partition"] == "test").to_numpy()
    te_w = windows.loc[te_m].reset_index(drop=True)
    row_p = pids.get_indexer(te_w["patient_id"])
    row_s = te_w["window"].map({w: i for i, w in enumerate(win_names)}).to_numpy(int)

    is_recent = np.zeros(len(te_w), dtype=bool)
    for stg in range(3):
        ri = np.flatnonzero(row_s == stg)
        lh = np.nanmax(last_h[row_p[ri], :stg + 1], axis=1)
        age = win_starts[win_names[stg]] - lh
        is_recent[ri] = np.isfinite(age) & (age >= -1e-4) & (age <= 6.0)

    return {
        "Prior_Lactate_Recent": is_recent,
        "Prior_Lactate_Missing_or_Stale": ~is_recent,
    }
