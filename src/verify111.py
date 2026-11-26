"""Deterministic Arithmetic, Seal, Parity, and Holm-Bonferroni Verifier for Experiment 111."""

from __future__ import annotations

import os
import sys
from pathlib import Path
_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import auc as sk_auc
from statsmodels.stats.multitest import multipletests

HERE = Path(__file__).resolve().parent


def main() -> None:
    seal = json.loads((HERE / "SEAL111.json").read_text(encoding="utf-8"))
    for fn, exp_hash in seal["sha256"].items():
        act_hash = hashlib.sha256((HERE / fn).read_bytes()).hexdigest()
        assert act_hash == exp_hash, f"SHA-256 mismatch on {fn}: {act_hash} != {exp_hash}"

    bad = [p.name for p in HERE.rglob("*") if p.is_file() and p.suffix.lower() in {".pt", ".pth", ".npy", ".npz", ".pkl", ".parquet"}]
    assert len(bad) == 0, f"Forbidden binary files found: {bad}"

    units = json.loads((HERE / "PER_SEED_RESULTS_111.json").read_text(encoding="utf-8"))
    assert len(units) == 35, f"Expected 35 blind units, got {len(units)}"
    assert all(int(u["seed"]) in {10, 11, 12, 13, 14} for u in units)

    max_auc_err = 0.0
    max_fixed_parity_err = 0.0
    n_checks = 0
    for u in units:
        max_fixed_parity_err = max(max_fixed_parity_err, float(u["fixed_mlp_parity_err"]))
        assert u["fixed_mlp_parity_err"] < 1e-6, f"FixedMLP parity failed on {u['dataset']} s={u['seed']}"
        b = int(u["max_budget"])
        for _mname, mres in u["methods"].items():
            curve = np.asarray(mres["seq_curve"], dtype=np.float64)
            assert len(curve) == b + 1
            re_auc = float(sk_auc(np.arange(b + 1), curve) / b)
            max_auc_err = max(max_auc_err, abs(re_auc - float(mres["seq_auc"])))
            n_checks += 1

    df_seq = pd.read_csv(HERE / "SEQUENTIAL_SUMMARY_111.csv")
    df_sq = pd.read_csv(HERE / "SHARED_QUOTA_SUMMARY_111.csv")
    df_glob = pd.read_csv(HERE / "GLOBAL_MACRO_SUMMARY_111.csv")

    max_sum_err = 0.0
    for _, row in df_seq.iterrows():
        sub = [u["methods"][row["method"]]["seq_auc"] for u in units if u["dataset"] == row["dataset"]]
        max_sum_err = max(max_sum_err, abs(float(np.mean(sub)) - float(row["seq_auc_mean"])))
        n_checks += 1
    for _, row in df_sq.iterrows():
        sub = [u["methods"][row["method"]]["shared_quota"]["quotas"]["q50"]["metric"] for u in units if u["dataset"] == row["dataset"]]
        max_sum_err = max(max_sum_err, abs(float(np.mean(sub)) - float(row["q50_mean"])))
        n_checks += 1
    for _, row in df_glob.iterrows():
        sub_a = [u["methods"][row["method"]]["seq_auc"] for u in units]
        sub_q = [u["methods"][row["method"]]["shared_quota"]["quotas"]["q50"]["metric"] for u in units]
        max_sum_err = max(max_sum_err, abs(float(np.mean(sub_a)) - float(row["macro_seq_auc"])))
        max_sum_err = max(max_sum_err, abs(float(np.mean(sub_q)) - float(row["macro_q50"])))
        n_checks += 2

    # Verify Holm-Bonferroni calculation identically
    mask = (df_glob["method"] != "LIBRA_v11").to_numpy()
    re_holm_seq = multipletests(df_glob.loc[mask, "paired_t_p_seq"].to_numpy(dtype=np.float64), method="holm")[1]
    re_holm_q50 = multipletests(df_glob.loc[mask, "paired_t_p_q50"].to_numpy(dtype=np.float64), method="holm")[1]
    max_holm_err = float(
        max(
            np.max(np.abs(re_holm_seq - df_glob.loc[mask, "holm_t_p_seq"].to_numpy(dtype=np.float64))),
            np.max(np.abs(re_holm_q50 - df_glob.loc[mask, "holm_t_p_q50"].to_numpy(dtype=np.float64))),
        )
    )

    assert max_auc_err < 1e-12
    assert max_sum_err < 1e-11
    assert max_holm_err < 1e-12
    report = {
        "status": "PASS",
        "seal_verified": True,
        "privacy_zero_patient_files": True,
        "use_double_q": seal["use_double_q_locked"],
        "num_units": len(units),
        "total_checks": n_checks,
        "max_trapezoid_auc_error": float(max_auc_err),
        "max_fixed_mlp_parity_error": float(max_fixed_parity_err),
        "max_summary_error": float(max_sum_err),
        "max_holm_error": float(max_holm_err),
    }
    (HERE / "VERIFICATION_111.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[Verify111] PASS:", json.dumps(report))


if __name__ == "__main__":
    main()
