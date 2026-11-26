"""Deterministic Arithmetic, Trapezoid-AUC, Quota-Legality, and Code-Seal Verifier for Exp 105."""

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

HERE = Path(__file__).resolve().parent


def main() -> None:
    seal = json.loads((HERE / "SEAL105.json").read_text(encoding="utf-8"))
    for fn, exp_hash in seal["sha256"].items():
        act_hash = hashlib.sha256((HERE / fn).read_bytes()).hexdigest()
        assert act_hash == exp_hash, f"SHA-256 mismatch on {fn}"

    units = json.loads((HERE / "PER_SEED_RESULTS.json").read_text(encoding="utf-8"))
    assert len(units) == 35, f"Expected 35 blind-seed units (7 benchmarks x 5 seeds), got {len(units)}"
    assert sorted({u["seed"] for u in units}) == [5, 6, 7, 8, 9], "Seeds must be strictly blind seeds 5-9!"

    max_auc_err = 0.0
    max_sum_err = 0.0
    n_checks = 0

    for u in units:
        b = int(u["max_budget"])
        n_te = int(u["n_test"])
        for m, md in u["methods"].items():
            cv = np.asarray(md["seq_curve"], dtype=np.float64)
            assert len(cv) == b + 1
            trap = float(0.5 * np.sum(cv[:-1] + cv[1:]) / b)
            max_auc_err = max(max_auc_err, abs(trap - float(md["seq_auc"])))
            n_checks += 1

            for q_frac, q_key in ((0.25, "q25"), (0.50, "q50"), (0.75, "q75")):
                cnt = int(md["shared_quota"]["quotas"][q_key]["allocated_count"])
                assert 0 <= cnt <= int(round(q_frac * n_te)), f"Illegal quota count {cnt} on {u['dataset']}"
                n_checks += 1

    df_seq = pd.read_csv(HERE / "SEQUENTIAL_SUMMARY.csv")
    df_sq = pd.read_csv(HERE / "SHARED_QUOTA_SUMMARY.csv")

    for _, row in df_seq.iterrows():
        sub = [u["methods"][row["method"]]["seq_auc"] for u in units if u["dataset"] == row["dataset"]]
        assert len(sub) == 5
        max_sum_err = max(max_sum_err, abs(float(np.mean(sub)) - float(row["seq_auc_mean"])))
        n_checks += 1

    for _, row in df_sq.iterrows():
        sub = [u["methods"][row["method"]]["shared_quota"]["quotas"]["q50"]["metric"] for u in units if u["dataset"] == row["dataset"]]
        max_sum_err = max(max_sum_err, abs(float(np.mean(sub)) - float(row["q50_mean"])))
        n_checks += 1

    assert max_auc_err < 1e-11, f"Trapezoid AUC error {max_auc_err}"
    assert max_sum_err < 1e-11, f"Summary error {max_sum_err}"

    report = {
        "status": "PASS",
        "seal_verified": True,
        "blind_seeds": [5, 6, 7, 8, 9],
        "num_units": len(units),
        "total_checks": n_checks,
        "max_trapezoid_auc_error": float(max_auc_err),
        "max_summary_error": float(max_sum_err),
    }
    (HERE / "VERIFICATION_105.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[Verify105] PASS:", json.dumps(report))


if __name__ == "__main__":
    main()
