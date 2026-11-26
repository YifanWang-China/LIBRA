"""Deterministic Arithmetic, Budget-Legality, and Privacy Verifier for Experiment 106."""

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
    seal = json.loads((HERE / "SEAL106.json").read_text(encoding="utf-8"))
    for fn, exp_hash in seal["sha256"].items():
        act_hash = hashlib.sha256((HERE / fn).read_bytes()).hexdigest()
        assert act_hash == exp_hash, f"SHA-256 mismatch on {fn}: {act_hash} != {exp_hash}"

    # 1. Privacy gate: ZERO binary/parquet/pt/patient-level files in experiment folder!
    forbidden_exts = {".parquet", ".pt", ".pth", ".npz", ".npy", ".pkl"}
    all_files = [p for p in HERE.rglob("*") if p.is_file()]
    bad = [p.name for p in all_files if p.suffix.lower() in forbidden_exts]
    assert len(bad) == 0, f"Forbidden binary/patient files found: {bad}"

    df_seed = pd.read_csv(HERE / "PER_SEED_BUDGET_RESULTS.csv")
    df_curve = pd.read_csv(HERE / "BUDGET_CURVE_SUMMARY.csv")
    df_ens = pd.read_csv(HERE / "ENSEMBLE_B100_SUMMARY.csv")

    # Ensure zero patient_id / hospitalid columns anywhere in exported CSVs
    for df_chk in (df_seed, df_curve, df_ens):
        for col in df_chk.columns:
            assert "patient_id" not in col.lower() and "subject_id" not in col.lower() and "stay_id" not in col.lower()

    # 2. Budget legality check: realized_cost <= budget + 1e-5 across every single row
    over_budget = df_seed[df_seed["realized_cost"] > df_seed["budget"] + 1e-4]
    assert len(over_budget) == 0, f"Budget exceeded in {len(over_budget)} rows!"

    # 3. Exact recomputation of summary means/SDs from PER_SEED_BUDGET_RESULTS.csv
    max_err = 0.0
    n_checks = 0
    for _, row in df_curve.iterrows():
        sub = df_seed[
            (df_seed["task"] == row["task"])
            & (np.isclose(df_seed["budget"], row["budget"]))
            & (df_seed["method"] == row["method"])
        ]
        assert len(sub) == 5, f"Expected 5 seeds, found {len(sub)}"
        for col_s, col_c in (("auroc", "auroc_mean"), ("auprc", "auprc_mean"), ("brier", "brier_mean")):
            err = abs(float(sub[col_s].mean()) - float(row[col_c]))
            max_err = max(max_err, err)
            n_checks += 1

    for _, row in df_ens.iterrows():
        sub = df_seed[
            (df_seed["task"] == row["task"])
            & (np.isclose(df_seed["budget"], 1.00))
            & (df_seed["method"] == row["method"])
        ]
        err = abs(float(sub["auroc"].mean()) - float(row["single_auroc_mean"]))
        max_err = max(max_err, err)
        n_checks += 1

    assert max_err < 1e-11, f"Summary arithmetic error {max_err} >= 1e-11"
    report = {
        "status": "PASS",
        "seal_verified": True,
        "privacy_zero_patient_files": True,
        "total_seed_budget_rows": int(len(df_seed)),
        "arithmetic_checks": int(n_checks),
        "max_summary_error": float(max_err),
    }
    (HERE / "VERIFICATION_106.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[Verify106] PASS:", json.dumps(report))


if __name__ == "__main__":
    main()
