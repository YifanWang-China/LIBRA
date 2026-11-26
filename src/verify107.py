"""Deterministic Arithmetic, Seal, B=0.0 Parity, Budget-Legality, and Privacy Verifier for Experiment 107."""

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
    seal = json.loads((HERE / "SEAL107.json").read_text(encoding="utf-8"))
    for fn, exp_hash in seal["sha256"].items():
        act_hash = hashlib.sha256((HERE / fn).read_bytes()).hexdigest()
        assert act_hash == exp_hash, f"SHA-256 mismatch on {fn}: {act_hash} != {exp_hash}"

    forbidden_exts = {".parquet", ".pt", ".pth", ".npz", ".npy", ".pkl"}
    bad = [p.name for p in HERE.rglob("*") if p.is_file() and p.suffix.lower() in forbidden_exts]
    assert len(bad) == 0, f"Forbidden binary/patient files found: {bad}"

    df_ssp = pd.read_csv(HERE / "SAME_STRONG_PER_SEED.csv")
    df_sss = pd.read_csv(HERE / "SAME_STRONG_SUMMARY.csv")
    df_sse = pd.read_csv(HERE / "SAME_STRONG_ENSEMBLE_B100.csv")
    df_sf = pd.read_csv(HERE / "SAME_FIXED_SUMMARY.csv")
    df_zs = pd.read_csv(HERE / "ZERO_SHOT_TRANSFER_SUMMARY.csv")
    df_zse = pd.read_csv(HERE / "ZERO_SHOT_TRANSFER_ENSEMBLE.csv")
    df_cs = pd.read_csv(HERE / "COST_SENSITIVITY_SUMMARY.csv")
    df_rm = pd.read_csv(HERE / "ROUTING_MECHANISM.csv")

    for df in (df_ssp, df_sss, df_sse, df_sf, df_zs, df_zse, df_cs, df_rm):
        for col in df.columns:
            cl = col.lower()
            assert "patient_id" not in cl and "subject_id" not in cl and "stay_id" not in cl and "hospitalid" not in cl, f"Forbidden ID col: {col}"

    # Budget legality on per-seed rows
    over = df_ssp[df_ssp["realized_cost"] > df_ssp["budget"] + 1e-4]
    assert len(over) == 0, f"Budget exceeded in {len(over)} rows!"

    # Exact B = 0.0 parity across ALL 7 SameStrong policies (< 1e-12)
    max_b0_err = 0.0
    for (tk, sd), grp in df_ssp[np.isclose(df_ssp["budget"], 0.0)].groupby(["task", "seed"]):
        assert len(grp) == 7, f"Expected 7 methods at B=0 for {(tk, sd)}, found {len(grp)}"
        da = float(grp["auroc"].max() - grp["auroc"].min())
        dp = float(grp["auprc"].max() - grp["auprc"].min())
        max_b0_err = max(max_b0_err, da, dp, float(grp["b0_parity_err"].max()))
        assert da < 1e-12 and dp < 1e-12, f"SameStrong B=0.0 parity failed for {(tk, sd)}: da={da}, dp={dp}"

    # Exact B = 0.0 parity across ALL 5 SameFixed policies (< 1e-12)
    for tk, grp in df_sf[np.isclose(df_sf["budget"], 0.0)].groupby("task"):
        assert len(grp) == 5, f"Expected 5 SameFixed methods at B=0 for {tk}, found {len(grp)}"
        da = float(grp["auroc_mean"].max() - grp["auroc_mean"].min())
        dp = float(grp["auprc_mean"].max() - grp["auprc_mean"].min())
        max_b0_err = max(max_b0_err, da, dp)
        assert da < 1e-12 and dp < 1e-12, f"SameFixed B=0.0 parity failed for {tk}: da={da}, dp={dp}"

    # Summary arithmetic recomputation
    max_sum_err = 0.0
    n_checks = 0
    for _, row in df_sss.iterrows():
        sub = df_ssp[(df_ssp["task"] == row["task"]) & (np.isclose(df_ssp["budget"], row["budget"])) & (df_ssp["method"] == row["method"])]
        assert len(sub) == 5
        for cs, cm in (("auroc", "auroc_mean"), ("auprc", "auprc_mean"), ("pure_acq_gain_auroc", "pure_acq_gain_auroc_mean")):
            max_sum_err = max(max_sum_err, abs(float(sub[cs].mean()) - float(row[cm])))
            n_checks += 1

    assert max_sum_err < 1e-11, f"Summary arithmetic mismatch: {max_sum_err}"
    assert max_b0_err < 1e-12, f"B=0.0 parity mismatch: {max_b0_err}"

    report = {
        "status": "PASS",
        "seal_verified": True,
        "privacy_zero_patient_files": True,
        "same_strong_rows": int(len(df_ssp)),
        "arithmetic_checks": n_checks,
        "max_b0_parity_error": float(max_b0_err),
        "max_summary_error": float(max_sum_err),
    }
    (HERE / "VERIFICATION_107.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[Verify107] PASS:", json.dumps(report))


if __name__ == "__main__":
    main()
