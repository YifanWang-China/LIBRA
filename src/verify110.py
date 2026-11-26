"""Deterministic Seal, B=0 Parity, Budget-Legality, and Privacy Verifier for Experiment 110."""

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
    seal = json.loads((HERE / "SEAL110.json").read_text(encoding="utf-8"))
    for fn, exp_hash in seal["sha256"].items():
        act_hash = hashlib.sha256((HERE / fn).read_bytes()).hexdigest()
        assert act_hash == exp_hash, f"SHA-256 mismatch on {fn}: {act_hash} != {exp_hash}"

    bad = [p.name for p in HERE.rglob("*") if p.is_file() and p.suffix.lower() in {".pt", ".pth", ".npy", ".npz", ".pkl", ".parquet"}]
    assert len(bad) == 0, f"Forbidden binary files found: {bad}"

    df_ap = pd.read_csv(HERE / "PART_A_POLICY_FORENSICS_PER_SEED.csv")
    df_as = pd.read_csv(HERE / "PART_A_POLICY_FORENSICS_SUMMARY.csv")
    df_ae = pd.read_csv(HERE / "PART_A_POLICY_FORENSICS_ENSEMBLE.csv")
    df_bp = pd.read_csv(HERE / "PART_B_TRANSFER_PER_SEED.csv")
    df_bs = pd.read_csv(HERE / "PART_B_TRANSFER_POLICIES_SUMMARY.csv")
    df_bsa = pd.read_csv(HERE / "PART_B_TRANSFER_STD_ABLATION_PER_SEED.csv")
    df_bss = pd.read_csv(HERE / "PART_B_TRANSFER_STD_ABLATION_SUMMARY.csv")
    df_cp = pd.read_csv(HERE / "PART_C_MNAR_FORENSICS_PER_SEED.csv")
    df_cs = pd.read_csv(HERE / "PART_C_MNAR_FORENSICS_SUMMARY.csv")

    for df in (df_ap, df_as, df_ae, df_bp, df_bs, df_bsa, df_bss, df_cp, df_cs):
        for col in df.columns:
            cl = col.lower()
            assert "patient_id" not in cl and "subject_id" not in cl and "stay_id" not in cl and "hospitalid" not in cl, f"Forbidden ID col: {col}"

    # Budget legality
    for name, df in (("PartA", df_ap), ("PartB", df_bp), ("PartBStd", df_bsa)):
        over = df[df["realized_cost"] > df["budget"] + 1e-4]
        assert len(over) == 0, f"{name} exceeded budget in {len(over)} rows!"

    # B=0 exact single-predictor parity across all 4 policies
    max_b0_err = 0.0
    for (tk, sd), grp in df_ap[np.isclose(df_ap["budget"], 0.0)].groupby(["task", "seed"]):
        assert len(grp) == 4
        da = float(grp["auroc"].max() - grp["auroc"].min())
        dp = float(grp["auprc"].max() - grp["auprc"].min())
        max_b0_err = max(max_b0_err, da, dp, float(grp["b0_parity_err"].max()))
        assert da < 1e-12 and dp < 1e-12, f"PartA B=0 parity failed {(tk, sd)}: {da}, {dp}"

    for (dr, sd), grp in df_bp[np.isclose(df_bp["budget"], 0.0)].groupby(["direction", "seed"]):
        assert len(grp) == 4
        da = float(grp["auroc"].max() - grp["auroc"].min())
        dp = float(grp["auprc"].max() - grp["auprc"].min())
        max_b0_err = max(max_b0_err, da, dp)
        assert da < 1e-12 and dp < 1e-12, f"PartB B=0 parity failed {(dr, sd)}: {da}, {dp}"

    for (bm, al, sd), grp in df_cp.groupby(["benchmark", "alpha", "seed"]):
        assert len(grp) == 4
        da = float(grp["worldA_obs_auroc_k0"].max() - grp["worldA_obs_auroc_k0"].min())
        db = float(grp["worldB_do_own_auroc_k0"].max() - grp["worldB_do_own_auroc_k0"].min())
        max_b0_err = max(max_b0_err, da, db)
        assert da < 1e-12 and db < 1e-12, f"PartC k=0 parity failed {(bm, al, sd)}: {da}, {db}"

    # Arithmetic checks across Part A, Part B, Part C summaries
    max_sum_err = 0.0
    n_checks = 0
    for _, row in df_as.iterrows():
        sub = df_ap[(df_ap["task"] == row["task"]) & (np.isclose(df_ap["budget"], row["budget"])) & (df_ap["method"] == row["method"])]
        assert len(sub) == 5
        max_sum_err = max(max_sum_err, abs(float(sub["auroc"].mean()) - float(row["auroc_mean"])), abs(float(sub["auprc"].mean()) - float(row["auprc_mean"])))
        n_checks += 2

    for _, row in df_bs.iterrows():
        sub = df_bp[(df_bp["direction"] == row["direction"]) & (np.isclose(df_bp["budget"], row["budget"])) & (df_bp["method"] == row["method"])]
        assert len(sub) == 5
        max_sum_err = max(max_sum_err, abs(float(sub["auroc"].mean()) - float(row["auroc_mean"])), abs(float(sub["auprc"].mean()) - float(row["auprc_mean"])))
        n_checks += 2

    for _, row in df_bss.iterrows():
        un = df_bsa[(df_bsa["direction"] == row["direction"]) & (df_bsa["method"] == row["method"]) & (df_bsa["std_regime"] == "UnlabeledTargetStd")]
        no = df_bsa[(df_bsa["direction"] == row["direction"]) & (df_bsa["method"] == row["method"]) & (df_bsa["std_regime"] == "NoTargetStd")]
        assert len(un) == 5 and len(no) == 5
        max_sum_err = max(max_sum_err, abs(float(un["auroc"].mean() - no["auroc"].mean()) - float(row["delta_auroc_unlab_minus_raw"])))
        n_checks += 1

    for _, row in df_cs.iterrows():
        sub = df_cp[(df_cp["benchmark"] == row["benchmark"]) & (np.isclose(df_cp["alpha"], row["alpha"])) & (df_cp["method"] == row["method"])]
        assert len(sub) == 5
        max_sum_err = max(max_sum_err, abs(float(sub["worldB_do_clean_auroc_k_final"].mean()) - float(row["worldB_do_k_final_mean"])))
        n_checks += 1

    assert max_sum_err < 1e-11, f"Summary mismatch: {max_sum_err}"
    report = {
        "status": "PASS",
        "seal_verified": True,
        "privacy_zero_patient_files": True,
        "part_a_rows": int(len(df_ap)),
        "part_b_rows": int(len(df_bp)),
        "part_c_rows": int(len(df_cp)),
        "arithmetic_checks": n_checks,
        "max_b0_parity_error": float(max_b0_err),
        "max_summary_error": float(max_sum_err),
    }
    (HERE / "VERIFICATION_110.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[Verify110] PASS:", json.dumps(report))


if __name__ == "__main__":
    main()
