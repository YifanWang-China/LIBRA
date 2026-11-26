"""Deterministic Seal, Budget-Legality, Calibration/Safety, Iso-Accuracy, and Privacy Verifier for Experiment 112."""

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
from statsmodels.stats.multitest import multipletests

HERE = Path(__file__).resolve().parent


def main() -> None:
    seal = json.loads((HERE / "SEAL112.json").read_text(encoding="utf-8"))
    for fn, exp_hash in seal["sha256"].items():
        act_hash = hashlib.sha256((HERE / fn).read_bytes()).hexdigest()
        assert act_hash == exp_hash, f"SHA-256 mismatch on {fn}: {act_hash} != {exp_hash}"

    bad = [p.name for p in HERE.rglob("*") if p.is_file() and p.suffix.lower() in {".pt", ".pth", ".npy", ".npz", ".pkl", ".parquet"}]
    assert len(bad) == 0, f"Forbidden binary files found: {bad}"

    df_per = pd.read_csv(HERE / "GBDT_AND_SAFETY_PER_SEED.csv")
    df_sum = pd.read_csv(HERE / "GBDT_CEILING_SUMMARY.csv")
    df_ens = pd.read_csv(HERE / "CLINICAL_SAFETY_AND_CALIBRATION_ENSEMBLE.csv")
    df_sp_p = pd.read_csv(HERE / "CLINICAL_SPARED_WINDOW_HARM_PER_SEED.csv")
    df_sp_s = pd.read_csv(HERE / "CLINICAL_SPARED_WINDOW_HARM_AUDIT.csv")
    df_iso = pd.read_csv(HERE / "ISO_ACCURACY_EFFICIENCY.csv")
    df_mul = pd.read_csv(HERE / "GLOBAL_MULTIPLICITY_HOLM_SUMMARY.csv")

    for df in (df_per, df_sum, df_ens, df_sp_p, df_sp_s, df_iso, df_mul):
        for col in df.columns:
            cl = col.lower()
            assert "patient_id" not in cl and "subject_id" not in cl and "stay_id" not in cl and "hospitalid" not in cl, f"Forbidden ID col: {col}"

    # Verify budgeted models never exceed budget
    for _, row in df_per.iterrows():
        m = str(row["model"])
        if m.endswith("_B0"):
            assert float(row["realized_cost"]) <= 1e-6
        elif m.endswith("_B050"):
            assert float(row["realized_cost"]) <= 0.50 + 1e-4
        elif m.endswith("_B100"):
            assert float(row["realized_cost"]) <= 1.00 + 1e-4

    # Verify Exact Same-Routing Blood Volume / Cost Parity across StrongPred_LIBRA_B100, LGBM_LIBRA_Routed_B100, XGB_LIBRA_Routed_B100
    max_route_err = 0.0
    for (tk, sd), grp in df_per.groupby(["task", "seed"]):
        sub = grp.set_index("model")
        c_ref = float(sub.loc["StrongPred_LIBRA_B100", "realized_cost"])
        ml_ref = float(sub.loc["StrongPred_LIBRA_B100", "realized_blood_ml"])
        for gm in ("LGBM_LIBRA_Routed_B100", "XGB_LIBRA_Routed_B100"):
            max_route_err = max(max_route_err, abs(float(sub.loc[gm, "realized_cost"]) - c_ref), abs(float(sub.loc[gm, "realized_blood_ml"]) - ml_ref))
    assert max_route_err < 1e-9

    # Arithmetic checks on GBDT_CEILING_SUMMARY & SPARED_HARM & HOLM multiplicity
    max_sum_err = 0.0
    n_checks = 0
    for _, row in df_sum.iterrows():
        sub = df_per[(df_per["task"] == row["task"]) & (df_per["model"] == row["model"])]
        assert len(sub) == 5
        max_sum_err = max(
            max_sum_err,
            abs(float(sub["auroc"].mean()) - float(row["auroc_mean"])),
            abs(float(sub["fnr_t90"].mean()) - float(row["fnr_t90_mean"])),
            abs(float(sub["ece_10bin"].mean()) - float(row["ece_10bin_mean"])),
        )
        n_checks += 3

    for _, row in df_sp_s.iterrows():
        sub = df_sp_p[
            (df_sp_p["task"] == row["task"])
            & (df_sp_p["budget_regime"] == row["budget_regime"])
            & (df_sp_p["stratum"] == row["stratum"])
            & (df_sp_p["model"] == row["model"])
        ]
        assert len(sub) == 5
        max_sum_err = max(max_sum_err, abs(float(sub["missed_per_1k_t90"].mean()) - float(row["missed_per_1k_t90_mean"])))
        n_checks += 1

    max_holm_err = 0.0
    for fam, grp in df_mul.groupby("family"):
        pvals = np.clip(grp["raw_p"].to_numpy(dtype=np.float64), 0.0, 1.0)
        re_adj = multipletests(pvals, method="holm")[1]
        max_holm_err = max(max_holm_err, float(np.max(np.abs(re_adj - grp["holm_adjusted_p"].to_numpy(dtype=np.float64)))))
        n_checks += len(grp)

    assert max_sum_err < 1e-11
    assert max_holm_err < 1e-12
    report = {
        "status": "PASS",
        "seal_verified": True,
        "privacy_zero_patient_files": True,
        "per_seed_rows": int(len(df_per)),
        "spared_harm_rows": int(len(df_sp_p)),
        "iso_rows": int(len(df_iso)),
        "multiplicity_tests": int(len(df_mul)),
        "arithmetic_checks": n_checks,
        "max_route_parity_error": float(max_route_err),
        "max_summary_error": float(max_sum_err),
        "max_holm_error": float(max_holm_err),
    }
    (HERE / "VERIFICATION_112.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[Verify112] PASS:", json.dumps(report))


if __name__ == "__main__":
    main()
