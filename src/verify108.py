"""Deterministic Arithmetic & Seal Verifier for Experiment 108 (Controlled Causal MNAR Intervention)."""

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
    seal = json.loads((HERE / "SEAL108.json").read_text(encoding="utf-8"))
    for fn, exp_hash in seal["sha256"].items():
        act_hash = hashlib.sha256((HERE / fn).read_bytes()).hexdigest()
        assert act_hash == exp_hash, f"SHA-256 mismatch on {fn}: {act_hash} != {exp_hash}"

    bad = [p.name for p in HERE.rglob("*") if p.is_file() and p.suffix.lower() in {".pt", ".pth", ".npy", ".npz", ".pkl", ".parquet"}]
    assert len(bad) == 0, f"Forbidden binary files found: {bad}"

    df_sy_p = pd.read_csv(HERE / "SYNTH_MNAR_PER_SEED.csv")
    df_sy_s = pd.read_csv(HERE / "SYNTH_MNAR_SUMMARY.csv")
    df_ph_p = pd.read_csv(HERE / "PHYSIONET_SEMISYNTH_PER_SEED.csv")
    df_ph_s = pd.read_csv(HERE / "PHYSIONET_SEMISYNTH_SUMMARY.csv")

    max_err = 0.0
    n_checks = 0
    for _, row in df_sy_s.iterrows():
        sub = df_sy_p[(np.isclose(df_sy_p["alpha"], row["alpha"])) & (df_sy_p["method"] == row["method"])]
        assert len(sub) == 5, f"Expected 5 seeds for synth alpha={row['alpha']} {row['method']}"
        for col in ("worldA_obs_auroc_k_final", "worldB_do_clean_auroc_k_final", "worldB_do_clean_q50_auroc", "worldB_do_clean_diag_rate_all_pct", "worldB_do_clean_spur_rate_all_pct"):
            max_err = max(max_err, abs(float(sub[col].mean()) - float(row[f"{col}_mean"])))
            n_checks += 1

    for _, row in df_ph_s.iterrows():
        sub = df_ph_p[df_ph_p["method"] == row["method"]]
        assert len(sub) == 5, f"Expected 5 blind seeds for physionet semi-synth {row['method']}"
        for col in ("worldB_do_clean_seq_auc", "worldB_do_clean_q50_auroc", "worldB_do_clean_spur_rate_all_pct", "worldB_do_clean_spur_rate_early5_pct"):
            max_err = max(max_err, abs(float(sub[col].mean()) - float(row[f"{col}_mean"])))
            n_checks += 1

    assert max_err < 1e-11, f"Summary arithmetic mismatch {max_err}"
    report = {
        "status": "PASS",
        "seal_verified": True,
        "synth_rows": int(len(df_sy_p)),
        "physionet_rows": int(len(df_ph_p)),
        "arithmetic_checks": n_checks,
        "max_summary_error": float(max_err),
    }
    (HERE / "VERIFICATION_108.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[Verify108] PASS:", json.dumps(report))


if __name__ == "__main__":
    main()
