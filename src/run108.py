"""Experiment 108 Runner: Controlled Causal MNAR Intervention Benchmark (Worlds A & B)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy import stats
import torch

from mnar_sim108 import (
    _fit_predictor_core,
    evaluate_causal_mnar_worlds,
    fit_baselines_108,
    fit_libra_policy_108,
    make_physionet_semisynth_mnar,
    make_synthetic_mnar_ehr,
)

HERE = Path(__file__).resolve().parent
RUNTIME_108 = Path(str(Path(os.environ.get("LIBRA_OUTPUT_DIR", "outputs")) / "108_libra_mnar_causal_intervention"))

ALPHAS = (0.0, 1.0, 2.0, 3.0)
SYNTH_SEEDS = (0, 1, 2, 3, 4)
PHYSIO_BLIND_SEEDS = (5, 6, 7, 8, 9)
METHODS = ("FixedMLP", "SEFA", "DIME", "GDFS", "AACO_kNN", "LIBRA_NoDeconfound", "LIBRA_Deconfounded")


def write_seal108() -> dict[str, str]:
    files = ("mnar_sim108.py", "run108.py", "verify108.py")
    hashes = {fn: hashlib.sha256((HERE / fn).read_bytes()).hexdigest() for fn in files}
    seal_path = HERE / "SEAL108.json"
    if not seal_path.exists():
        seal_path.write_text(
            json.dumps(
                {
                    "experiment": "108_libra_mnar_causal_intervention",
                    "alphas": list(ALPHAS),
                    "synth_seeds": list(SYNTH_SEEDS),
                    "physio_blind_seeds": list(PHYSIO_BLIND_SEEDS),
                    "methods": list(METHODS),
                    "sha256": hashes,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return hashes


def _run_unit(tag: str, bm, seed_offset: int, device: torch.device) -> list[dict]:
    RUNTIME_108.mkdir(parents=True, exist_ok=True)
    cache_path = RUNTIME_108 / f"{tag}.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    t0 = time.time()
    m_seed = seed_offset + 131 * bm.seed
    clean_ref = _fit_predictor_core(
        bm.X_clean_train_std.to(device), bm.X_clean_train_cdf.to(device), bm.M_clean_train.to(device), bm.y_train.to(device),
        bm.X_clean_val_std.to(device), bm.X_clean_val_cdf.to(device), bm.M_clean_val.to(device), bm.y_val.to(device),
        bm, seed=m_seed + 999, device=device,
    )
    obs_pred = _fit_predictor_core(
        bm.X_train_std.to(device), bm.X_train_cdf.to(device), bm.M_train_obs.to(device), bm.y_train.to(device),
        bm.X_val_std.to(device), bm.X_val_cdf.to(device), bm.M_val_obs.to(device), bm.y_val.to(device),
        bm, seed=m_seed, device=device,
    )
    models = fit_baselines_108(bm, seed=m_seed, device=device)
    models["LIBRA_NoDeconfound"] = fit_libra_policy_108(obs_pred, bm, seed=m_seed, device=device, deconfound=False)
    models["LIBRA_Deconfounded"] = fit_libra_policy_108(obs_pred, bm, seed=m_seed, device=device, deconfound=True)

    rows = []
    for m in METHODS:
        met = evaluate_causal_mnar_worlds(m, models, clean_ref, bm, device)
        rows.append({
            "benchmark": bm.name,
            "alpha": float(bm.alpha),
            "seed": int(bm.seed),
            "method": m,
            **met,
        })

    cache_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    r_nd = next(r for r in rows if r["method"] == "LIBRA_NoDeconfound")
    r_dc = next(r for r in rows if r["method"] == "LIBRA_Deconfounded")
    print(
        f"  [{tag:28s}] WorldB do_k_final: Deconf={r_dc['worldB_do_clean_auroc_k_final']:.4f} "
        f"(SpurAll={r_dc['worldB_do_clean_spur_rate_all_pct']:4.1f}%) vs NoDeconf={r_nd['worldB_do_clean_auroc_k_final']:.4f} "
        f"(SpurAll={r_nd['worldB_do_clean_spur_rate_all_pct']:4.1f}%) | "
        f"WorldB Q50: {r_dc['worldB_do_clean_q50_auroc']:.4f} vs {r_nd['worldB_do_clean_q50_auroc']:.4f} [{time.time()-t0:.1f}s]",
        flush=True,
    )
    del clean_ref, obs_pred, models
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return rows


def export_summaries(synth_rows: list[dict], phys_rows: list[dict]) -> None:
    df_sy = pd.DataFrame(synth_rows)
    df_sy.to_csv(HERE / "SYNTH_MNAR_PER_SEED.csv", index=False)

    sy_cols = [
        "worldA_obs_auroc_k_final", "worldA_obs_q50_auroc",
        "worldB_do_clean_auroc_k1", "worldB_do_clean_auroc_k_final",
        "worldB_do_clean_q50_auroc", "worldB_do_clean_q50_auprc",
        "worldB_do_clean_diag_rate_k1_pct", "worldB_do_clean_diag_rate_all_pct",
        "worldB_do_clean_spur_rate_all_pct", "worldB_do_clean_q50_spur_rate_pct",
    ]
    sy_sum_rows = []
    for alpha in ALPHAS:
        dc_sub = df_sy[(np.isclose(df_sy["alpha"], alpha)) & (df_sy["method"] == "LIBRA_Deconfounded")].sort_values("seed")
        for m in METHODS:
            sub = df_sy[(np.isclose(df_sy["alpha"], alpha)) & (df_sy["method"] == m)].sort_values("seed")
            entry = {"alpha": float(alpha), "method": m}
            for c in sy_cols:
                entry[f"{c}_mean"] = float(sub[c].mean())
                entry[f"{c}_sd"] = float(sub[c].std(ddof=1))
            if m != "LIBRA_Deconfounded":
                diff_k2 = dc_sub["worldB_do_clean_auroc_k_final"].to_numpy() - sub["worldB_do_clean_auroc_k_final"].to_numpy()
                diff_q50 = dc_sub["worldB_do_clean_q50_auroc"].to_numpy() - sub["worldB_do_clean_q50_auroc"].to_numpy()
                entry["deconf_gain_k_final_p"] = float(stats.ttest_rel(dc_sub["worldB_do_clean_auroc_k_final"], sub["worldB_do_clean_auroc_k_final"]).pvalue) if np.std(diff_k2, ddof=1) > 1e-12 else np.nan
                entry["deconf_gain_q50_p"] = float(stats.ttest_rel(dc_sub["worldB_do_clean_q50_auroc"], sub["worldB_do_clean_q50_auroc"]).pvalue) if np.std(diff_q50, ddof=1) > 1e-12 else np.nan
            else:
                entry["deconf_gain_k_final_p"] = np.nan
                entry["deconf_gain_q50_p"] = np.nan
            sy_sum_rows.append(entry)
    pd.DataFrame(sy_sum_rows).to_csv(HERE / "SYNTH_MNAR_SUMMARY.csv", index=False)

    df_ph = pd.DataFrame(phys_rows)
    df_ph.to_csv(HERE / "PHYSIONET_SEMISYNTH_PER_SEED.csv", index=False)
    ph_cols = [
        "worldA_obs_seq_auc", "worldA_obs_q50_auroc",
        "worldB_do_clean_seq_auc", "worldB_do_clean_auroc_early5",
        "worldB_do_clean_q50_auroc", "worldB_do_clean_q50_auprc",
        "worldB_do_clean_spur_rate_k1_pct", "worldB_do_clean_spur_rate_early5_pct",
        "worldB_do_clean_spur_rate_all_pct", "worldB_do_clean_q50_spur_rate_pct",
    ]
    ph_sum_rows = []
    dc_p = df_ph[df_ph["method"] == "LIBRA_Deconfounded"].sort_values("seed")
    for m in METHODS:
        sub = df_ph[df_ph["method"] == m].sort_values("seed")
        entry = {"method": m}
        for c in ph_cols:
            entry[f"{c}_mean"] = float(sub[c].mean())
            entry[f"{c}_sd"] = float(sub[c].std(ddof=1))
        if m != "LIBRA_Deconfounded":
            diff_seq = dc_p["worldB_do_clean_seq_auc"].to_numpy() - sub["worldB_do_clean_seq_auc"].to_numpy()
            diff_q = dc_p["worldB_do_clean_q50_auroc"].to_numpy() - sub["worldB_do_clean_q50_auroc"].to_numpy()
            entry["deconf_gain_seq_p"] = float(stats.ttest_rel(dc_p["worldB_do_clean_seq_auc"], sub["worldB_do_clean_seq_auc"]).pvalue) if np.std(diff_seq, ddof=1) > 1e-12 else np.nan
            entry["deconf_gain_q50_p"] = float(stats.ttest_rel(dc_p["worldB_do_clean_q50_auroc"], sub["worldB_do_clean_q50_auroc"]).pvalue) if np.std(diff_q, ddof=1) > 1e-12 else np.nan
        else:
            entry["deconf_gain_seq_p"] = np.nan
            entry["deconf_gain_q50_p"] = np.nan
        ph_sum_rows.append(entry)
    pd.DataFrame(ph_sum_rows).to_csv(HERE / "PHYSIONET_SEMISYNTH_SUMMARY.csv", index=False)


def _job_wrapper(job: tuple[str, str, float, int]) -> list[dict]:
    kind, tag, alpha, seed = job
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if kind == "synth":
        bm = make_synthetic_mnar_ehr(alpha=alpha, seed=seed, allow_test=True)
        return _run_unit(tag, bm, seed_offset=108000 + int(round(alpha * 100)), device=device)
    bm = make_physionet_semisynth_mnar(seed=seed, allow_test=True)
    return _run_unit(tag, bm, seed_offset=208000, device=device)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    write_seal108()
    t0 = time.time()
    synth_jobs = [("synth", f"synth_a{alpha:.1f}_s{seed}", alpha, seed) for alpha in ALPHAS for seed in SYNTH_SEEDS]
    phys_jobs = [("physio", f"physio_mnar_s{seed}", 3.47, seed) for seed in PHYSIO_BLIND_SEEDS]
    all_jobs = synth_jobs + phys_jobs
    print(f"[Run108] Launching {len(synth_jobs)} Synth MNAR + {len(phys_jobs)} PhysioNet MNAR units with workers={args.workers}...", flush=True)

    synth_rows: list[dict] = []
    phys_rows: list[dict] = []
    if args.workers <= 1:
        for job in all_jobs:
            res = _job_wrapper(job)
            (synth_rows if job[0] == "synth" else phys_rows).extend(res)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            fmap = {pool.submit(_job_wrapper, job): job for job in all_jobs}
            for fut in as_completed(fmap):
                job = fmap[fut]
                res = fut.result()
                (synth_rows if job[0] == "synth" else phys_rows).extend(res)

    synth_rows.sort(key=lambda r: (r["alpha"], r["seed"], METHODS.index(r["method"])))
    phys_rows.sort(key=lambda r: (r["seed"], METHODS.index(r["method"])))
    export_summaries(synth_rows, phys_rows)
    print(f"\n[Run108] Complete in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
