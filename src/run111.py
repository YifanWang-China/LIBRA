"""Experiment 111 Runner: Completely Untouched Confirmatory Blind Seeds (10-14) Replication.

Strict Confirmatory Protocol (Locked Pre-Registered Configuration from Exp 109):
  - Zero hyperparameter search or checkpoint reuse from seeds 0-9:
    ALL 8 methods (`FixedMLP`, `EDDI_CMI`, `GDFS`, `DIME`, `AACO_kNN`, `SEFA`,
    `LIBRA_v11_SamePred`, `LIBRA_v11`) are freshly fitted & evaluated on blind
    split seeds `BLIND_SEEDS = (10, 11, 12, 13, 14)` across all 7 public benchmarks
    (35 untouched confirmatory units) with locked `USE_DOUBLE_Q = True`.
  - Enforces exact `seq_step0` & `shared_quota.base` parity (`< 1e-6`) across
    `FixedMLP`, `AACO_kNN`, and `LIBRA_v11_SamePred`.
  - Exports `PER_SEED_RESULTS_111.json`, `SEQUENTIAL_SUMMARY_111.csv`,
    `SHARED_QUOTA_SUMMARY_111.csv`, `GLOBAL_MACRO_SUMMARY_111.csv` (with raw &
    Holm-Bonferroni adjusted paired p-values), and `POOLED_10SEEDS_MACRO_SUMMARY_111.csv`
    (merging sealed Exp 109 seeds 5-9 with fresh Exp 111 seeds 10-14 for N=70 power).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP100 = ROOT / "experiments" / "100_scope_public_benchmarks"
EXP105 = ROOT / "experiments" / "105_libra_public_blind_benchmarks"
EXP109 = ROOT / "experiments" / "109_libra_aligned_public_verification"

for _p in (str(HERE), str(EXP100), str(EXP105), str(EXP109)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from baselines105 import (  # noqa: E402
    SamePredictorCounterfactualPolicy,
    fit_eddi_cmi,
    fit_official_dime,
    fit_official_fixed_mlp,
    fit_official_gdfs,
    fit_official_sefa,
)
from datasets100 import load_benchmark  # noqa: E402
from eval100 import evaluate_sequential_afa, evaluate_shared_quota, make_baseline_partial_context  # noqa: E402
from libra109 import fit_libra_same_pred_v11, fit_libra_v11  # noqa: E402

RUNTIME_111 = Path(str(Path(os.environ.get("LIBRA_OUTPUT_DIR", "outputs")) / "111_libra_confirmatory_blind_seeds10_14"))
RUNTIME_111.mkdir(parents=True, exist_ok=True)
EXP109_PER_SEED = EXP109 / "PER_SEED_RESULTS_109.json"

BENCHMARKS = ("syn1", "cube_nm", "housing", "bank", "miniboone", "physionet", "diabetes")
BLIND_SEEDS = (10, 11, 12, 13, 14)
METHODS = ("FixedMLP", "EDDI_CMI", "GDFS", "DIME", "AACO_kNN", "SEFA", "LIBRA_v11_SamePred", "LIBRA_v11")
USE_DOUBLE_Q: bool = True


def write_seal111() -> dict[str, str]:
    files = ("run111.py", "verify111.py")
    hashes = {fn: hashlib.sha256((HERE / fn).read_bytes()).hexdigest() for fn in files}
    seal_path = HERE / "SEAL111.json"
    if not seal_path.exists():
        seal_path.write_text(
            json.dumps(
                {
                    "experiment": "111_libra_confirmatory_blind_seeds10_14",
                    "benchmarks": list(BENCHMARKS),
                    "blind_seeds": list(BLIND_SEEDS),
                    "use_double_q_locked": USE_DOUBLE_Q,
                    "methods": list(METHODS),
                    "sha256": hashes,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return hashes


def run_single_unit_111(ds_name: str, seed: int) -> dict:
    unit_dir = RUNTIME_111 / "test_runs" / ds_name / f"seed_{seed}"
    done_json = unit_dir / "unit_result_111.json"
    if done_json.exists():
        return json.loads(done_json.read_text(encoding="utf-8"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    unit_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    m_seed = 1000 + 97 * seed

    split = load_benchmark(ds_name, split_seed=seed, allow_test=True)
    assert split.X_test_std is not None and split.y_test is not None
    mg_base_test = make_baseline_partial_context(split.M_test, split.groups, seed=7000 + seed)

    fixed_pol = fit_official_fixed_mlp(split, m_seed, device, unit_dir)
    aaco_pol = SamePredictorCounterfactualPolicy(fixed_pol, split, mode="aaco_knn", seed=m_seed)
    eddi_pol = fit_eddi_cmi(split, m_seed, device, unit_dir)
    dime_pol = fit_official_dime(split, m_seed, device, unit_dir)
    gdfs_pol = fit_official_gdfs(split, m_seed, device, unit_dir)
    sefa_pol = fit_official_sefa(split, m_seed, device, unit_dir)
    libra_sp = fit_libra_same_pred_v11(fixed_pol, split, seed=m_seed, double_q=USE_DOUBLE_Q)
    libra_full = fit_libra_v11(split, seed=m_seed, device=device, double_q=USE_DOUBLE_Q)

    torch.save(
        {"predictor": libra_full.predictor.state_dict(), "policy": libra_full.policy_net.state_dict()},
        unit_dir / "libra_v11_best.pt",
    )

    pol_map = (
        ("FixedMLP", fixed_pol, fixed_pol.predict_proba),
        ("EDDI_CMI", eddi_pol, eddi_pol.predict_proba),
        ("GDFS", gdfs_pol, gdfs_pol.predict_proba),
        ("DIME", dime_pol, dime_pol.predict_proba),
        ("AACO_kNN", aaco_pol, aaco_pol.predict_proba),
        ("SEFA", sefa_pol, sefa_pol.predict_proba),
        ("LIBRA_v11_SamePred", libra_sp, libra_sp.predict_proba),
        ("LIBRA_v11", libra_full, libra_full.predict_proba),
    )

    out_methods: dict[str, dict] = {}
    n_k = max(len(split.y_test) / 1000.0, 1e-6)
    for m_name, pol, p_fn in pol_map:
        if device.type == "cuda":
            torch.cuda.synchronize()
        ts_seq = time.perf_counter()
        seq = evaluate_sequential_afa(
            pol, p_fn, split.X_test_std, split.X_test_cdf, split.y_test, split.M_test,
            split.groups, split.max_budget, split.metric, device,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        seq_ms = float((time.perf_counter() - ts_seq) * 1000.0 / n_k)

        if device.type == "cuda":
            torch.cuda.synchronize()
        ts_sq = time.perf_counter()
        sq = evaluate_shared_quota(
            pol, p_fn, split.X_test_std, split.X_test_cdf, split.y_test, split.M_test,
            mg_base_test, split.groups, split.metric, device,
            static_order_scores=fixed_pol.group_order_scores,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        sq_ms = float((time.perf_counter() - ts_sq) * 1000.0 / n_k)

        vals0, cnts0 = np.unique(seq["picks"][:, 0], return_counts=True)
        out_methods[m_name] = {
            "seq_auc": seq["auc"],
            "seq_curve": seq["curve"],
            "seq_step0": seq["step0"],
            "seq_step_early": seq["step_early"],
            "seq_step_final": seq["step_final"],
            "top_step0_group": int(vals0[cnts0.argmax()]),
            "top_step0_pct": float(100.0 * cnts0.max() / len(seq["picks"])),
            "seq_ms_per_1k": seq_ms,
            "sq_ms_per_1k": sq_ms,
            "shared_quota": sq,
        }

    # Exact FixedMLP SamePred parity check across FixedMLP, AACO_kNN, LIBRA_v11_SamePred
    e0_sp = abs(out_methods["LIBRA_v11_SamePred"]["seq_step0"] - out_methods["FixedMLP"]["seq_step0"])
    eb_sp = abs(out_methods["LIBRA_v11_SamePred"]["shared_quota"]["base"] - out_methods["FixedMLP"]["shared_quota"]["base"])
    e0_aa = abs(out_methods["AACO_kNN"]["seq_step0"] - out_methods["FixedMLP"]["seq_step0"])
    eb_aa = abs(out_methods["AACO_kNN"]["shared_quota"]["base"] - out_methods["FixedMLP"]["shared_quota"]["base"])
    max_par = max(e0_sp, eb_sp, e0_aa, eb_aa)
    assert max_par < 1e-6, f"FixedMLP parity error on {ds_name} s={seed}: {max_par}"

    unit_res = {
        "dataset": ds_name,
        "seed": seed,
        "metric": split.metric,
        "double_q": USE_DOUBLE_Q,
        "n_test": int(len(split.y_test)),
        "num_groups": int(len(split.groups)),
        "max_budget": int(split.max_budget),
        "fixed_mlp_parity_err": float(max_par),
        "methods": out_methods,
        "elapsed_sec": float(time.time() - t0),
    }
    done_json.write_text(json.dumps(unit_res, indent=2), encoding="utf-8")

    del fixed_pol, aaco_pol, eddi_pol, dime_pol, gdfs_pol, sefa_pol, libra_sp, libra_full, split
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return unit_res


def _build_macro_rows(units: list[dict]) -> list[dict]:
    lib_all_seq = np.array([u["methods"]["LIBRA_v11"]["seq_auc"] for u in units], dtype=np.float64)
    lib_all_q50 = np.array([u["methods"]["LIBRA_v11"]["shared_quota"]["quotas"]["q50"]["metric"] for u in units], dtype=np.float64)
    lib_lat = float(np.mean([u["methods"]["LIBRA_v11"]["seq_ms_per_1k"] for u in units]))
    rows: list[dict] = []
    for m in METHODS:
        m_seq = np.array([u["methods"][m]["seq_auc"] for u in units], dtype=np.float64)
        m_q50 = np.array([u["methods"][m]["shared_quota"]["quotas"]["q50"]["metric"] for u in units], dtype=np.float64)
        m_fin = np.array([u["methods"][m]["seq_step_final"] for u in units], dtype=np.float64)
        m_lat = np.array([u["methods"][m]["seq_ms_per_1k"] for u in units], dtype=np.float64)
        rows.append({
            "method": m,
            "n_units": len(units),
            "macro_seq_auc": float(m_seq.mean()),
            "macro_q50": float(m_q50.mean()),
            "macro_final": float(m_fin.mean()),
            "macro_seq_ms_per_1k": float(m_lat.mean()),
            "speedup_vs_method": float(m_lat.mean() / max(lib_lat, 1e-6)),
            "libra_v11_seq_wins": int(np.sum(lib_all_seq > m_seq + 1e-9)) if m != "LIBRA_v11" else 0,
            "paired_t_p_seq": float(stats.ttest_rel(lib_all_seq, m_seq).pvalue) if m != "LIBRA_v11" else np.nan,
            "wilcoxon_p_seq": float(stats.wilcoxon(lib_all_seq - m_seq).pvalue) if m != "LIBRA_v11" else np.nan,
            "libra_v11_q50_wins": int(np.sum(lib_all_q50 > m_q50 + 1e-9)) if m != "LIBRA_v11" else 0,
            "paired_t_p_q50": float(stats.ttest_rel(lib_all_q50, m_q50).pvalue) if m != "LIBRA_v11" else np.nan,
            "wilcoxon_p_q50": float(stats.wilcoxon(lib_all_q50 - m_q50).pvalue) if m != "LIBRA_v11" else np.nan,
        })

    # Apply Holm-Bonferroni correction across the 7 baseline/ablation comparisons against LIBRA_v11
    df = pd.DataFrame(rows)
    mask = df["method"] != "LIBRA_v11"
    for pcol, hcol in (
        ("paired_t_p_seq", "holm_t_p_seq"),
        ("wilcoxon_p_seq", "holm_wilcoxon_p_seq"),
        ("paired_t_p_q50", "holm_t_p_q50"),
        ("wilcoxon_p_q50", "holm_wilcoxon_p_q50"),
    ):
        adj = np.full(len(df), np.nan, dtype=np.float64)
        adj[mask.to_numpy()] = multipletests(df.loc[mask, pcol].to_numpy(dtype=np.float64), method="holm")[1]
        df[hcol] = adj
    return df.to_dict(orient="records")


def export_all_111(units: list[dict]) -> None:
    units_sorted = sorted(units, key=lambda u: (BENCHMARKS.index(u["dataset"]), u["seed"]))
    (HERE / "PER_SEED_RESULTS_111.json").write_text(json.dumps(units_sorted, indent=2), encoding="utf-8")

    seq_rows, sq_rows = [], []
    for ds in BENCHMARKS:
        ds_units = [u for u in units_sorted if u["dataset"] == ds]
        lib_aucs = np.array([u["methods"]["LIBRA_v11"]["seq_auc"] for u in ds_units], dtype=np.float64)
        lib_q50 = np.array([u["methods"]["LIBRA_v11"]["shared_quota"]["quotas"]["q50"]["metric"] for u in ds_units], dtype=np.float64)
        for m in METHODS:
            aucs = np.array([u["methods"][m]["seq_auc"] for u in ds_units], dtype=np.float64)
            finals = np.array([u["methods"][m]["seq_step_final"] for u in ds_units], dtype=np.float64)
            diff_a = lib_aucs - aucs
            seq_rows.append({
                "dataset": ds, "metric": ds_units[0]["metric"], "method": m,
                "seq_auc_mean": float(aucs.mean()), "seq_auc_sd": float(aucs.std(ddof=1)),
                "final_mean": float(finals.mean()), "final_sd": float(finals.std(ddof=1)),
                "libra_v11_minus_method": float(diff_a.mean()),
                "libra_v11_wins_of_5": int(np.sum(lib_aucs > aucs + 1e-9)) if m != "LIBRA_v11" else 0,
                "paired_p_vs_libra_v11": float(stats.ttest_rel(lib_aucs, aucs).pvalue) if m != "LIBRA_v11" and np.std(diff_a, ddof=1) > 1e-12 else np.nan,
            })
            q50 = np.array([u["methods"][m]["shared_quota"]["quotas"]["q50"]["metric"] for u in ds_units], dtype=np.float64)
            diff_q = lib_q50 - q50
            sq_rows.append({
                "dataset": ds, "metric": ds_units[0]["metric"], "method": m,
                "q50_mean": float(q50.mean()), "q50_sd": float(q50.std(ddof=1)),
                "libra_v11_minus_method_q50": float(diff_q.mean()),
                "libra_v11_q50_wins_of_5": int(np.sum(lib_q50 > q50 + 1e-9)) if m != "LIBRA_v11" else 0,
                "paired_p_q50_vs_libra_v11": float(stats.ttest_rel(lib_q50, q50).pvalue) if m != "LIBRA_v11" and np.std(diff_q, ddof=1) > 1e-12 else np.nan,
            })

    pd.DataFrame(seq_rows).to_csv(HERE / "SEQUENTIAL_SUMMARY_111.csv", index=False)
    pd.DataFrame(sq_rows).to_csv(HERE / "SHARED_QUOTA_SUMMARY_111.csv", index=False)
    pd.DataFrame(_build_macro_rows(units_sorted)).to_csv(HERE / "GLOBAL_MACRO_SUMMARY_111.csv", index=False)

    # Pooled 10-blind-seed summary (Exp 109 seeds 5-9 + Exp 111 seeds 10-14 = 70 independent blind units)
    if EXP109_PER_SEED.exists():
        u109 = json.loads(EXP109_PER_SEED.read_text(encoding="utf-8"))
        pooled_units = []
        for u in u109 + units_sorted:
            pooled_units.append({
                "dataset": u["dataset"], "seed": u["seed"], "metric": u["metric"],
                "methods": {m: u["methods"][m] for m in METHODS},
            })
        pd.DataFrame(_build_macro_rows(pooled_units)).to_csv(HERE / "POOLED_10SEEDS_MACRO_SUMMARY_111.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 111: Untouched Confirmatory Blind Seeds 10-14.")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--seal", action="store_true")
    args = parser.parse_args()

    write_seal111()
    if args.seal:
        print("[Run111] SEAL111 written.", flush=True)
        return

    jobs = [(ds, sd) for ds in BENCHMARKS for sd in BLIND_SEEDS]
    if args.summarize_only:
        units = [json.loads((RUNTIME_111 / "test_runs" / ds / f"seed_{sd}" / "unit_result_111.json").read_text(encoding="utf-8")) for ds, sd in jobs]
        export_all_111(units)
        print("[Run111] Summarized 35 blind units.", flush=True)
        return

    t0 = time.time()
    print(f"[Run111] Running 35 untouched blind units (seeds 10-14) with USE_DOUBLE_Q={USE_DOUBLE_Q}, workers={args.workers}...", flush=True)
    units: list[dict] = []
    if args.workers <= 1:
        for ds, sd in jobs:
            r = run_single_unit_111(ds, sd)
            units.append(r)
            print(f"  [{len(units):2d}/35 | {ds:10s} s={sd}] LIBRA_v11 SeqAUC={r['methods']['LIBRA_v11']['seq_auc']:.4f} SamePred={r['methods']['LIBRA_v11_SamePred']['seq_auc']:.4f}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(run_single_unit_111, ds, sd): (ds, sd) for ds, sd in jobs}
            for f in as_completed(futs):
                r = f.result()
                units.append(r)
                print(
                    f"  [{len(units):2d}/35 | {r['dataset']:10s} s={r['seed']}] "
                    f"LIBRA_v11 SeqAUC={r['methods']['LIBRA_v11']['seq_auc']:.4f} Q50={r['methods']['LIBRA_v11']['shared_quota']['quotas']['q50']['metric']:.4f} ({r['elapsed_sec']:.1f}s)",
                    flush=True,
                )

    export_all_111(units)
    print(f"[Run111] Complete in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
