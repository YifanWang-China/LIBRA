"""Official Blind-Seed Public Benchmark Runner for Experiment 105 (LIBRA, Seeds 5-9 × 7 Benchmarks).

STRICT SCIENTIFIC INTEGRITY & ANTI-OVERFITTING PROTOCOL:
  - Evaluates on 5 COMPLETELY UNTOUCHED BLIND SEEDS (`SEEDS = (5, 6, 7, 8, 9)`), disjoint from
    historical seeds `0..4` used in prior experiments `100-104`.
  - Covers ALL 7 official public AFA benchmarks (`syn1`, `cube_nm`, `housing`, `bank`, `miniboone`,
    `physionet`, `diabetes` = 35 benchmark-seed units).
  - Benchmarks all 8 methods head-to-head on identical splits & masks:
      `FixedMLP`, `EDDI_CMI` (ICML'19), `GDFS` (ICML'23), `DIME` (ICLR'24),
      `AACO_kNN` (ICML'24), `SEFA` (ICML'25, https://arxiv.org/abs/2508.01957),
      `LIBRA_SamePred` (pure policy on frozen FixedMLP), and `LIBRA` (ours).
  - Exports Sequential AFA summary, Shared-Quota summary, Wall-Clock Inference Latency summary,
    and 6-way Component Ablation summary, all deterministically verified by `verify105.py`.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats
import torch

HERE = Path(__file__).resolve().parent
EXP100 = HERE.parent / "100_scope_public_benchmarks"
for _p in (str(HERE), str(EXP100)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from baselines105 import (  # noqa: E402
    SamePredictorCounterfactualPolicy,
    fit_eddi_cmi,
    fit_libra_same_pred,
    fit_official_dime,
    fit_official_fixed_mlp,
    fit_official_gdfs,
    fit_official_sefa,
)
from datasets100 import load_benchmark  # noqa: E402
from eval100 import evaluate_sequential_afa, evaluate_shared_quota, make_baseline_partial_context  # noqa: E402
from libra105 import fit_libra  # noqa: E402

RUNTIME_105 = Path(str(Path(os.environ.get("LIBRA_OUTPUT_DIR", "outputs")) / "105_libra_public_blind_benchmarks"))
BENCHMARKS = ("syn1", "cube_nm", "housing", "bank", "miniboone", "physionet", "diabetes")
BLIND_SEEDS = (5, 6, 7, 8, 9)
METHODS = ("FixedMLP", "EDDI_CMI", "GDFS", "DIME", "AACO_kNN", "SEFA", "LIBRA_SamePred", "LIBRA")


def write_seal105() -> dict[str, str]:
    files = ("libra105.py", "baselines105.py", "run105.py")
    hashes = {fn: hashlib.sha256((HERE / fn).read_bytes()).hexdigest() for fn in files}
    seal_path = HERE / "SEAL105.json"
    if not seal_path.exists():
        seal_path.write_text(
            json.dumps(
                {
                    "experiment": "105_libra_public_blind_benchmarks",
                    "benchmarks": list(BENCHMARKS),
                    "blind_seeds": list(BLIND_SEEDS),
                    "methods": list(METHODS),
                    "sha256": hashes,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return hashes


def run_single_unit(ds_name: str, seed: int) -> dict:
    unit_dir = RUNTIME_105 / "test_runs" / ds_name / f"seed_{seed}"
    done_json = unit_dir / "unit_result.json"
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
    libra_sp = fit_libra_same_pred(fixed_pol, split, seed=m_seed)
    libra_full = fit_libra(split, seed=m_seed, device=device)

    torch.save(
        {"predictor": libra_full.predictor.state_dict(), "policy": libra_full.policy_net.state_dict()},
        unit_dir / "libra_full_best.pt",
    )

    method_objs = [
        ("FixedMLP", fixed_pol, fixed_pol.predict_proba),
        ("EDDI_CMI", eddi_pol, eddi_pol.predict_proba),
        ("GDFS", gdfs_pol, gdfs_pol.predict_proba),
        ("DIME", dime_pol, dime_pol.predict_proba),
        ("AACO_kNN", aaco_pol, aaco_pol.predict_proba),
        ("SEFA", sefa_pol, sefa_pol.predict_proba),
        ("LIBRA_SamePred", libra_sp, libra_sp.predict_proba),
        ("LIBRA", libra_full, libra_full.predict_proba),
    ]

    unit_res = {
        "dataset": ds_name,
        "seed": seed,
        "metric": split.metric,
        "n_test": int(len(split.y_test)),
        "num_groups": int(len(split.groups)),
        "max_budget": int(split.max_budget),
        "methods": {},
    }

    n_k = max(len(split.y_test) / 1000.0, 1e-6)
    for m_name, pol, p_fn in method_objs:
        if device.type == "cuda":
            torch.cuda.synchronize()
        ts_seq = time.perf_counter()
        seq = evaluate_sequential_afa(
            pol, p_fn, split.X_test_std, split.X_test_cdf, split.y_test, split.M_test,
            split.groups, split.max_budget, split.metric, device,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        seq_ms_per_1k = float((time.perf_counter() - ts_seq) * 1000.0 / n_k)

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
        sq_ms_per_1k = float((time.perf_counter() - ts_sq) * 1000.0 / n_k)

        if m_name in ("AACO_kNN", "LIBRA_SamePred"):
            assert abs(sq["base"] - unit_res["methods"]["FixedMLP"]["shared_quota"]["base"]) < 1e-6

        vals0, cnts0 = np.unique(seq["picks"][:, 0], return_counts=True)
        top0_g = int(vals0[cnts0.argmax()])
        top0_pct = float(100.0 * cnts0.max() / len(seq["picks"]))
        unit_res["methods"][m_name] = {
            "seq_auc": seq["auc"],
            "seq_curve": seq["curve"],
            "seq_step0": seq["step0"],
            "seq_step_early": seq["step_early"],
            "seq_step_final": seq["step_final"],
            "top_step0_group": top0_g,
            "top_step0_pct": top0_pct,
            "seq_ms_per_1k": seq_ms_per_1k,
            "sq_ms_per_1k": sq_ms_per_1k,
            "shared_quota": sq,
        }

    unit_res["elapsed_sec"] = float(time.time() - t0)
    done_json.write_text(json.dumps(unit_res, indent=2), encoding="utf-8")
    return unit_res


def run_ablation_unit(ds_name: str, seed: int) -> dict:
    abl_dir = RUNTIME_105 / "ablations" / ds_name / f"seed_{seed}"
    done_json = abl_dir / "ablation_result.json"
    if done_json.exists():
        return json.loads(done_json.read_text(encoding="utf-8"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    abl_dir.mkdir(parents=True, exist_ok=True)
    m_seed = 1000 + 97 * seed
    split = load_benchmark(ds_name, split_seed=seed, allow_test=True)
    mg_base_test = make_baseline_partial_context(split.M_test, split.groups, seed=7000 + seed)

    variants = [
        ("LIBRA_Full", dict(use_cross=True, reward_metric=None, myopic_only=False, coadapt=True, deconfound=True)),
        ("w/o_Functional_Influence_CE", dict(use_cross=True, reward_metric="ce_ablation", myopic_only=False, coadapt=True, deconfound=True)),
        ("w/o_Martingale_Deconfound", dict(use_cross=True, reward_metric=None, myopic_only=False, coadapt=True, deconfound=False)),
        ("w/o_Trapezoidal_Bellman_Myopic", dict(use_cross=True, reward_metric=None, myopic_only=True, coadapt=True, deconfound=True)),
        ("w/o_LowRank_Cross", dict(use_cross=False, reward_metric=None, myopic_only=False, coadapt=True, deconfound=True)),
        ("w/o_Trajectory_CoAdapt", dict(use_cross=True, reward_metric=None, myopic_only=False, coadapt=False, deconfound=True)),
    ]

    out = {"dataset": ds_name, "seed": seed, "variants": {}}
    for vname, kw in variants:
        ag = fit_libra(split, seed=m_seed, device=device, **kw)
        seq = evaluate_sequential_afa(
            ag, ag.predict_proba, split.X_test_std, split.X_test_cdf, split.y_test, split.M_test,
            split.groups, split.max_budget, split.metric, device,
        )
        sq = evaluate_shared_quota(
            ag, ag.predict_proba, split.X_test_std, split.X_test_cdf, split.y_test, split.M_test,
            mg_base_test, split.groups, split.metric, device,
        )
        out["variants"][vname] = {
            "seq_auc": seq["auc"],
            "seq_early": seq["step_early"],
            "seq_final": seq["step_final"],
            "q50": sq["quotas"]["q50"]["metric"],
        }
    done_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def summarize_all(all_units: list[dict], abl_units: list[dict]) -> None:
    all_units_sorted = sorted(all_units, key=lambda u: (BENCHMARKS.index(u["dataset"]), u["seed"]))
    (HERE / "PER_SEED_RESULTS.json").write_text(json.dumps(all_units_sorted, indent=2), encoding="utf-8")

    seq_rows = []
    sq_rows = []
    lat_rows = []

    for ds in BENCHMARKS:
        ds_units = [u for u in all_units_sorted if u["dataset"] == ds]
        lib_aucs = np.array([u["methods"]["LIBRA"]["seq_auc"] for u in ds_units], dtype=np.float64)
        lib_q50 = np.array([u["methods"]["LIBRA"]["shared_quota"]["quotas"]["q50"]["metric"] for u in ds_units], dtype=np.float64)

        for m in METHODS:
            aucs = np.array([u["methods"][m]["seq_auc"] for u in ds_units], dtype=np.float64)
            earlies = np.array([u["methods"][m]["seq_step_early"] for u in ds_units], dtype=np.float64)
            finals = np.array([u["methods"][m]["seq_step_final"] for u in ds_units], dtype=np.float64)
            diff_auc = lib_aucs - aucs
            p_val = float(stats.ttest_rel(lib_aucs, aucs).pvalue) if m != "LIBRA" and np.std(diff_auc, ddof=1) > 1e-12 else np.nan
            seq_rows.append({
                "dataset": ds,
                "metric": ds_units[0]["metric"],
                "method": m,
                "seq_auc_mean": float(aucs.mean()),
                "seq_auc_sd": float(aucs.std(ddof=1)),
                "step3_mean": float(earlies.mean()),
                "step3_sd": float(earlies.std(ddof=1)),
                "final_mean": float(finals.mean()),
                "final_sd": float(finals.std(ddof=1)),
                "libra_minus_method_auc": float(diff_auc.mean()),
                "libra_wins_of_5": int(np.sum(lib_aucs > aucs + 1e-9)) if m != "LIBRA" else 0,
                "paired_p_vs_libra": p_val,
            })

            q25 = np.array([u["methods"][m]["shared_quota"]["quotas"]["q25"]["metric"] for u in ds_units], dtype=np.float64)
            q50 = np.array([u["methods"][m]["shared_quota"]["quotas"]["q50"]["metric"] for u in ds_units], dtype=np.float64)
            q75 = np.array([u["methods"][m]["shared_quota"]["quotas"]["q75"]["metric"] for u in ds_units], dtype=np.float64)
            base_v = np.array([u["methods"][m]["shared_quota"]["base"] for u in ds_units], dtype=np.float64)
            sw50 = np.array([u["methods"][m]["shared_quota"]["quotas"]["q50"].get("personalized_switching_gain", 0.0) for u in ds_units], dtype=np.float64)
            diff_q50 = lib_q50 - q50
            p_q50 = float(stats.ttest_rel(lib_q50, q50).pvalue) if m != "LIBRA" and np.std(diff_q50, ddof=1) > 1e-12 else np.nan
            sq_rows.append({
                "dataset": ds,
                "metric": ds_units[0]["metric"],
                "method": m,
                "base_mean": float(base_v.mean()),
                "q25_mean": float(q25.mean()),
                "q25_sd": float(q25.std(ddof=1)),
                "q50_mean": float(q50.mean()),
                "q50_sd": float(q50.std(ddof=1)),
                "q75_mean": float(q75.mean()),
                "q75_sd": float(q75.std(ddof=1)),
                "q50_personalized_switch_gain": float(sw50.mean()),
                "libra_minus_method_q50": float(diff_q50.mean()),
                "libra_q50_wins_of_5": int(np.sum(lib_q50 > q50 + 1e-9)) if m != "LIBRA" else 0,
                "paired_p_q50_vs_libra": p_q50,
            })

            seq_lat = np.array([u["methods"][m]["seq_ms_per_1k"] for u in ds_units], dtype=np.float64)
            sq_lat = np.array([u["methods"][m]["sq_ms_per_1k"] for u in ds_units], dtype=np.float64)
            lat_rows.append({
                "dataset": ds,
                "method": m,
                "seq_rollout_ms_per_1k": float(seq_lat.mean()),
                "shared_quota_ms_per_1k": float(sq_lat.mean()),
            })

    # Global macro-average summary across all 35 benchmark-seed units
    global_rows = []
    lib_all_seq = np.array([u["methods"]["LIBRA"]["seq_auc"] for u in all_units_sorted], dtype=np.float64)
    lib_all_q50 = np.array([u["methods"]["LIBRA"]["shared_quota"]["quotas"]["q50"]["metric"] for u in all_units_sorted], dtype=np.float64)
    for m in METHODS:
        m_seq = np.array([u["methods"][m]["seq_auc"] for u in all_units_sorted], dtype=np.float64)
        m_q50 = np.array([u["methods"][m]["shared_quota"]["quotas"]["q50"]["metric"] for u in all_units_sorted], dtype=np.float64)
        m_fin = np.array([u["methods"][m]["seq_step_final"] for u in all_units_sorted], dtype=np.float64)
        m_lat = np.array([u["methods"][m]["seq_ms_per_1k"] for u in all_units_sorted], dtype=np.float64)
        p_t_seq = float(stats.ttest_rel(lib_all_seq, m_seq).pvalue) if m != "LIBRA" else np.nan
        p_w_seq = float(stats.wilcoxon(lib_all_seq - m_seq).pvalue) if m != "LIBRA" else np.nan
        p_t_q50 = float(stats.ttest_rel(lib_all_q50, m_q50).pvalue) if m != "LIBRA" else np.nan
        p_w_q50 = float(stats.wilcoxon(lib_all_q50 - m_q50).pvalue) if m != "LIBRA" else np.nan
        global_rows.append({
            "method": m,
            "macro_seq_auc": float(m_seq.mean()),
            "macro_q50": float(m_q50.mean()),
            "macro_final": float(m_fin.mean()),
            "macro_seq_ms_per_1k": float(m_lat.mean()),
            "speedup_vs_method": float(m_lat.mean() / max(np.mean([u["methods"]["LIBRA"]["seq_ms_per_1k"] for u in all_units_sorted]), 1e-6)),
            "libra_seq_wins_of_35": int(np.sum(lib_all_seq > m_seq + 1e-9)) if m != "LIBRA" else 0,
            "paired_t_p_seq": p_t_seq,
            "wilcoxon_p_seq": p_w_seq,
            "libra_q50_wins_of_35": int(np.sum(lib_all_q50 > m_q50 + 1e-9)) if m != "LIBRA" else 0,
            "paired_t_p_q50": p_t_q50,
            "wilcoxon_p_q50": p_w_q50,
        })

    pd.DataFrame(seq_rows).to_csv(HERE / "SEQUENTIAL_SUMMARY.csv", index=False)
    pd.DataFrame(sq_rows).to_csv(HERE / "SHARED_QUOTA_SUMMARY.csv", index=False)
    pd.DataFrame(lat_rows).to_csv(HERE / "LATENCY_SUMMARY.csv", index=False)
    pd.DataFrame(global_rows).to_csv(HERE / "GLOBAL_MACRO_SUMMARY.csv", index=False)

    if abl_units:
        abl_flat = []
        for au in abl_units:
            for vname, vd in au["variants"].items():
                abl_flat.append({"dataset": au["dataset"], "seed": au["seed"], "variant": vname, **vd})
        df_abl = pd.DataFrame(abl_flat)
        df_abl.to_csv(HERE / "ABLATION_PER_SEED.csv", index=False)
        abl_sum = df_abl.groupby(["dataset", "variant"], sort=False)[["seq_auc", "q50", "seq_final"]].agg(["mean", "std"])
        abl_sum.columns = [f"{c}_{st}" for c, st in abl_sum.columns]
        abl_sum.reset_index().to_csv(HERE / "ABLATION_SUMMARY.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--skip-ablations", action="store_true")
    args = parser.parse_args()

    write_seal105()
    t0 = time.time()
    jobs = [(ds, sd) for ds in BENCHMARKS for sd in BLIND_SEEDS]
    print(f"[Run105] Launching {len(jobs)} blind-seed benchmark units (seeds 5-9) with {args.workers} GPU workers...")

    all_units: list[dict] = []
    if args.workers <= 1:
        for ds, sd in jobs:
            res = run_single_unit(ds, sd)
            all_units.append(res)
            lb = res["methods"]["LIBRA"]
            sf = res["methods"]["SEFA"]
            print(f"  [{ds:10s} s={sd}] LIBRA SeqAUC={lb['seq_auc']:.4f} Q50={lb['shared_quota']['quotas']['q50']['metric']:.4f} vs SEFA {sf['seq_auc']:.4f}/{sf['shared_quota']['quotas']['q50']['metric']:.4f} ({res['elapsed_sec']:.1f}s)")
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            fut_map = {pool.submit(run_single_unit, ds, sd): (ds, sd) for ds, sd in jobs}
            for fut in as_completed(fut_map):
                ds, sd = fut_map[fut]
                res = fut.result()
                all_units.append(res)
                lb = res["methods"]["LIBRA"]
                sf = res["methods"]["SEFA"]
                print(
                    f"  [{len(all_units):2d}/{len(jobs)} | {ds:10s} seed={sd} g0={lb['top_step0_group']:2d}] "
                    f"SeqAUC: LIBRA={lb['seq_auc']:.4f} vs SEFA={sf['seq_auc']:.4f} || "
                    f"Q50: LIBRA={lb['shared_quota']['quotas']['q50']['metric']:.4f} vs SEFA={sf['shared_quota']['quotas']['q50']['metric']:.4f} "
                    f"({res['elapsed_sec']:.1f}s)",
                    flush=True,
                )

    abl_units: list[dict] = []
    if not args.skip_ablations:
        abl_jobs = [(ds, sd) for ds in ("syn1", "cube_nm", "bank", "physionet") for sd in (5, 6, 7)]
        print(f"\n[Run105] Launching {len(abl_jobs)} 6-way component ablation units...")
        with ProcessPoolExecutor(max_workers=min(args.workers, 3)) as pool:
            futs = [pool.submit(run_ablation_unit, ds, sd) for ds, sd in abl_jobs]
            for f in as_completed(futs):
                au = f.result()
                abl_units.append(au)
                print(f"  [Ablation {len(abl_units):2d}/{len(abl_jobs)}] {au['dataset']} seed={au['seed']} LIBRA_Full={au['variants']['LIBRA_Full']['seq_auc']:.4f}", flush=True)

    summarize_all(all_units, abl_units)
    print(f"\n[Run105] Complete in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
