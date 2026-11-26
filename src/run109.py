"""Experiment 109 Runner: Validation-Selected Double-Q & Scale-Aligned LIBRA v1.1 on 7 Blind Benchmarks (Seeds 5-9).

Strict Zero-Leakage Protocol:
  1. Step 1 (`--select-only`, allow_test=False): Compare double_q=False vs double_q=True on
     dev seeds (0, 1, 2) across ("syn1", "cube_nm", "bank", "physionet") strictly on `val`
     `Seq-AUC` and `Q50`. Save `VAL_SELECTION_109.csv`. Lock `USE_DOUBLE_Q` in this file BEFORE sealing.
  2. Step 2 (Full blind evaluation after SEAL109.json): Run `LIBRA_v11` & `LIBRA_v11_SamePred`
     (reusing frozen `FixedMLP` checkpoints from Exp 105!) across all 35 blind-seed units
     (`Seeds 5-9` x 7 benchmarks), merge against sealed baselines in `105/PER_SEED_RESULTS.json`,
     and export `PER_SEED_RESULTS_109.json`, `GLOBAL_MACRO_SUMMARY_109.csv`,
     `SEQUENTIAL_SUMMARY_109.csv`, and `SHARED_QUOTA_SUMMARY_109.csv`.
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
import gc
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
ROOT = HERE.parents[1]
EXP100 = ROOT / "experiments" / "100_scope_public_benchmarks"
EXP105 = ROOT / "experiments" / "105_libra_public_blind_benchmarks"
for _p in (str(HERE), str(EXP100), str(EXP105)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from baselines100 import OfficialBaselinePolicy, _load_sefa_table17_config, compute_group_avail, groups_to_feat_mask  # noqa: E402
from datasets100 import load_benchmark  # noqa: E402
from eval100 import evaluate_sequential_afa, evaluate_shared_quota, make_baseline_partial_context  # noqa: E402
from libra109 import eval_metric, fit_libra_same_pred_v11, fit_libra_v11  # noqa: E402
from models.fixed_mlp import FixedMLP  # noqa: E402
from sklearn.metrics import auc as sk_auc  # noqa: E402

RUNTIME_105 = Path(str(Path(os.environ.get("LIBRA_OUTPUT_DIR", "outputs")) / "105_libra_public_blind_benchmarks"))
RUNTIME_109 = Path(str(Path(os.environ.get("LIBRA_OUTPUT_DIR", "outputs")) / "109_libra_aligned_public_verification"))
EXP105_PER_SEED = EXP105 / "PER_SEED_RESULTS.json"

BENCHMARKS = ("syn1", "cube_nm", "housing", "bank", "miniboone", "physionet", "diabetes")
BLIND_SEEDS = (5, 6, 7, 8, 9)
DEV_VAL_DATASETS = ("syn1", "cube_nm", "bank", "physionet")
DEV_VAL_SEEDS = (0, 1, 2)
METHODS = ("FixedMLP", "EDDI_CMI", "GDFS", "DIME", "AACO_kNN", "SEFA", "LIBRA_v11_SamePred", "LIBRA_v11")

# Locked strictly from Step 2.1 (`--select-only`, allow_test=False) BEFORE SEAL109.json!
USE_DOUBLE_Q: bool | None = True


def write_seal109() -> dict[str, str]:
    files = ("libra109.py", "run109.py", "verify109.py")
    hashes = {fn: hashlib.sha256((HERE / fn).read_bytes()).hexdigest() for fn in files}
    seal_path = HERE / "SEAL109.json"
    if not seal_path.exists():
        seal_path.write_text(
            json.dumps(
                {
                    "experiment": "109_libra_aligned_public_verification",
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


def _eval_val_unit(ds_name: str, seed: int, double_q: bool) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m_seed = 1000 + 97 * seed
    split = load_benchmark(ds_name, split_seed=seed, allow_test=False)
    assert split.X_test_std is None
    ag = fit_libra_v11(split, seed=m_seed, device=device, double_q=double_q)
    seq_val = evaluate_sequential_afa(
        ag, ag.predict_proba, split.X_val_std, split.X_val_cdf, split.y_val, split.M_val,
        split.groups, split.max_budget, split.metric, device,
    )
    mg_base_val = make_baseline_partial_context(split.M_val, split.groups, seed=6000 + seed)
    sq_val = evaluate_shared_quota(
        ag, ag.predict_proba, split.X_val_std, split.X_val_cdf, split.y_val, split.M_val,
        mg_base_val, split.groups, split.metric, device,
    )
    res = {
        "dataset": ds_name,
        "dev_seed": seed,
        "double_q": double_q,
        "val_seq_auc": float(seq_val["auc"]),
        "val_q50": float(sq_val["quotas"]["q50"]["metric"]),
        "val_final": float(seq_val["step_final"]),
    }
    del ag, split
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def run_val_selection() -> bool:
    sel_csv = HERE / "VAL_SELECTION_109.csv"
    rows = []
    for dq in (False, True):
        for ds in DEV_VAL_DATASETS:
            for sd in DEV_VAL_SEEDS:
                r = _eval_val_unit(ds, sd, double_q=dq)
                rows.append(r)
                print(f"  [ValSelect dq={str(dq):5s}] {ds:10s} seed={sd}: val_SeqAUC={r['val_seq_auc']:.4f}, val_Q50={r['val_q50']:.4f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(sel_csv, index=False)
    grp = df.groupby("double_q")[["val_seq_auc", "val_q50", "val_final"]].mean()
    print("\n=== Validation-Only Double-Q Selection Summary (`allow_test=False`) ===")
    print(grp.to_string())
    choose_dq = bool(grp.loc[True, "val_seq_auc"] > grp.loc[False, "val_seq_auc"])
    print(f"Recommended lock: USE_DOUBLE_Q = {choose_dq}")
    return choose_dq


def _load_frozen_fixed_mlp_105(split, ds_name: str, seed: int, device: torch.device) -> OfficialBaselinePolicy:
    ckpt_path = RUNTIME_105 / "test_runs" / ds_name / f"seed_{seed}" / "fixed_mlp_best.pt"
    assert ckpt_path.is_file(), f"Missing frozen Exp 105 checkpoint: {ckpt_path}"
    cfg = _load_sefa_table17_config("fixed_mlp", split.fixed_config_num, split)
    model = FixedMLP(cfg).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state"])
    model.eval()
    pol = OfficialBaselinePolicy("fixed_mlp", model, split, use_cdf=False)
    pol.group_order_scores = ckpt["group_order_scores"].to(device)
    return pol


def run_single_unit_109(ds_name: str, seed: int, double_q: bool) -> dict:
    unit_dir = RUNTIME_109 / "test_runs" / ds_name / f"seed_{seed}"
    done_json = unit_dir / "unit_result_109.json"
    if done_json.exists():
        return json.loads(done_json.read_text(encoding="utf-8"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    unit_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    m_seed = 1000 + 97 * seed

    split = load_benchmark(ds_name, split_seed=seed, allow_test=True)
    assert split.X_test_std is not None and split.y_test is not None
    mg_base_test = make_baseline_partial_context(split.M_test, split.groups, seed=7000 + seed)

    fixed_pol = _load_frozen_fixed_mlp_105(split, ds_name, seed, device)
    libra_sp = fit_libra_same_pred_v11(fixed_pol, split, seed=m_seed, double_q=double_q)
    libra_full = fit_libra_v11(split, seed=m_seed, device=device, double_q=double_q)

    torch.save(
        {"predictor": libra_full.predictor.state_dict(), "policy": libra_full.policy_net.state_dict()},
        unit_dir / "libra_v11_best.pt",
    )

    out_methods = {}
    n_k = max(len(split.y_test) / 1000.0, 1e-6)
    for m_name, pol, p_fn in (
        ("FixedMLP_chk", fixed_pol, fixed_pol.predict_proba),
        ("LIBRA_v11_SamePred", libra_sp, libra_sp.predict_proba),
        ("LIBRA_v11", libra_full, libra_full.predict_proba),
    ):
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

    # Verify exact FixedMLP parity with LIBRA_v11_SamePred at B=0 and base
    assert abs(out_methods["LIBRA_v11_SamePred"]["seq_step0"] - out_methods["FixedMLP_chk"]["seq_step0"]) < 1e-6
    assert abs(out_methods["LIBRA_v11_SamePred"]["shared_quota"]["base"] - out_methods["FixedMLP_chk"]["shared_quota"]["base"]) < 1e-6

    unit_res = {
        "dataset": ds_name,
        "seed": seed,
        "metric": split.metric,
        "double_q": double_q,
        "n_test": int(len(split.y_test)),
        "num_groups": int(len(split.groups)),
        "max_budget": int(split.max_budget),
        "methods": out_methods,
        "elapsed_sec": float(time.time() - t0),
    }
    done_json.write_text(json.dumps(unit_res, indent=2), encoding="utf-8")
    return unit_res


def merge_and_export(units_109: list[dict]) -> None:
    units_105 = json.loads(EXP105_PER_SEED.read_text(encoding="utf-8"))
    map105 = {(u["dataset"], int(u["seed"])): u for u in units_105}
    merged_units = []
    max_fixed_parity_err = 0.0

    for u9 in sorted(units_109, key=lambda u: (BENCHMARKS.index(u["dataset"]), u["seed"])):
        u5 = map105[(u9["dataset"], int(u9["seed"]))]
        # Assert exact FixedMLP parity against Exp 105!
        err0 = abs(u9["methods"]["FixedMLP_chk"]["seq_step0"] - u5["methods"]["FixedMLP"]["seq_step0"])
        errb = abs(u9["methods"]["FixedMLP_chk"]["shared_quota"]["base"] - u5["methods"]["FixedMLP"]["shared_quota"]["base"])
        max_fixed_parity_err = max(max_fixed_parity_err, err0, errb)
        assert err0 < 1e-6 and errb < 1e-6, f"FixedMLP parity mismatch on {(u9['dataset'], u9['seed'])}: {err0}, {errb}"

        merged_methods = {}
        for bm in ("FixedMLP", "EDDI_CMI", "GDFS", "DIME", "AACO_kNN", "SEFA"):
            merged_methods[bm] = u5["methods"][bm]
        merged_methods["LIBRA_v105"] = u5["methods"]["LIBRA"]
        merged_methods["LIBRA_v11_SamePred"] = u9["methods"]["LIBRA_v11_SamePred"]
        merged_methods["LIBRA_v11"] = u9["methods"]["LIBRA_v11"]
        merged_units.append({
            "dataset": u9["dataset"],
            "seed": u9["seed"],
            "metric": u9["metric"],
            "double_q": u9["double_q"],
            "n_test": u9["n_test"],
            "num_groups": u9["num_groups"],
            "max_budget": u9["max_budget"],
            "fixed_mlp_parity_err": float(max(err0, errb)),
            "methods": merged_methods,
        })

    print(f"[Merge109] Max FixedMLP step0/base parity error vs Exp 105 across all 35 units: {max_fixed_parity_err:.3e}")
    (HERE / "PER_SEED_RESULTS_109.json").write_text(json.dumps(merged_units, indent=2), encoding="utf-8")

    all_methods = METHODS + ("LIBRA_v105",)
    seq_rows, sq_rows = [], []
    for ds in BENCHMARKS:
        ds_units = [u for u in merged_units if u["dataset"] == ds]
        lib_aucs = np.array([u["methods"]["LIBRA_v11"]["seq_auc"] for u in ds_units], dtype=np.float64)
        lib_q50 = np.array([u["methods"]["LIBRA_v11"]["shared_quota"]["quotas"]["q50"]["metric"] for u in ds_units], dtype=np.float64)
        for m in all_methods:
            aucs = np.array([u["methods"][m]["seq_auc"] for u in ds_units], dtype=np.float64)
            finals = np.array([u["methods"][m]["seq_step_final"] for u in ds_units], dtype=np.float64)
            diff_a = lib_aucs - aucs
            p_a = float(stats.ttest_rel(lib_aucs, aucs).pvalue) if m != "LIBRA_v11" and np.std(diff_a, ddof=1) > 1e-12 else np.nan
            seq_rows.append({
                "dataset": ds,
                "metric": ds_units[0]["metric"],
                "method": m,
                "seq_auc_mean": float(aucs.mean()),
                "seq_auc_sd": float(aucs.std(ddof=1)),
                "final_mean": float(finals.mean()),
                "final_sd": float(finals.std(ddof=1)),
                "libra_v11_minus_method": float(diff_a.mean()),
                "libra_v11_wins_of_5": int(np.sum(lib_aucs > aucs + 1e-9)) if m != "LIBRA_v11" else 0,
                "paired_p_vs_libra_v11": p_a,
            })
            q50 = np.array([u["methods"][m]["shared_quota"]["quotas"]["q50"]["metric"] for u in ds_units], dtype=np.float64)
            diff_q = lib_q50 - q50
            p_q = float(stats.ttest_rel(lib_q50, q50).pvalue) if m != "LIBRA_v11" and np.std(diff_q, ddof=1) > 1e-12 else np.nan
            sq_rows.append({
                "dataset": ds,
                "metric": ds_units[0]["metric"],
                "method": m,
                "q50_mean": float(q50.mean()),
                "q50_sd": float(q50.std(ddof=1)),
                "libra_v11_minus_method_q50": float(diff_q.mean()),
                "libra_v11_q50_wins_of_5": int(np.sum(lib_q50 > q50 + 1e-9)) if m != "LIBRA_v11" else 0,
                "paired_p_q50_vs_libra_v11": p_q,
            })

    global_rows = []
    lib_all_seq = np.array([u["methods"]["LIBRA_v11"]["seq_auc"] for u in merged_units], dtype=np.float64)
    lib_all_q50 = np.array([u["methods"]["LIBRA_v11"]["shared_quota"]["quotas"]["q50"]["metric"] for u in merged_units], dtype=np.float64)
    lib_lat = float(np.mean([u["methods"]["LIBRA_v11"]["seq_ms_per_1k"] for u in merged_units]))
    for m in all_methods:
        m_seq = np.array([u["methods"][m]["seq_auc"] for u in merged_units], dtype=np.float64)
        m_q50 = np.array([u["methods"][m]["shared_quota"]["quotas"]["q50"]["metric"] for u in merged_units], dtype=np.float64)
        m_fin = np.array([u["methods"][m]["seq_step_final"] for u in merged_units], dtype=np.float64)
        m_lat = np.array([u["methods"][m]["seq_ms_per_1k"] for u in merged_units], dtype=np.float64)
        global_rows.append({
            "method": m,
            "macro_seq_auc": float(m_seq.mean()),
            "macro_q50": float(m_q50.mean()),
            "macro_final": float(m_fin.mean()),
            "macro_seq_ms_per_1k": float(m_lat.mean()),
            "speedup_vs_method": float(m_lat.mean() / max(lib_lat, 1e-6)),
            "libra_v11_seq_wins_of_35": int(np.sum(lib_all_seq > m_seq + 1e-9)) if m != "LIBRA_v11" else 0,
            "paired_t_p_seq": float(stats.ttest_rel(lib_all_seq, m_seq).pvalue) if m != "LIBRA_v11" else np.nan,
            "wilcoxon_p_seq": float(stats.wilcoxon(lib_all_seq - m_seq).pvalue) if m != "LIBRA_v11" else np.nan,
            "libra_v11_q50_wins_of_35": int(np.sum(lib_all_q50 > m_q50 + 1e-9)) if m != "LIBRA_v11" else 0,
            "paired_t_p_q50": float(stats.ttest_rel(lib_all_q50, m_q50).pvalue) if m != "LIBRA_v11" else np.nan,
            "wilcoxon_p_q50": float(stats.wilcoxon(lib_all_q50 - m_q50).pvalue) if m != "LIBRA_v11" else np.nan,
        })

    pd.DataFrame(seq_rows).to_csv(HERE / "SEQUENTIAL_SUMMARY_109.csv", index=False)
    pd.DataFrame(sq_rows).to_csv(HERE / "SHARED_QUOTA_SUMMARY_109.csv", index=False)
    pd.DataFrame(global_rows).to_csv(HERE / "GLOBAL_MACRO_SUMMARY_109.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--select-only", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    if args.select_only:
        run_val_selection()
        return

    assert USE_DOUBLE_Q is not None, "Lock USE_DOUBLE_Q from --select-only before running blind test!"
    write_seal109()
    jobs = [(ds, sd) for ds in BENCHMARKS for sd in BLIND_SEEDS]
    t0 = time.time()
    print(f"[Run109] Running 35 blind units (seeds 5-9) with USE_DOUBLE_Q={USE_DOUBLE_Q}, workers={args.workers}...")
    units_109 = []
    if args.workers <= 1:
        for ds, sd in jobs:
            r = run_single_unit_109(ds, sd, USE_DOUBLE_Q)
            units_109.append(r)
            print(f"  [{ds:10s} s={sd}] LIBRA_v11 SeqAUC={r['methods']['LIBRA_v11']['seq_auc']:.4f} SamePred={r['methods']['LIBRA_v11_SamePred']['seq_auc']:.4f}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(run_single_unit_109, ds, sd, USE_DOUBLE_Q): (ds, sd) for ds, sd in jobs}
            for f in as_completed(futs):
                r = f.result()
                units_109.append(r)
                print(
                    f"  [{len(units_109):2d}/35 | {r['dataset']:10s} s={r['seed']}] "
                    f"LIBRA_v11 SeqAUC={r['methods']['LIBRA_v11']['seq_auc']:.4f} Q50={r['methods']['LIBRA_v11']['shared_quota']['quotas']['q50']['metric']:.4f} ({r['elapsed_sec']:.1f}s)",
                    flush=True,
                )
    merge_and_export(units_109)
    print(f"[Run109] Complete in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
