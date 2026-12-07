"""One-click offline reproduction & verification CLI for LIBRA.

Usage:
  python reproduce.py --suite quickstart     # ~45s end-to-end verification (default)
  python reproduce.py --suite verify_paper   # Verify all sealed aggregate NMI tables
  python reproduce.py --suite public         # Train & evaluate LIBRA/baselines on bundled benchmarks
  python reproduce.py --suite mnar           # Run causal MNAR World A vs World B intervention
  python reproduce.py --suite clinical_demo  # Run synthetic 4-panel ICU ward & tau_90 safety audit
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch

from libra.baselines import (
    AACOkNNPolicy,
    fit_eddi_cmi,
    fit_libra_same_pred_v11,
    fit_official_dime,
    fit_official_fixed_mlp,
    fit_official_gdfs,
    fit_official_sefa,
)
from libra.clinical_demo import run_synthetic_clinical_stewardship_demo
from libra.core import fit_libra_v11
from libra.datasets import PUBLIC_BENCHMARKS, load_public_benchmark
from libra.evaluation import evaluate_sequential_and_quota
from libra.mnar import run_mnar_comparison

REPO_ROOT = Path(__file__).resolve().parent
ALL_PUBLIC_METHODS = ("LIBRA", "LIBRA_SamePred", "SEFA", "GDFS", "AACO_kNN", "DIME", "FixedMLP", "EDDI_CMI")


def verify_bundled_data() -> None:
    """Verify SHA-256 checksums of all bundled public benchmark archives."""
    data_dir = REPO_ROOT / "data" / "public_benchmarks"
    manifest = json.loads((data_dir / "DATASET_MANIFEST.json").read_text(encoding="utf-8"))
    for fname, meta in manifest["files"].items():
        fp = data_dir / fname
        assert fp.exists(), f"Missing bundled dataset: {fp}"
        h = hashlib.sha256()
        with fp.open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        assert h.hexdigest() == meta["sha256"], f"Checksum mismatch for {fname}"
    print(f"[DATA PASS] Verified {len(manifest['files'])} bundled public benchmark archives (SHA-256 intact).")


def verify_paper_aggregates() -> None:
    """Verify key aggregate manuscript metrics and 18-family (326-test) Holm-Bonferroni audit."""
    agg = REPO_ROOT / "results" / "paper_aggregates"
    macro = pd.read_csv(agg / "POOLED_10SEEDS_MACRO_SUMMARY_111.csv").set_index("method")
    assert abs(float(macro.loc["LIBRA_v11", "macro_seq_auc"]) - 0.7670) < 0.001
    assert abs(float(macro.loc["LIBRA_v11", "macro_q50"]) - 0.6597) < 0.001
    assert abs(float(macro.loc["SEFA", "macro_seq_auc"]) - 0.7637) < 0.001

    mnar = pd.read_csv(agg / "SYNTH_MNAR_SUMMARY.csv")
    a3_libra = mnar[(mnar["alpha"] == 3.0) & (mnar["method"] == "LIBRA_Deconfounded")].iloc[0]
    assert float(a3_libra["worldB_do_clean_spur_rate_all_pct_mean"]) < 0.1

    ens = pd.read_csv(agg / "ENSEMBLE_B100_SUMMARY.csv")
    mimic_libra = ens[(ens["task"] == "mimic_cvicu") & (ens["method"] == "LIBRA")].iloc[0]
    assert float(mimic_libra["ens_auroc"]) > 0.80

    holm = pd.read_csv(agg / "GLOBAL_MULTIPLICITY_HOLM_SUMMARY.csv")
    assert len(holm) == 326, f"Expected 326 tests, got {len(holm)}"
    n_families = int(holm["family"].nunique())
    assert n_families == 18, f"Expected 18 families, got {n_families}"
    n_sig = int(holm["significant_holm_005"].sum())
    assert n_sig == 185, f"Expected 185 Holm-significant tests, got {n_sig}"
    print(
        f"[PAPER PASS] N=70 Public Macro Seq-AUC={macro.loc['LIBRA_v11', 'macro_seq_auc']:.4f} "
        f"(Q50={macro.loc['LIBRA_v11', 'macro_q50']:.4f}); "
        f"MNAR alpha=3.0 decoy={a3_libra['worldB_do_clean_spur_rate_all_pct_mean']:.2f}%; "
        f"MIMIC-CVICU B=1.0 AUROC={mimic_libra['ens_auroc']:.4f}; "
        f"Global Holm-Bonferroni={n_sig}/{len(holm)} significant across {n_families} families."
    )


def run_public_suite(
    datasets: list[str],
    seeds: list[int],
    methods: list[str],
    device: torch.device,
    quick: bool = False,
) -> None:
    if "all" in methods:
        methods = list(ALL_PUBLIC_METHODS)
    ep_p, ep_q = (22, 14) if quick else (85, 36)
    for ds in datasets:
        for seed in seeds:
            split = load_public_benchmark(ds, split_seed=seed, allow_test=True)
            fixed_cache = None
            for method in methods:
                use_cdf = True
                m_seed = 1000 + 97 * int(seed)
                if method == "LIBRA":
                    agent = fit_libra_v11(split, seed=m_seed, device=device, double_q=True, epochs_pred=ep_p, epochs_policy=ep_q)
                elif method == "LIBRA_SamePred":
                    fixed_cache = fixed_cache or fit_official_fixed_mlp(split, seed=m_seed, device=device)
                    agent = fit_libra_same_pred_v11(fixed_cache, split, seed=m_seed, double_q=True, epochs_q=14 if quick else 32)
                    use_cdf = False
                elif method == "SEFA":
                    agent = fit_official_sefa(split, seed=m_seed, device=device)
                elif method == "DIME":
                    agent = fit_official_dime(split, seed=m_seed, device=device)
                    use_cdf = False
                elif method == "GDFS":
                    agent = fit_official_gdfs(split, seed=m_seed, device=device)
                    use_cdf = False
                elif method == "FixedMLP":
                    fixed_cache = fixed_cache or fit_official_fixed_mlp(split, seed=m_seed, device=device)
                    agent = fixed_cache
                    use_cdf = False
                elif method == "AACO_kNN":
                    fixed_cache = fixed_cache or fit_official_fixed_mlp(split, seed=m_seed, device=device)
                    agent = AACOkNNPolicy(fixed_cache, split, seed=m_seed)
                    use_cdf = False
                elif method == "EDDI_CMI":
                    agent = fit_eddi_cmi(split, seed=m_seed, device=device, epochs=20 if quick else 55)
                    use_cdf = False
                else:
                    raise ValueError(f"Unknown method {method!r}")

                res = evaluate_sequential_and_quota(agent, split, device=device, split_seed=seed, use_cdf=use_cdf)
                print(
                    f"[PUBLIC] {ds:10s} seed={seed:2d} {method:14s} | Seq-AUC={res['seq_auc']:.4f} | "
                    f"Q50={res['shared_quota']['quotas']['q50']['metric']:.4f} | "
                    f"Final={res['final']:.4f} | {res['ms_per_sample']:.3f} ms/sample"
                )


def run_mnar_suite(alphas: list[float], seeds: list[int], device: torch.device, quick: bool = False) -> None:
    ep_p, ep_q = (22, 14) if quick else (45, 25)
    rows = run_mnar_comparison(alphas=tuple(alphas), seeds=tuple(seeds), device=device, epochs_pred=ep_p, epochs_policy=ep_q)
    for r in rows:
        print(
            f"[MNAR] alpha={r['alpha']:.1f} seed={r['seed']} {r['method']:18s} | "
            f"World-A={r['world_a_final']:.4f} | World-B={r['world_b_final']:.4f} (+{r['world_b_gain']:.4f}) | "
            f"Step-1 True={r['diag_step1_rate']:.1%} | Step-1 Decoy={r['decoy_step1_rate']:.1%} | "
            f"All-Steps Decoy={r['decoy_all_steps_rate']:.2%}"
        )


def run_clinical_suite(device: torch.device, quick: bool = False) -> None:
    ep_p, ep_q = (22, 14) if quick else (40, 22)
    out = run_synthetic_clinical_stewardship_demo(device=device, seed=42, epochs_pred=ep_p, epochs_policy=ep_q)
    print(f"[CLINICAL DEMO] Full-Panel AUROC={out['full_oracle_auroc']:.4f} | Routine={out['routine_blood_ml']:.2f} ml | tau_90={out['tau_90']:.4f}")
    for row in out["budgets"]:
        print(
            f"  B={row['budget']:.2f} | AUROC={row['auroc']:.4f} | Blood={row['blood_ml']:.2f} ml "
            f"(-{row['blood_reduction_pct']:.1f}%) | Spared={row['spared_pct']:.1f}% "
            f"(Missed/1k: LIBRA={row['spared_missed_per_1k_libra']:.1f} vs Oracle={row['spared_missed_per_1k_oracle']:.1f})"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="LIBRA One-Click Reproduction Suite")
    parser.add_argument(
        "--suite",
        choices=("quickstart", "verify_paper", "public", "mnar", "clinical_demo"),
        default="quickstart",
        help="Which reproduction suite to run.",
    )
    parser.add_argument("--datasets", nargs="+", default=["syn1"], choices=PUBLIC_BENCHMARKS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[5])
    parser.add_argument("--methods", nargs="+", default=["LIBRA"], choices=(*ALL_PUBLIC_METHODS, "all"))
    parser.add_argument("--alphas", nargs="+", type=float, default=[3.0])
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    args = parser.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    print(f"=== LIBRA v1.0.0 Reproduction Suite ({args.suite}) on {dev} ===")

    verify_bundled_data()
    if args.suite == "verify_paper":
        verify_paper_aggregates()
    elif args.suite == "public":
        run_public_suite(args.datasets, args.seeds, args.methods, dev, quick=False)
    elif args.suite == "mnar":
        run_mnar_suite(args.alphas, args.seeds, dev, quick=False)
    elif args.suite == "clinical_demo":
        run_clinical_suite(dev, quick=False)
    elif args.suite == "quickstart":
        verify_paper_aggregates()
        run_public_suite(["syn1"], [5], ["LIBRA"], dev, quick=True)
        run_mnar_suite([3.0], [0], dev, quick=True)
        run_clinical_suite(dev, quick=True)
        print("=== QUICKSTART COMPLETE: ALL CHECKS PASSED ===")


if __name__ == "__main__":
    main()
