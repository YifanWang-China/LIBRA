"""Global Holm-Bonferroni Family-Wise Multiplicity Audit across Experiments 106-112."""

from __future__ import annotations

import os
import sys
from pathlib import Path
_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

HERE = Path(__file__).resolve().parent
EXPS = HERE.parent


def _apply_holm_family(rows: list[dict], family_name: str) -> list[dict]:
    if not rows:
        return []
    df = pd.DataFrame(rows)
    pvals = np.clip(df["raw_p"].to_numpy(dtype=np.float64), 0.0, 1.0)
    _, adj, _, _ = multipletests(pvals, method="holm")
    df["family"] = family_name
    df["family_size_m"] = int(len(df))
    df["holm_adjusted_p"] = adj
    df["significant_holm_005"] = adj < 0.05
    return df.to_dict(orient="records")


def main() -> None:
    out_rows: list[dict] = []

    # Family 1 & 2: Public Blind Benchmarks (Exp 109 seeds 5-9 & Exp 111 seeds 10-14 + Pooled N=70)
    for exp_tag, csv_path, fam_prefix in (
        ("Exp109_Seeds5_9", EXPS / "109_libra_aligned_public_verification" / "GLOBAL_MACRO_SUMMARY_109.csv", "Public_Seeds5_9"),
        ("Exp111_Seeds10_14", EXPS / "111_libra_confirmatory_blind_seeds10_14" / "GLOBAL_MACRO_SUMMARY_111.csv", "Public_Seeds10_14"),
        ("Exp111_Pooled_N70", EXPS / "111_libra_confirmatory_blind_seeds10_14" / "POOLED_10SEEDS_MACRO_SUMMARY_111.csv", "Public_Pooled_N70"),
    ):
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path)
        for metric_col, m_label in (("paired_t_p_seq", "Macro_SeqAUC_t"), ("wilcoxon_p_seq", "Macro_SeqAUC_Wilcoxon"), ("paired_t_p_q50", "Macro_Q50_t")):
            fam_rows = []
            for _, r in df.iterrows():
                if r["method"] in ("LIBRA_v11", "LIBRA_v105"):
                    continue
                if np.isnan(r[metric_col]):
                    continue
                fam_rows.append({
                    "source": exp_tag,
                    "comparison": f"LIBRA_v11 vs {r['method']}",
                    "endpoint": m_label,
                    "raw_p": float(r[metric_col]),
                })
            out_rows.extend(_apply_holm_family(fam_rows, f"{fam_prefix}_{m_label}"))

    # Family 3: Tri-Cohort Clinical B=1.00 End-to-End (Exp 106)
    e106_csv = EXPS / "106_libra_tricohort_nmi" / "ENSEMBLE_B100_SUMMARY.csv"
    if e106_csv.exists():
        df6 = pd.read_csv(e106_csv)
        fam_pat, fam_hosp = [], []
        for _, r in df6.iterrows():
            if r["method"] == "LIBRA":
                continue
            fam_pat.append({"source": "Exp106", "comparison": f"{r['task']}: LIBRA vs {r['method']}", "endpoint": "pat_auroc_boot_p", "raw_p": float(r["pat_auroc_boot_p"])})
            fam_pat.append({"source": "Exp106", "comparison": f"{r['task']}: LIBRA vs {r['method']}", "endpoint": "pat_auprc_boot_p", "raw_p": float(r["pat_auprc_boot_p"])})
            if not np.isnan(r.get("hosp_auroc_boot_p", np.nan)):
                fam_hosp.append({"source": "Exp106", "comparison": f"{r['task']}: LIBRA vs {r['method']}", "endpoint": "hosp_auroc_boot_p", "raw_p": float(r["hosp_auroc_boot_p"])})
        out_rows.extend(_apply_holm_family(fam_pat, "Clinical_Exp106_PatientBoot"))
        out_rows.extend(_apply_holm_family(fam_hosp, "Clinical_Exp106_eICU_HospBoot"))

    # Family 4: SameStrong Clinical Decoupled (Exp 107 + Exp 110 Part A)
    e107_ss = EXPS / "107_libra_clinical_decoupling_and_transfer" / "SAME_STRONG_ENSEMBLE_B100.csv"
    if e107_ss.exists():
        df7 = pd.read_csv(e107_ss)
        fam7 = []
        for _, r in df7.iterrows():
            if r["method"] == "LIBRA_Policy_SameStrong":
                continue
            fam7.append({"source": "Exp107", "comparison": f"{r['task']}: LIBRA_Pol vs {r['method']}", "endpoint": "pat_auroc_boot_p", "raw_p": float(r["pat_auroc_boot_p"])})
            fam7.append({"source": "Exp107", "comparison": f"{r['task']}: LIBRA_Pol vs {r['method']}", "endpoint": "pat_auprc_boot_p", "raw_p": float(r["pat_auprc_boot_p"])})
        out_rows.extend(_apply_holm_family(fam7, "Clinical_Exp107_SameStrong"))

    e110_a = EXPS / "110_libra_policy_forensics_and_transfer_ablation" / "PART_A_POLICY_FORENSICS_ENSEMBLE.csv"
    if e110_a.exists():
        df10a = pd.read_csv(e110_a)
        fam10a = []
        for _, r in df10a.iterrows():
            if r["method"] != "LIBRA_OnPolicy_Deconf_SameStrong" and not np.isnan(r.get("vs_onpol_pat_auroc_boot_p", np.nan)):
                fam10a.append({"source": "Exp110_PartA", "comparison": f"{r['task']}: OnPolicy vs {r['method']}", "endpoint": "pat_auroc_boot_p", "raw_p": float(r["vs_onpol_pat_auroc_boot_p"])})
            if r["method"] != "LIBRA_Deconf_SameStrong" and not np.isnan(r.get("vs_deconf_pat_auroc_boot_p", np.nan)):
                fam10a.append({"source": "Exp110_PartA", "comparison": f"{r['task']}: Deconf vs {r['method']}", "endpoint": "pat_auroc_boot_p", "raw_p": float(r["vs_deconf_pat_auroc_boot_p"])})
        out_rows.extend(_apply_holm_family(fam10a, "Clinical_Exp110_PartA_Forensics"))

    # Family 5: Cross-System Zero-Shot Transfer (Exp 107 + Exp 110 Part B)
    e107_tr = EXPS / "107_libra_clinical_decoupling_and_transfer" / "ZERO_SHOT_TRANSFER_ENSEMBLE.csv"
    if e107_tr.exists():
        df7t = pd.read_csv(e107_tr)
        fam7t = []
        for _, r in df7t.iterrows():
            if r["method"] == "LIBRA":
                continue
            fam7t.append({"source": "Exp107_Transfer", "comparison": f"{r['direction']}: LIBRA vs {r['method']}", "endpoint": "pat_auroc_boot_p", "raw_p": float(r["pat_auroc_boot_p"])})
        out_rows.extend(_apply_holm_family(fam7t, "Transfer_Exp107_B100"))

    e110_std = EXPS / "110_libra_policy_forensics_and_transfer_ablation" / "PART_B_TRANSFER_STD_ABLATION_SUMMARY.csv"
    if e110_std.exists():
        df10s = pd.read_csv(e110_std)
        fam10s = []
        for _, r in df10s.iterrows():
            if not np.isnan(r["paired_p_std_auroc"]):
                fam10s.append({"source": "Exp110_StdAbl", "comparison": f"{r['direction']} {r['method']}: UnlabTgtStd vs RawStd", "endpoint": "paired_p_auroc", "raw_p": float(r["paired_p_std_auroc"])})
        out_rows.extend(_apply_holm_family(fam10s, "Transfer_Exp110_StdAblation"))

    # Family 6: Causal MNAR Intervention (Exp 108 + Exp 110 Part C)
    e108_s = EXPS / "108_libra_mnar_causal_intervention" / "SYNTH_MNAR_SUMMARY.csv"
    e108_p = EXPS / "108_libra_mnar_causal_intervention" / "PHYSIONET_SEMISYNTH_SUMMARY.csv"
    fam108 = []
    if e108_s.exists():
        for _, r in pd.read_csv(e108_s).iterrows():
            if float(r["alpha"]) >= 2.0 and r["method"] != "LIBRA_Deconfounded":
                fam108.append({"source": "Exp108_Synth", "comparison": f"alpha={r['alpha']}: Deconf vs {r['method']}", "endpoint": "worldB_kfinal_p", "raw_p": float(r["deconf_gain_k_final_p"])})
                fam108.append({"source": "Exp108_Synth", "comparison": f"alpha={r['alpha']}: Deconf vs {r['method']}", "endpoint": "worldB_q50_p", "raw_p": float(r["deconf_gain_q50_p"])})
    if e108_p.exists():
        for _, r in pd.read_csv(e108_p).iterrows():
            if r["method"] != "LIBRA_Deconfounded":
                fam108.append({"source": "Exp108_Physio", "comparison": f"PhysioNet: Deconf vs {r['method']}", "endpoint": "worldB_seq_p", "raw_p": float(r["deconf_gain_seq_p"])})
                fam108.append({"source": "Exp108_Physio", "comparison": f"PhysioNet: Deconf vs {r['method']}", "endpoint": "worldB_q50_p", "raw_p": float(r["deconf_gain_q50_p"])})
    out_rows.extend(_apply_holm_family(fam108, "MNAR_Exp108_CausalInterventions"))

    e110_c = EXPS / "110_libra_policy_forensics_and_transfer_ablation" / "PART_C_MNAR_FORENSICS_SUMMARY.csv"
    if e110_c.exists():
        fam110c = []
        for _, r in pd.read_csv(e110_c).iterrows():
            if r["benchmark"] != "physionet_semisynth" and float(r["alpha"]) < 2.0:
                continue
            if r["method"] != "LIBRA_Deconf_SameStrong" and not np.isnan(r.get("paired_p_worldB_kfinal_vs_deconf", np.nan)):
                fam110c.append({"source": "Exp110_PartC", "comparison": f"{r['benchmark']} a={r['alpha']}: Deconf vs {r['method']}", "endpoint": "worldB_kfinal_p", "raw_p": float(r["paired_p_worldB_kfinal_vs_deconf"])})
        out_rows.extend(_apply_holm_family(fam110c, "MNAR_Exp110_SameStrong"))

    # Family 7: Clinical GBDT vs StrongPred_LIBRA_B100 (Exp 112)
    e112_ens = HERE / "CLINICAL_SAFETY_AND_CALIBRATION_ENSEMBLE.csv"
    if e112_ens.exists():
        fam112 = []
        for _, r in pd.read_csv(e112_ens).iterrows():
            if not np.isnan(r.get("vs_libra_pat_auroc_boot_p", np.nan)):
                fam112.append({"source": "Exp112_SafetyGBDT", "comparison": f"{r['task']}: StrongPred_LIBRA_B100 vs {r['model']}", "endpoint": "pat_auroc_boot_p", "raw_p": float(r["vs_libra_pat_auroc_boot_p"])})
        out_rows.extend(_apply_holm_family(fam112, "Clinical_Exp112_GBDT_And_Safety"))

    df_out = pd.DataFrame(out_rows)
    df_out.to_csv(HERE / "GLOBAL_MULTIPLICITY_HOLM_SUMMARY.csv", index=False)
    print(f"[Multiplicity112] Exported {len(df_out)} hypothesis tests across {df_out['family'].nunique()} families.", flush=True)


if __name__ == "__main__":
    main()
