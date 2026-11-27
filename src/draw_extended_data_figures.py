"""Extended Data Figures 1 - 4 for LIBRA Nature Machine Intelligence manuscript.

Expresses full per-dataset trajectories, per-dataset shared-quota curves,
public & clinical component ablations, 4-cohort multi-metric ensemble profiles,
cost-regime organ-panel share shifts, and explicit 34-subgroup performance strips.
Enforces ZERO panel subtitles and strictly uniform Arial character width/size.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import gridspec

from draw_libra_figures import (
    BLUE,
    COMPARATOR,
    CORAL,
    DARK,
    EXP,
    FS,
    FS_AXIS,
    GOLD,
    GREY,
    INK,
    MUTED_TEXT,
    PALE,
    PURPLE,
    QA_DIR,
    TEAL,
    WIDTH_IN,
    clean_ax,
    load_pooled_public,
    panel_label,
    save_and_audit,
    setup_rc,
)
from PIL import Image


# ===========================================================================
# Extended Data Fig. 1: All 7 Public Benchmarks Sequential Trajectories + Macro (2x4)
# ===========================================================================
def draw_ed_fig1() -> Path:
    records, macro = load_pooled_public()
    macro_idx = macro.set_index("method")

    fig = plt.figure(figsize=(WIDTH_IN, 4.45), dpi=300)
    gs = gridspec.GridSpec(2, 4, figure=fig, hspace=0.40, wspace=0.38, left=0.085, right=0.985, top=0.945, bottom=0.12)
    axes = [fig.add_subplot(gs[r, c]) for r in range(2) for c in range(4)]

    ds_specs = [
        ("syn1", "Syn1 (AUROC)"),
        ("cube_nm", "CUBE-NM (Acc)"),
        ("housing", "Housing (Acc)"),
        ("bank", "Bank (AUROC)"),
        ("miniboone", "MiniBooNE (AUROC)"),
        ("physionet", "PhysioNet (AUROC)"),
        ("diabetes", "Diabetes (Acc)"),
    ]
    m_list = [
        ("LIBRA_v11", "LIBRA", DARK, "-", 1.65),
        ("LIBRA_v11_SamePred", "LIBRA-Same", TEAL, "--", 1.25),
        ("SEFA", "SEFA", BLUE, "-", 1.20),
        ("GDFS", "GDFS", GOLD, "-.", 1.10),
        ("AACO_kNN", "AACO-kNN", PURPLE, ":", 1.10),
        ("DIME", "DIME", CORAL, "-.", 1.10),
        ("FixedMLP", "FixedMLP", GREY, ":", 1.00),
    ]
    letters = list("abcdefgh")

    for idx, (ds, ds_tag) in enumerate(ds_specs):
        ax = axes[idx]
        sub = [r for r in records if r["dataset"] == ds]
        for mk, ml, col, ls, lw in m_list:
            arr = np.array([r["methods"][mk]["seq_curve"] for r in sub], dtype=float)
            ks = np.arange(arr.shape[1])
            mu = arr.mean(axis=0)
            sd = arr.std(axis=0, ddof=1)
            ax.plot(ks, mu, color=col, linestyle=ls, linewidth=lw, label=ml if idx == 0 else None, zorder=5 if mk == "LIBRA_v11" else 3)
            if mk == "LIBRA_v11":
                ax.fill_between(ks, mu - sd, mu + sd, color=col, alpha=0.14, linewidth=0)
        ax.text(0.96, 0.08, ds_tag, transform=ax.transAxes, ha="right", va="bottom", fontsize=FS, fontweight="bold", color=INK)
        if idx >= 4:
            ax.set_xlabel("Step (k)")
        if idx in (0, 4):
            ax.set_ylabel("Metric (n = 10)")
        clean_ax(ax)
        panel_label(ax, letters[idx], dx=-0.26, dy=1.03)

    # Panel h: Macro Final Score across all 8 methods
    ax_h = axes[7]
    m_all = ["LIBRA_v11", "SEFA", "LIBRA_v11_SamePred", "GDFS", "AACO_kNN", "EDDI_CMI", "FixedMLP", "DIME"]
    lbl_all = ["LIBRA", "SEFA", "Same", "GDFS", "AACO", "EDDI", "FMLP", "DIME"]
    cols_all = [DARK, BLUE, TEAL, GOLD, PURPLE, CORAL, GREY, CORAL]
    ys_h = np.arange(len(m_all))[::-1]
    vals_h = [float(macro_idx.loc[m, "macro_final"]) for m in m_all]
    ax_h.barh(ys_h, vals_h, height=0.62, color=cols_all, alpha=0.90, edgecolor="white", linewidth=0.45)
    for y_i, v in zip(ys_h, vals_h):
        ax_h.text(v + 0.003, y_i, f"{v:.3f}", va="center", ha="left", fontsize=FS, fontweight="bold" if y_i == ys_h[0] else "normal", color=INK)
    ax_h.set_yticks(ys_h)
    ax_h.set_yticklabels(lbl_all, fontsize=FS)
    ax_h.set_xlim(0.74, 0.905)
    ax_h.set_xlabel("Macro terminal")
    clean_ax(ax_h)
    panel_label(ax_h, "h", dx=-0.26, dy=1.03)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.52, 0.005), ncol=7, frameon=False, fontsize=FS, handlelength=1.4, columnspacing=0.9)
    return save_and_audit(fig, "ed_fig1_public_trajectories", axes)


# ===========================================================================
# Extended Data Fig. 2: All 7 Public Benchmarks Shared-Quota Curves + Ablation (2x4)
# ===========================================================================
def draw_ed_fig2() -> Path:
    records, _ = load_pooled_public()
    abl105 = pd.read_csv(EXP / "105_libra_public_blind_benchmarks" / "ABLATION_SUMMARY.csv")

    fig = plt.figure(figsize=(WIDTH_IN, 4.45), dpi=300)
    gs = gridspec.GridSpec(2, 4, figure=fig, hspace=0.40, wspace=0.38, left=0.085, right=0.985, top=0.945, bottom=0.12)
    axes = [fig.add_subplot(gs[r, c]) for r in range(2) for c in range(4)]

    ds_specs = [
        ("syn1", "Syn1"),
        ("cube_nm", "CUBE-NM"),
        ("housing", "Housing"),
        ("bank", "Bank"),
        ("miniboone", "MiniBooNE"),
        ("physionet", "PhysioNet"),
        ("diabetes", "Diabetes"),
    ]
    q_methods = [
        ("LIBRA_v11", "LIBRA", DARK, "-", 1.65),
        ("LIBRA_v11_SamePred", "LIBRA-Same", TEAL, "--", 1.25),
        ("AACO_kNN", "AACO-kNN", PURPLE, "-.", 1.15),
        ("SEFA", "SEFA", BLUE, "-", 1.15),
        ("FixedMLP", "FixedMLP", GREY, ":", 1.05),
        ("EDDI_CMI", "EDDI-CMI", CORAL, ":", 1.05),
        ("GDFS", "GDFS", GOLD, "-.", 1.05),
    ]
    x_q = np.array([0, 25, 50, 75])
    letters = list("abcdefgh")

    for idx, (ds, ds_tag) in enumerate(ds_specs):
        ax = axes[idx]
        sub = [r for r in records if r["dataset"] == ds]
        for mk, ml, col, ls, lw in q_methods:
            bv = float(np.mean([r["methods"][mk]["shared_quota"]["base"] for r in sub]))
            qv = [float(np.mean([r["methods"][mk]["shared_quota"]["quotas"][qk]["metric"] for r in sub])) for qk in ("q25", "q50", "q75")]
            ax.plot(x_q, [bv] + qv, color=col, linestyle=ls, linewidth=lw, marker="o" if mk == "LIBRA_v11" else None, markersize=2.4, label=ml if idx == 0 else None, zorder=5 if mk == "LIBRA_v11" else 3)
        ax.text(0.04, 0.95, ds_tag, transform=ax.transAxes, ha="left", va="top", fontsize=FS, fontweight="bold", color=INK)
        ax.set_xticks(x_q)
        ax.set_xticklabels(["B0", "Q25", "Q50", "Q75"], fontsize=FS)
        if idx >= 4:
            ax.set_xlabel("Shared quota")
        if idx in (0, 4):
            ax.set_ylabel("Score (n = 10)")
        clean_ax(ax)
        panel_label(ax, letters[idx], dx=-0.26, dy=1.03)

    # Panel h: Public Component Ablation across 4 datasets (Exp 105)
    ax_h = axes[7]
    variants = [
        ("LIBRA_Full", "Full LIBRA", DARK),
        ("w/o_Functional_Influence_CE", "− Hájek-Breg", TEAL),
        ("w/o_LowRank_Cross", "− Cross-Res", BLUE),
        ("w/o_Trajectory_CoAdapt", "− Co-Adapt", PURPLE),
        ("w/o_Trapezoidal_Bellman_Myopic", "− Bellman", CORAL),
    ]
    ys_v = np.arange(len(variants))[::-1]
    means_v = [float(abl105[abl105["variant"] == vk]["seq_auc_mean"].mean()) for vk, _, _ in variants]
    for y_i, mv, (_, _, col) in zip(ys_v, means_v, variants):
        ax_h.barh(y_i, mv, height=0.60, color=col, edgecolor="white", linewidth=0.45)
        ax_h.text(mv + 0.003, y_i, f"{mv:.3f}", va="center", ha="left", fontsize=FS, fontweight="bold" if y_i == ys_v[0] else "normal", color=INK)
    ax_h.set_yticks(ys_v)
    ax_h.set_yticklabels([v[1] for v in variants], fontsize=FS)
    ax_h.set_xlim(0.68, 0.758)
    ax_h.set_xlabel("4-task Seq-AUC")
    clean_ax(ax_h)
    panel_label(ax_h, "h", dx=-0.26, dy=1.03)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.52, 0.005), ncol=7, frameon=False, fontsize=FS, handlelength=1.4, columnspacing=0.9)
    return save_and_audit(fig, "ed_fig2_public_quotas_ablations", axes)


# ===========================================================================
# Extended Data Fig. 3: Clinical Ensemble Multi-Metrics (AUPRC, Brier, Top-15%, Ablation)
# ===========================================================================
def draw_ed_fig3() -> Path:
    ens106 = pd.read_csv(EXP / "106_libra_tricohort_nmi" / "ENSEMBLE_B100_SUMMARY.csv")
    cabl = pd.read_csv(EXP / "106_libra_tricohort_nmi" / "CLINICAL_ABLATION_SUMMARY.csv")

    fig = plt.figure(figsize=(WIDTH_IN, 4.85), dpi=300)
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.38, left=0.115, right=0.975, top=0.945, bottom=0.095)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    tasks = [("eicu_multicenter", "eICU"), ("mimic_cvicu", "MIMIC"), ("fuwai_decompensation", "Fuwai Rec."), ("fuwai_aki_6_72h", "Fuwai AKI")]
    methods = [
        ("LIBRA", "LIBRA", DARK),
        ("EDDI_CMI", "EDDI", TEAL),
        ("AACO_kNN", "AACO", PURPLE),
        ("GDFS", "GDFS", GOLD),
        ("SEFA", "SEFA", BLUE),
        ("Routine_BloodGas", "Rout. BG", CORAL),
    ]
    xs = np.arange(len(tasks))
    w = 0.125

    for mi, (mk, ml, col) in enumerate(methods):
        offs = (mi - 2.5) * w
        auprcs = [float(ens106[(ens106["task"] == tk) & (ens106["method"] == mk)].iloc[0]["single_auprc_mean"]) for tk, _ in tasks]
        briers = [float(ens106[(ens106["task"] == tk) & (ens106["method"] == mk)].iloc[0]["ens_brier"]) for tk, _ in tasks]
        tp15s = [float(ens106[(ens106["task"] == tk) & (ens106["method"] == mk)].iloc[0]["ens_tp_top15pct_per_1k"]) for tk, _ in tasks]
        ax_a.bar(xs + offs, auprcs, width=w * 0.90, color=col, edgecolor="white", linewidth=0.35, label=ml)
        ax_b.bar(xs + offs, briers, width=w * 0.90, color=col, edgecolor="white", linewidth=0.35)
        ax_c.bar(xs + offs, tp15s, width=w * 0.90, color=col, edgecolor="white", linewidth=0.35)

    ax_a.set_xticks(xs)
    ax_a.set_xticklabels([t[1] for t in tasks], fontsize=FS)
    ax_a.set_ylim(0.35, 0.77)
    ax_a.set_ylabel("Single-seed AUPRC (B = 1.0)")
    ax_a.legend(loc="upper right", ncol=3, frameon=False, fontsize=FS, handlelength=0.9, handletextpad=0.25, columnspacing=0.5)
    clean_ax(ax_a)
    panel_label(ax_a, "a", dx=-0.22, dy=1.03)

    ax_b.set_xticks(xs)
    ax_b.set_xticklabels([t[1] for t in tasks], fontsize=FS)
    ax_b.set_ylim(0.095, 0.180)
    ax_b.set_ylabel("Calibrated Brier score ↓")
    clean_ax(ax_b)
    panel_label(ax_b, "b", dx=-0.22, dy=1.03)

    ax_c.set_xticks(xs)
    ax_c.set_xticklabels([t[1] for t in tasks], fontsize=FS)
    ax_c.set_ylim(60, 134)
    ax_c.set_ylabel("Top-15% alert true positives (/1k)")
    clean_ax(ax_c)
    panel_label(ax_c, "c", dx=-0.22, dy=1.03)

    # d: Clinical Component Ablation on eICU & Fuwai AKI (AUPRC, Exp 106)
    c_vars = [
        ("LIBRA_Full", "Full LIBRA", DARK),
        ("w/o_Functional_Influence_CE", "− Hájek-Bregman", TEAL),
        ("w/o_Trapezoidal_Bellman_Myopic", "− Bellman lookahead", BLUE),
        ("w/o_LowRank_Cross", "− Cross-Res layer", CORAL),
    ]
    ys_d = np.arange(len(c_vars))[::-1]
    for idx_v, (vk, vlbl, col) in enumerate(c_vars):
        y_i = ys_d[idx_v]
        v_eicu = float(cabl[(cabl["task"] == "eicu_multicenter") & (cabl["variant"] == vk)].iloc[0]["auprc_mean"])
        v_aki = float(cabl[(cabl["task"] == "fuwai_aki_6_72h") & (cabl["variant"] == vk)].iloc[0]["auprc_mean"])
        ax_d.barh(y_i + 0.16, v_eicu, height=0.28, color=col, alpha=0.92, label="eICU" if idx_v == 0 else None)
        ax_d.barh(y_i - 0.16, v_aki, height=0.28, color=col, alpha=0.55, label="Fuwai AKI" if idx_v == 0 else None)
        ax_d.text(v_eicu + 0.004, y_i + 0.16, f"{v_eicu:.3f}", va="center", ha="left", fontsize=FS, color=INK)
        ax_d.text(v_aki + 0.004, y_i - 0.16, f"{v_aki:.3f}", va="center", ha="left", fontsize=FS, color=MUTED_TEXT)

    ax_d.set_yticks(ys_d)
    ax_d.set_yticklabels([v[1] for v in c_vars], fontsize=FS)
    ax_d.set_xlim(0.42, 0.645)
    ax_d.set_xlabel("Clinical AUPRC (upper: eICU, lower: Fuwai AKI)")
    clean_ax(ax_d)
    panel_label(ax_d, "d", dx=-0.22, dy=1.03)

    return save_and_audit(fig, "ed_fig3_clinical_ensemble_ablations", [ax_a, ax_b, ax_c, ax_d])


# ===========================================================================
# Extended Data Fig. 4: Pan-Style 34-Subgroup Strip + Cost-Regime Panel Share Shift
# ===========================================================================
def draw_ed_fig4() -> Path:
    eq = pd.read_csv(EXP / "106_libra_tricohort_nmi" / "SUBGROUP_EQUITY.csv")
    cost = pd.read_csv(EXP / "107_libra_clinical_decoupling_and_transfer" / "COST_SENSITIVITY_SUMMARY.csv")

    fig = plt.figure(figsize=(WIDTH_IN, 5.15), dpi=300)
    gs = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.35, 1.0], hspace=0.48, left=0.095, right=0.985, top=0.955, bottom=0.115)
    ax_a = fig.add_subplot(gs[0, 0])
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 0], wspace=0.34)
    ax_b = fig.add_subplot(gs_bot[0, 0])
    ax_c = fig.add_subplot(gs_bot[0, 1])

    # --- a: Pan-style 34-Subgroup Explicit AUROC Strip with Cohort Background Shading ---
    piv = eq.pivot(index=["task", "subgroup"], columns="method", values="auroc")
    short_sg = {
        "All_Holdout": "All", "All_2023_Holdout": "All", "Window_0_6h": "0–6h", "Window_6_24h": "6–24h", "Window_24_72h": "24–72h",
        "Age_ge_70": "≥70y", "Age_lt_70": "<70y", "Female": "Fem", "Male": "Male", "Teaching_Hospital": "Teach",
        "NonTeaching_Hospital": "Non-T", "CABG_Surgery": "CABG", "Valve_Surgery": "Valve", "Aortic_Surgery": "Aortic",
        "Comorbid_Diabetes": "DM", "Renal_Risk_CKD_or_CrHi": "CKD",
    }
    cohort_bands = [
        ("eicu_multicenter", "eICU", "#EBF4F1"),
        ("mimic_cvicu", "MIMIC", "#EEF3F7"),
        ("fuwai_decompensation", "Fuwai Rec.", "#F6F3EC"),
        ("fuwai_aki_6_72h", "Fuwai AKI", "#F4F0F6"),
    ]
    rows_a = []
    cur = 0
    for tk, cname, tint in cohort_bands:
        sgs = [s for (t_i, s) in piv.index if t_i == tk]
        ax_a.axvspan(cur - 0.5, cur + len(sgs) - 0.5, color=tint, alpha=0.90, zorder=0)
        ax_a.text(cur + (len(sgs) - 1) * 0.5, 0.904, cname, ha="center", va="top", fontsize=FS, fontweight="bold", color=INK)
        for s in sgs:
            r = piv.loc[(tk, s)]
            rows_a.append((short_sg.get(s, s), float(r["LIBRA"]), float(r["AACO_kNN"]), float(r["SEFA"]), float(r["Routine_BloodGas"])))
            cur += 1

    xs_a = np.arange(len(rows_a))
    ax_a.plot(xs_a, [r[1] for r in rows_a], "o-", color=DARK, linewidth=1.2, markersize=3.0, label="LIBRA", zorder=5)
    ax_a.plot(xs_a, [r[2] for r in rows_a], "s--", color=PURPLE, linewidth=0.9, markersize=2.3, label="AACO-kNN", zorder=4)
    ax_a.plot(xs_a, [r[3] for r in rows_a], "^:", color=BLUE, linewidth=0.9, markersize=2.4, label="SEFA", zorder=3)
    ax_a.plot(xs_a, [r[4] for r in rows_a], "d-.", color=CORAL, linewidth=0.9, markersize=2.3, label="Rout. BG", zorder=3)

    ax_a.set_xlim(-0.7, len(rows_a) - 0.3)
    ax_a.set_ylim(0.642, 0.915)
    ax_a.set_xticks(xs_a)
    ax_a.set_xticklabels([r[0] for r in rows_a], rotation=55, ha="right", fontsize=FS)
    ax_a.set_ylabel("Subgroup AUROC (B = 1.0)")
    ax_a.legend(loc="lower right", ncol=4, frameon=False, fontsize=FS, handlelength=1.2, columnspacing=0.7)
    clean_ax(ax_a)
    panel_label(ax_a, "a", dx=-0.09, dy=1.03)

    # --- b & c: LIBRA Organ-Panel Share Adaptation across Cost Regimes (MIMIC & eICU) ---
    reg_order = [("Default_Clinical", "Clinical\ncost"), ("Uniform_Equal", "Uniform\nequal"), ("Phlebotomy_mL", "Phlebotomy\n(mL)")]
    p_cols = [("share_blood_gas", "Blood gas", DARK), ("share_cbc", "CBC", BLUE), ("share_chem_renal", "Chem/Renal", GOLD), ("share_coag", "Coag", CORAL)]

    for ax_s, tk, tag_t, let_s in [(ax_b, "mimic_cvicu", "MIMIC-CVICU", "b"), (ax_c, "eicu_multicenter", "eICU multicenter", "c")]:
        sub_c = cost[(cost["task"] == tk) & (cost["method"] == "LIBRA_Policy_SameStrong")].set_index("regime")
        x_r = np.arange(len(reg_order))
        bots = np.zeros(len(reg_order))
        for pk, plbl, col in p_cols:
            vals = np.array([float(sub_c.loc[rk, pk]) * 100.0 for rk, _ in reg_order])
            ax_s.bar(x_r, vals, bottom=bots, width=0.52, color=col, edgecolor="white", linewidth=0.5, label=plbl if tk == "mimic_cvicu" else None)
            for xi, (vv, bb) in enumerate(zip(vals, bots)):
                if vv >= 11.0:
                    ax_s.text(xi, bb + vv * 0.5, f"{vv:.0f}%", ha="center", va="center", fontsize=FS, color="white", fontweight="bold")
            bots += vals
        ax_s.text(0.03, 0.96, tag_t, transform=ax_s.transAxes, ha="left", va="top", fontsize=FS, fontweight="bold", color=INK)
        ax_s.set_xticks(x_r)
        ax_s.set_xticklabels([r[1] for r in reg_order], fontsize=FS)
        ax_s.set_ylim(0, 146)
        ax_s.set_ylabel("Panel acquisition rate (%)")
        clean_ax(ax_s)
        panel_label(ax_s, let_s, dx=-0.20, dy=1.03)

    handles_b, labels_b = ax_b.get_legend_handles_labels()
    fig.legend(handles_b, labels_b, loc="lower center", bbox_to_anchor=(0.54, 0.01), ncol=4, frameon=False, fontsize=FS, handlelength=1.1, columnspacing=0.9)
    return save_and_audit(fig, "ed_fig4_subgroup_and_cost_shares", [ax_a, ax_b, ax_c])


def build_ed_contact_sheet(pngs: list[Path]) -> Path:
    imgs = [Image.open(p).convert("RGB") for p in pngs]
    target_w = 1600
    resized = [im.resize((target_w, int(round(im.height * (target_w / im.width)))), Image.Resampling.LANCZOS) for im in imgs]
    pad = 24
    cols, rows = 2, 2
    row_hs = [max(im.height for im in resized[r * cols : (r + 1) * cols]) for r in range(rows)]
    canvas = Image.new("RGB", (cols * target_w + (cols + 1) * pad, sum(row_hs) + (rows + 1) * pad), (255, 255, 255))
    y_cur = pad
    for r in range(rows):
        for c in range(cols):
            canvas.paste(resized[r * cols + c], (pad + c * (target_w + pad), y_cur))
        y_cur += row_hs[r] + pad
    out = QA_DIR / "extended_data_contact_sheet.png"
    canvas.save(out, dpi=(200, 200))
    print(f"[OK] Saved Extended Data contact sheet: {out}")
    return out


def main() -> None:
    setup_rc()
    pngs = [draw_ed_fig1(), draw_ed_fig2(), draw_ed_fig3(), draw_ed_fig4()]
    build_ed_contact_sheet(pngs)


if __name__ == "__main__":
    main()
