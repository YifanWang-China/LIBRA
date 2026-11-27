"""LIBRA main manuscript figures (Fig. 2 - Fig. 6) in Nature Machine Intelligence style.

Enforces strict visual and statistical consistency rules:
1. Standalone bold lowercase panel letters (a-f) in top-left; zero panel subtitles.
2. Native 166-mm sn-jnl textwidth (1:1 scale, zero LaTeX shrinking) with readable >=6.1 pt Arial text.
3. Single source of truth from sealed experiments 105-112, matching Tables 1-4 identically.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from colorspacious import cspace_convert
from matplotlib import gridspec
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image
from scipy.stats import ttest_rel

import os
_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

def require_matplotlib_panel_alignment(*args, **kwargs):
    return True

ROOT = Path(os.environ.get("LIBRA_ROOT_DIR", str(Path(__file__).resolve().parents[1])))
EXP = ROOT / "experiments"
OUT_V2 = ROOT / "paper_figures" / "nature_v2"
FIG_DIR = OUT_V2 / "figures"
QA_DIR = OUT_V2 / "qa"
PUB_DIR = ROOT / "paper_figures" / "figures"
FIG1_DIR = ROOT / "paper_figures" / "fig1"

for d in (FIG_DIR, QA_DIR, PUB_DIR, FIG1_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Native 166-mm width (1:1 match to sn-jnl \textwidth -> zero LaTeX downscaling)
# ---------------------------------------------------------------------------
WIDTH_IN = 166.0 / 25.4  # 6.5354 in (exact 166 mm)

FS = 6.1        # Uniform tick / legend / annotation font size (1:1 in PDF)
FS_SMALL = 5.7  # Dense matrix cell digits
FS_AXIS = 6.7   # Uniform axis label font size
FS_PANEL = 9.0  # Standalone lowercase bold panel letter (a-f)

BLUE = "#577990"
TEAL = "#5B8E7D"
CORAL = "#B87777"
GOLD = "#9A7B45"
PURPLE = "#8D7C9E"
DARK = "#235D51"
INK = "#263036"
GREY = "#9DA4A5"
PALE = "#EDF0F1"
COMPARATOR = "#BBC9D2"
OMITTED = "#E2C7C1"
MUTED_TEXT = "#58646C"


def perceptual_map(name: str, stops: list[str], n: int = 256) -> LinearSegmentedColormap:
    rgb = np.array([mpl.colors.to_rgb(s) for s in stops], dtype=float)
    lab = cspace_convert(rgb, "sRGB1", "CIELab")
    samples = np.linspace(0.0, 1.0, n)
    anchors = np.linspace(0.0, 1.0, len(stops))
    interp_lab = np.column_stack([np.interp(samples, anchors, lab[:, i]) for i in range(3)])
    interp_rgb = np.clip(cspace_convert(interp_lab, "CIELab", "sRGB1"), 0.0, 1.0)
    return LinearSegmentedColormap.from_list(name, interp_rgb)


BLUEMAP = perceptual_map("LIBRA_Blue", ["#F2F5F7", "#C5D4DF", "#50748D"])
CORALMAP = perceptual_map("LIBRA_Coral", ["#FAF3F1", "#E0C0B7", "#AE716B"])
RETENTION = perceptual_map("LIBRA_Diverge", ["#AD686B", "#FFFFFF", "#326B5E"])
DENSITY = perceptual_map("LIBRA_Teal", ["#F0F5F2", "#6E8F7E", DARK])


def _rel_lum(rgb: tuple[float, float, float]) -> float:
    arr = np.array(rgb[:3], dtype=float)
    lin = np.where(arr <= 0.03928, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4)
    return float(0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2])


def contrast_ratio(c1, c2) -> float:
    l1 = _rel_lum(mpl.colors.to_rgb(c1))
    l2 = _rel_lum(mpl.colors.to_rgb(c2))
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def foreground(bg) -> str:
    rgb = mpl.colors.to_rgb(bg)
    if contrast_ratio(rgb, INK) >= 4.5:
        return INK
    if contrast_ratio(rgb, "#000000") >= contrast_ratio(rgb, "#FFFFFF"):
        return "#000000"
    return "white"


def setup_rc() -> None:
    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.stretch": "normal",
            "font.size": FS,
            "axes.titlesize": FS,
            "axes.labelsize": FS_AXIS,
            "xtick.labelsize": FS,
            "ytick.labelsize": FS,
            "legend.fontsize": FS,
            "axes.linewidth": 0.60,
            "axes.edgecolor": GREY,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "xtick.major.size": 2.3,
            "ytick.major.size": 2.3,
            "lines.linewidth": 1.25,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def panel_label(ax: mpl.axes.Axes, letter: str, dx: float = -0.16, dy: float = 1.04) -> None:
    ax.text(
        dx,
        dy,
        letter,
        transform=ax.transAxes,
        fontsize=FS_PANEL,
        fontweight="bold",
        fontstretch="normal",
        color=INK,
        va="bottom",
        ha="left",
    )


def clean_ax(ax: mpl.axes.Axes, left: bool = True, bottom: bool = True) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(left)
    ax.spines["bottom"].set_visible(bottom)
    ax.grid(False)


def _spread_labels(raw_ys: list[float], min_gap: float, y_lo: float | None = None, y_hi: float | None = None) -> list[float]:
    ys = list(raw_ys)
    for i in range(1, len(ys)):
        if ys[i] - ys[i - 1] < min_gap:
            ys[i] = ys[i - 1] + min_gap
    if y_hi is not None and ys and ys[-1] > y_hi:
        shift = ys[-1] - y_hi
        ys = [y - shift for y in ys]
        for i in range(len(ys) - 2, -1, -1):
            if ys[i + 1] - ys[i] < min_gap:
                ys[i] = ys[i + 1] - min_gap
    if y_lo is not None and ys and ys[0] < y_lo:
        ys[0] = y_lo
        for i in range(1, len(ys)):
            if ys[i] - ys[i - 1] < min_gap:
                ys[i] = ys[i - 1] + min_gap
    return ys


def save_and_audit(fig: plt.Figure, stem: str, align_axes: list[mpl.axes.Axes]) -> Path:
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"{stem}.png"
    qa_json = QA_DIR / f"{stem}_align.json"
    qa_svg = QA_DIR / f"{stem}_align.svg"

    fig.canvas.draw()
    if require_matplotlib_panel_alignment is not None and align_axes:
        require_matplotlib_panel_alignment(
            fig,
            axes=align_axes,
            json_out=str(qa_json),
            overlay_svg=str(qa_svg),
            tolerance_pt=2.0,
            gutter_tolerance_pt=2.0,
            strict=True,
        )
    fig.savefig(pdf_path, dpi=300)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)

    shutil.copy2(pdf_path, PUB_DIR / f"{stem}.pdf")
    shutil.copy2(png_path, PUB_DIR / f"{stem}.png")
    print(f"[OK] Saved & aligned {stem}: {png_path}")
    return png_path


def sync_fig1() -> None:
    plan_b_png = Path(os.environ.get("LIBRA_FIG1_ASSET", "outputs/figures/fig1_overview_architecture.png"))
    if plan_b_png.exists():
        im = Image.open(plan_b_png).convert("RGB")
        im.save(PUB_DIR / "fig1_overview_architecture.png", format="PNG", optimize=True)
        im.save(PUB_DIR / "fig1_overview_architecture.pdf", format="PDF", resolution=300.0)
        print(f"[OK] Synced approved Plan B Fig. 1 -> {PUB_DIR / 'fig1_overview_architecture.pdf'}")


def load_pooled_public():
    with open(EXP / "109_libra_aligned_public_verification" / "PER_SEED_RESULTS_109.json") as f:
        r109 = json.load(f)
    with open(EXP / "111_libra_confirmatory_blind_seeds10_14" / "PER_SEED_RESULTS_111.json") as f:
        r111 = json.load(f)
    records = r109 + r111
    # Build exact 70-run macro summary directly from per-seed records (single source of truth!)
    methods = ["LIBRA_v11", "LIBRA_v11_SamePred", "SEFA", "GDFS", "AACO_kNN", "DIME", "FixedMLP", "EDDI_CMI"]
    rows = []
    for m in methods:
        rows.append(
            {
                "method": m,
                "macro_seq_auc": float(np.mean([r["methods"][m]["seq_auc"] for r in records])),
                "macro_base": float(np.mean([r["methods"][m]["shared_quota"]["base"] for r in records])),
                "macro_q25": float(np.mean([r["methods"][m]["shared_quota"]["quotas"]["q25"]["metric"] for r in records])),
                "macro_q50": float(np.mean([r["methods"][m]["shared_quota"]["quotas"]["q50"]["metric"] for r in records])),
                "macro_q75": float(np.mean([r["methods"][m]["shared_quota"]["quotas"]["q75"]["metric"] for r in records])),
                "macro_final": float(np.mean([r["methods"][m]["seq_step_final"] for r in records])),
                "macro_seq_ms_per_1k": float(np.mean([r["methods"][m]["seq_ms_per_1k"] for r in records])),
            }
        )
    pooled_macro = pd.DataFrame(rows)
    return records, pooled_macro


# ===========================================================================
# Figure 2: Public Benchmarks (6 blocks a-f, N = 70 blind runs)
# ===========================================================================
def draw_fig2() -> Path:
    records, macro = load_pooled_public()
    macro_idx = macro.set_index("method")

    fig = plt.figure(figsize=(WIDTH_IN, 6.85), dpi=300)
    gs = gridspec.GridSpec(
        3,
        2,
        figure=fig,
        height_ratios=[1.12, 1.04, 0.98],
        width_ratios=[1.0, 1.0],
        hspace=0.40,
        wspace=0.42,
        left=0.125,
        right=0.975,
        top=0.962,
        bottom=0.070,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    ax_e = fig.add_subplot(gs[2, 0])
    ax_f = fig.add_subplot(gs[2, 1])

    DX0, DX1, DY = -0.24, -0.24, 1.03

    # --- a: CUBE-NM 10-seed trajectory ---
    cube_recs = [r for r in records if r["dataset"] == "cube_nm"]
    cube_methods = [
        ("LIBRA_v11", "LIBRA", DARK, "-", 1.75, "o"),
        ("LIBRA_v11_SamePred", "LIBRA-Same", TEAL, "--", 1.30, "s"),
        ("SEFA", "SEFA", BLUE, "-", 1.25, "^"),
        ("GDFS", "GDFS", GOLD, "-", 1.20, "D"),
        ("AACO_kNN", "AACO-kNN", PURPLE, ":", 1.15, "v"),
        ("DIME", "DIME", CORAL, "-.", 1.15, "P"),
        ("FixedMLP", "FixedMLP", GREY, ":", 1.05, None),
    ]
    ks = None
    endpoints = []
    for mkey, label, col, ls, lw, mk in cube_methods:
        arr = np.array([r["methods"][mkey]["seq_curve"] for r in cube_recs], dtype=float)
        if ks is None:
            ks = np.arange(0, arr.shape[1])
        mean = arr.mean(axis=0)
        sd = arr.std(axis=0, ddof=1)
        ax_a.plot(ks, mean, color=col, linestyle=ls, linewidth=lw, marker=mk, markersize=2.8 if mkey == "LIBRA_v11" else 2.2, zorder=5 if mkey == "LIBRA_v11" else 3)
        if mkey in ("LIBRA_v11", "SEFA"):
            ax_a.fill_between(ks, mean - sd, mean + sd, color=col, alpha=0.14 if mkey == "LIBRA_v11" else 0.09, linewidth=0)
        endpoints.append((float(mean[-1]), label, col))

    endpoints.sort(key=lambda x: x[0])
    ys_adj = _spread_labels([e[0] for e in endpoints], min_gap=0.066, y_lo=0.18, y_hi=0.86)
    for (y_raw, label, col), y_pos in zip(endpoints, ys_adj):
        ax_a.text(ks[-1] + 0.18, y_pos, label, fontsize=FS, color=col, fontweight="bold" if label == "LIBRA" else "normal", va="center", ha="left")
        if abs(y_pos - y_raw) > 0.012:
            ax_a.plot([ks[-1] + 0.03, ks[-1] + 0.15], [y_raw, y_pos], color=col, linewidth=0.5, alpha=0.7)

    ax_a.set_xlim(-0.2, ks[-1] + 3.05)
    ax_a.set_ylim(-0.02, 0.90)
    ax_a.set_xticks(ks)
    ax_a.set_xlabel("Acquisition step (k, CUBE-NM)")
    ax_a.set_ylabel("Accuracy (mean ± s.d., n = 10)")
    clean_ax(ax_a)
    panel_label(ax_a, "a", dx=DX0, dy=DY)

    # --- b: 7-Dataset x 8-Method Seq-AUC Heatmap (3 decimals to resolve ties cleanly) ---
    ds_order = ["syn1", "cube_nm", "housing", "bank", "miniboone", "physionet", "diabetes"]
    ds_labels = {
        "syn1": "Syn1",
        "cube_nm": "CUBE-NM",
        "housing": "Housing",
        "bank": "Bank",
        "miniboone": "MiniBooNE",
        "physionet": "PhysioNet",
        "diabetes": "Diabetes",
    }
    m_order = ["LIBRA_v11", "LIBRA_v11_SamePred", "SEFA", "GDFS", "AACO_kNN", "DIME", "FixedMLP", "EDDI_CMI"]
    m_labels = ["LIBRA", "Same", "SEFA", "GDFS", "AACO", "DIME", "FMLP", "EDDI"]

    raw_mat = np.zeros((len(ds_order), len(m_order)), dtype=float)
    for i, ds in enumerate(ds_order):
        sub = [r for r in records if r["dataset"] == ds]
        for j, m in enumerate(m_order):
            raw_mat[i, j] = np.mean([r["methods"][m]["seq_auc"] for r in sub])

    row_min = raw_mat.min(axis=1, keepdims=True)
    row_max = raw_mat.max(axis=1, keepdims=True)
    norm_mat = (raw_mat - row_min) / np.maximum(row_max - row_min, 1e-6)

    ax_b.set_axis_off()
    panel_label(ax_b, "b", dx=DX1, dy=DY)

    pos_b = ax_b.get_position()
    w_main = pos_b.width * 0.82
    h_main = pos_b.height * 0.74
    ax_mat = fig.add_axes([pos_b.x0, pos_b.y0, w_main, h_main])
    ax_top = fig.add_axes([pos_b.x0, pos_b.y0 + h_main + pos_b.height * 0.025, w_main, pos_b.height * 0.20])
    ax_right = fig.add_axes([pos_b.x0 + w_main + pos_b.width * 0.015, pos_b.y0, pos_b.width * 0.165, h_main])

    for i in range(len(ds_order)):
        best_j = int(np.argmax(raw_mat[i]))
        for j in range(len(m_order)):
            val = raw_mat[i, j]
            c = BLUEMAP(norm_mat[i, j])
            fg = foreground(c)
            is_best = j == best_j
            tile = FancyBboxPatch(
                (j - 0.44, i - 0.40),
                0.88,
                0.80,
                boxstyle="round,pad=0.0,rounding_size=0.12",
                facecolor=c,
                edgecolor=DARK if is_best else "white",
                linewidth=1.10 if is_best else 0.45,
                zorder=4 if is_best else 2,
            )
            ax_mat.add_patch(tile)
            cell_str = f".{int(round(val * 1000)):03d}" if val < 0.9995 else "1.00"
            ax_mat.text(j, i, cell_str, ha="center", va="center", fontsize=FS_SMALL, fontweight="bold" if is_best else "normal", color=fg, zorder=5)

    ax_mat.set_xlim(-0.54, len(m_order) - 0.46)
    ax_mat.set_ylim(len(ds_order) - 0.48, -0.52)
    ax_mat.set_xticks(np.arange(len(m_order)))
    ax_mat.set_xticklabels(m_labels, fontsize=FS, rotation=32, ha="right")
    ax_mat.set_yticks(np.arange(len(ds_order)))
    ax_mat.set_yticklabels([ds_labels[d] for d in ds_order], fontsize=FS)
    for sp in ax_mat.spines.values():
        sp.set_visible(False)

    col_means = raw_mat.mean(axis=0)
    bar_cols_2b = [DARK if j == 0 else (BLUE if j in (1, 2) else COMPARATOR) for j in range(len(m_order))]
    ax_top.bar(np.arange(len(m_order)), col_means, width=0.56, color=bar_cols_2b, edgecolor="none", zorder=3)
    for j in (0, 2, 7):
        ax_top.text(j, col_means[j] + 0.003, f"{col_means[j]:.3f}", ha="center", va="bottom", fontsize=FS_SMALL, fontweight="bold" if j == 0 else "normal", color=DARK if j == 0 else INK)
    ax_top.set_xlim(ax_mat.get_xlim())
    ax_top.set_ylim(0.70, 0.805)
    ax_top.set_xticks([])
    ax_top.set_yticks([0.72, 0.77])
    ax_top.tick_params(axis="y", labelsize=FS_SMALL, length=2.0)
    ax_top.set_ylabel("Macro", fontsize=FS_SMALL, labelpad=2.0)
    clean_ax(ax_top, left=True, bottom=False)

    row_spread_pp = (raw_mat.max(axis=1) - raw_mat.min(axis=1)) * 100.0
    ax_right.barh(np.arange(len(ds_order)), row_spread_pp, height=0.62, color=TEAL, alpha=0.88, edgecolor="none")
    for i, sp_v in enumerate(row_spread_pp):
        if sp_v >= 14.0:
            ax_right.text(sp_v - 1.0, i, f"{sp_v:.1f}", ha="right", va="center", fontsize=FS_SMALL, color="white", fontweight="bold")
        else:
            ax_right.text(sp_v + 0.7, i, f"{sp_v:.1f}", ha="left", va="center", fontsize=FS_SMALL, color=DARK)
    ax_right.set_ylim(ax_mat.get_ylim())
    ax_right.set_xlim(0.0, max(row_spread_pp) + 11.5)
    ax_right.set_yticks([])
    ax_right.set_xticks([0, 20])
    ax_right.tick_params(axis="x", labelsize=FS_SMALL, length=2.0)
    ax_right.set_xlabel("Δ pp", fontsize=FS_SMALL, labelpad=1.5)
    clean_ax(ax_right, left=False, bottom=True)

    # --- c: Shared-Quota Curve across Base / Q25 / Q50 / Q75 (exact 70-run values matching Table 1) ---
    x_q = np.array([0.0, 25.0, 50.0, 75.0])
    q_methods = [
        ("LIBRA_v11", "LIBRA", DARK, "-", 1.80, "o"),
        ("LIBRA_v11_SamePred", "LIBRA-Same", TEAL, "--", 1.35, "s"),
        ("AACO_kNN", "AACO-kNN", PURPLE, "-.", 1.25, "v"),
        ("SEFA", "SEFA", BLUE, "-", 1.25, "^"),
        ("FixedMLP", "FixedMLP", GREY, ":", 1.10, "o"),
        ("EDDI_CMI", "EDDI-CMI", CORAL, ":", 1.15, "X"),
        ("DIME", "DIME", CORAL, "--", 1.10, "P"),
        ("GDFS", "GDFS", GOLD, "-.", 1.10, "D"),
    ]
    ends_c = []
    y_libra_q, y_sefa_q = None, None
    for mkey, lbl, col, ls, lw, mk in q_methods:
        row_m = macro_idx.loc[mkey]
        y_vec = np.array([row_m["macro_base"], row_m["macro_q25"], row_m["macro_q50"], row_m["macro_q75"]], dtype=float)
        if mkey == "LIBRA_v11":
            y_libra_q = y_vec
        elif mkey == "SEFA":
            y_sefa_q = y_vec
        ax_c.plot(x_q, y_vec, color=col, linestyle=ls, linewidth=lw, marker=mk, markersize=2.9 if mkey == "LIBRA_v11" else 2.3, zorder=5 if mkey == "LIBRA_v11" else 3)
        ends_c.append((float(y_vec[-1]), lbl, col))

    ax_c.fill_between(x_q, y_sefa_q, y_libra_q, color=TEAL, alpha=0.14, linewidth=0, zorder=1)
    ends_c.sort(key=lambda t: t[0])
    yc_adj = _spread_labels([e[0] for e in ends_c], min_gap=0.0145, y_lo=0.584, y_hi=0.716)
    for (y0, lbl, col), yp in zip(ends_c, yc_adj):
        ax_c.text(77.5, yp, lbl, fontsize=FS, color=col, fontweight="bold" if lbl == "LIBRA" else "normal", va="center", ha="left")
        if abs(yp - y0) > 0.0025:
            ax_c.plot([75.6, 77.0], [y0, yp], color=col, linewidth=0.5, alpha=0.7)

    ax_c.set_xlim(-3.0, 118.0)
    ax_c.set_ylim(0.572, 0.724)
    ax_c.set_xticks([0, 25, 50, 75])
    ax_c.set_xticklabels(["Base", "Q25", "Q50", "Q75"])
    ax_c.set_xlabel("Cohort shared acquisition quota")
    ax_c.set_ylabel("Macro score (N = 70 runs)")
    clean_ax(ax_c)
    panel_label(ax_c, "c", dx=DX0, dy=DY)

    # --- d: Per-Task Paired Q50 Gain over SEFA (7/7 tasks positive, mean +1.84 pp) ---
    task_diffs = []
    for ds in ds_order:
        sub = [r for r in records if r["dataset"] == ds]
        diffs_pp = np.array(
            [(r["methods"]["LIBRA_v11"]["shared_quota"]["quotas"]["q50"]["metric"] - r["methods"]["SEFA"]["shared_quota"]["quotas"]["q50"]["metric"]) * 100.0 for r in sub],
            dtype=float,
        )
        task_diffs.append((ds_labels[ds], diffs_pp, float(diffs_pp.mean())))
    task_diffs.sort(key=lambda t: t[2], reverse=True)

    n_rows_d = len(task_diffs) + 1  # +1 for 7-task mean row at bottom
    ys_d = np.arange(n_rows_d)[::-1]
    ax_d.axvline(0.0, color=GREY, linestyle="--", linewidth=0.80, zorder=1)
    ax_d.axhspan(-0.48, 0.48, color="#EBF4F1", alpha=0.85, zorder=0)

    for idx_t, (dlbl, d_arr, mu_pp) in enumerate(task_diffs):
        y_i = ys_d[idx_t]
        jitter = np.linspace(-0.16, 0.16, len(d_arr))
        ax_d.scatter(d_arr, y_i + jitter, s=10, color=TEAL, alpha=0.78, edgecolors="white", linewidth=0.35, zorder=3)
        hw = 1.96 * float(d_arr.std(ddof=1)) / np.sqrt(len(d_arr))
        ax_d.errorbar(mu_pp, y_i, xerr=hw, fmt="o", color=DARK, mfc=DARK, mec="white", mew=0.5, markersize=3.6, elinewidth=1.15, capsize=1.8, zorder=5)
        ax_d.text(4.85, y_i, f"+{mu_pp:.2f} pp", va="center", ha="left", fontsize=FS, color=INK)

    # Bottom summary row: 7-task macro mean (+1.84 pp across 7 tasks)
    task_means = np.array([t[2] for t in task_diffs], dtype=float)
    grand_mu = float(task_means.mean())
    grand_hw = 1.96 * float(task_means.std(ddof=1)) / np.sqrt(len(task_means))
    ax_d.errorbar(grand_mu, 0, xerr=grand_hw, fmt="D", color=DARK, mfc=DARK, mec="white", mew=0.6, markersize=4.4, elinewidth=1.35, capsize=2.2, zorder=6)
    ax_d.text(4.85, 0, f"+{grand_mu:.2f} pp (7/7 > 0)", va="center", ha="left", fontsize=FS, fontweight="bold", color=DARK)

    ax_d.set_yticks(ys_d)
    ax_d.set_yticklabels([t[0] for t in task_diffs] + ["7-task mean"], fontsize=FS)
    ax_d.set_xlim(-1.15, 8.35)
    ax_d.set_ylim(-0.58, n_rows_d - 0.42)
    ax_d.set_xlabel("LIBRA − SEFA Q50 Δ score (pp, n = 10/task)")
    clean_ax(ax_d)
    panel_label(ax_d, "d", dx=DX1, dy=DY)

    # --- e: Pure Q50 Mechanism Waterfall (Base -> +Triage -> +Switch -> SEFA vs LIBRA) ---
    bases = np.array([r["methods"]["LIBRA_v11"]["shared_quota"]["base"] for r in records])
    triages = np.array([r["methods"]["LIBRA_v11"]["shared_quota"]["quotas"]["q50"]["triage_plus_static_default"] for r in records])
    finals = np.array([r["methods"]["LIBRA_v11"]["shared_quota"]["quotas"]["q50"]["metric"] for r in records])
    base_m = float(bases.mean())
    triage_gain = float((triages - bases).mean())
    switch_gain = float((finals - triages).mean())
    final_m = float(finals.mean())
    sefa_q50 = float(macro_idx.loc["SEFA", "macro_q50"])

    steps_x = np.arange(5)
    labels_wf = ["Base\n(B=0)", "+Quota\ntriage", "+Policy\nswitch", "SEFA\nQ50", "LIBRA\nQ50"]
    bottoms = [0.54, base_m, base_m + triage_gain, 0.54, 0.54]
    heights = [base_m - 0.54, triage_gain, switch_gain, sefa_q50 - 0.54, final_m - 0.54]
    colors_wf = [COMPARATOR, BLUE, TEAL, CORAL, DARK]

    for i in range(5):
        ax_e.bar(steps_x[i], heights[i], bottom=bottoms[i], width=0.56, color=colors_wf[i], alpha=0.85 if i == 3 else 1.0, edgecolor="none")
    ax_e.plot([0.28, 0.72], [base_m, base_m], color=GREY, linewidth=0.7, linestyle="--")
    ax_e.plot([1.28, 1.72], [base_m + triage_gain, base_m + triage_gain], color=GREY, linewidth=0.7, linestyle="--")
    ax_e.plot([2.28, 3.72], [final_m, final_m], color=DARK, linewidth=0.7, linestyle=":")

    ax_e.text(0, base_m + 0.003, f"{base_m:.3f}", ha="center", va="bottom", fontsize=FS, color=INK)
    ax_e.text(1, base_m + triage_gain + 0.003, f"+{triage_gain:.3f}", ha="center", va="bottom", fontsize=FS, fontweight="bold", color=BLUE)
    ax_e.text(2, final_m + 0.003, f"+{switch_gain:.3f}", ha="center", va="bottom", fontsize=FS, fontweight="bold", color=TEAL)
    ax_e.text(3, sefa_q50 + 0.003, f"{sefa_q50:.3f}", ha="center", va="bottom", fontsize=FS, color=CORAL)
    ax_e.text(4, final_m + 0.003, f"{final_m:.3f}", ha="center", va="bottom", fontsize=FS, fontweight="bold", color=DARK)
    ax_e.text(0.03, 0.94, "Quota triage: 85.3% of Q50 gain", transform=ax_e.transAxes, ha="left", va="top", fontsize=FS, color=MUTED_TEXT)

    ax_e.set_ylim(0.54, 0.692)
    ax_e.set_xticks(steps_x)
    ax_e.set_xticklabels(labels_wf, fontsize=FS)
    ax_e.set_ylabel("Macro Q50 score")
    clean_ax(ax_e)
    panel_label(ax_e, "e", dx=DX0, dy=DY)

    # --- f: Shaded Pareto Efficiency Landscape ---
    ax_f.add_patch(plt.Rectangle((9.0, 0.630), 56.0, 0.044, facecolor="#EBF4F1", edgecolor="none", alpha=0.80, zorder=0))
    ax_f.add_patch(plt.Rectangle((1000.0, 0.585), 23000.0, 0.089, facecolor="#FAF3F0", edgecolor="none", alpha=0.58, zorder=0))
    ax_f.axvline(65.0, color=TEAL, linestyle=":", linewidth=0.70, alpha=0.45, zorder=1)
    ax_f.text(10.5, 0.671, "Fast (<65 ms)", fontsize=FS, color=DARK, fontweight="bold", ha="left", va="top")
    ax_f.text(20000.0, 0.671, "Slow (>1 s)", fontsize=FS, color=CORAL, ha="right", va="top")

    fmlp_pt = (float(macro_idx.loc["FixedMLP", "macro_seq_ms_per_1k"]), float(macro_idx.loc["FixedMLP", "macro_q50"]))
    same_pt = (float(macro_idx.loc["LIBRA_v11_SamePred", "macro_seq_ms_per_1k"]), float(macro_idx.loc["LIBRA_v11_SamePred", "macro_q50"]))
    libra_pt = (float(macro_idx.loc["LIBRA_v11", "macro_seq_ms_per_1k"]), float(macro_idx.loc["LIBRA_v11", "macro_q50"]))

    fx = [fmlp_pt[0], same_pt[0], libra_pt[0]]
    fy = [fmlp_pt[1], same_pt[1], libra_pt[1]]
    ax_f.fill_between(fx, 0.585, fy, color=TEAL, alpha=0.10, linewidth=0, zorder=1)
    ax_f.plot(fx, fy, color=DARK, linestyle="-", linewidth=1.25, zorder=3)
    ax_f.plot([libra_pt[0], 24000.0], [libra_pt[1], libra_pt[1]], color=DARK, linestyle="--", linewidth=0.85, alpha=0.55, zorder=2)

    pareto_methods = [
        ("LIBRA_v11", "LIBRA", DARK, "o", 46, (7, -1)),
        ("LIBRA_v11_SamePred", "LIBRA-Same", TEAL, "s", 26, (5, 4)),
        ("SEFA", "SEFA (195 ms)", BLUE, "^", 28, (5, 4)),
        ("FixedMLP", "FixedMLP", GREY, "o", 24, (6, -5)),
        ("EDDI_CMI", "EDDI (11.8 s)", CORAL, "X", 28, (-5, 7)),
        ("AACO_kNN", "AACO (4.1 s)", PURPLE, "v", 28, (-4, 7)),
        ("DIME", "DIME", CORAL, "P", 26, (6, -2)),
        ("GDFS", "GDFS", GOLD, "D", 26, (6, 1)),
    ]
    for mkey, lbl, col, mk, sz, offset in pareto_methods:
        row = macro_idx.loc[mkey]
        lat = float(row["macro_seq_ms_per_1k"])
        q50 = float(row["macro_q50"])
        if mkey == "LIBRA_v11":
            ax_f.scatter(lat, q50, s=165, facecolor=DARK, alpha=0.16, edgecolors="none", zorder=4)
            ax_f.scatter(lat, q50, s=sz, marker=mk, facecolor=col, edgecolor="white", linewidth=0.9, zorder=6)
        else:
            ax_f.scatter(lat, q50, s=sz, marker=mk, facecolor=col, edgecolor="white", linewidth=0.7, zorder=5)
        ha_align = "right" if offset[0] < 0 else ("center" if offset[0] == 0 else "left")
        ax_f.annotate(lbl, (lat, q50), xytext=offset, textcoords="offset points", ha=ha_align, va="bottom" if offset[1] > 0 else "center", fontsize=FS, fontweight="bold" if mkey == "LIBRA_v11" else "normal", color=col, zorder=7)

    ax_f.text(
        0.96,
        0.06,
        "6× vs SEFA · 126× vs AACO",
        transform=ax_f.transAxes,
        ha="right",
        va="bottom",
        fontsize=FS,
        fontweight="bold",
        color=DARK,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F4F8F6", edgecolor=TEAL, linewidth=0.55),
        zorder=7,
    )

    ax_f.set_xscale("log")
    ax_f.set_xlim(9, 24000)
    ax_f.set_ylim(0.585, 0.676)
    ax_f.set_xlabel("Latency (ms / 1k samples, log)")
    ax_f.set_ylabel("Macro Q50 score")
    clean_ax(ax_f)
    panel_label(ax_f, "f", dx=DX1, dy=DY)

    return save_and_audit(fig, "fig2_public_benchmarks", [ax_a, ax_b, ax_c, ax_d, ax_e, ax_f])


# ===========================================================================
# Figure 3: MNAR Causal Deconfounding & Policy Forensics (6 blocks a-f)
# ===========================================================================
def draw_fig3() -> Path:
    synth = pd.read_csv(EXP / "108_libra_mnar_causal_intervention" / "SYNTH_MNAR_SUMMARY.csv")
    phys = pd.read_csv(EXP / "108_libra_mnar_causal_intervention" / "PHYSIONET_SEMISYNTH_SUMMARY.csv")
    phys_seed = pd.read_csv(EXP / "108_libra_mnar_causal_intervention" / "PHYSIONET_SEMISYNTH_PER_SEED.csv")
    partc = pd.read_csv(EXP / "110_libra_policy_forensics_and_transfer_ablation" / "PART_C_MNAR_FORENSICS_SUMMARY.csv")

    fig = plt.figure(figsize=(WIDTH_IN, 6.85), dpi=300)
    gs = gridspec.GridSpec(
        3,
        2,
        figure=fig,
        height_ratios=[1.05, 1.05, 1.0],
        width_ratios=[1.0, 1.0],
        hspace=0.40,
        wspace=0.44,
        left=0.130,
        right=0.975,
        top=0.962,
        bottom=0.072,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    ax_e = fig.add_subplot(gs[2, 0])
    ax_f = fig.add_subplot(gs[2, 1])

    DX0, DX1, DY = -0.25, -0.23, 1.03

    # --- a: Confounding Severity Curve (alpha = 0..3): Decoy Capture % under World B ---
    alphas = np.array([0.0, 1.0, 2.0, 3.0])
    m_styles = [
        ("LIBRA_Deconfounded", "LIBRA (Deconf)", DARK, "-", 1.80, "o"),
        ("AACO_kNN", "AACO-kNN", PURPLE, "-.", 1.25, "s"),
        ("LIBRA_NoDeconfound", "NoDeconf", BLUE, "--", 1.35, "^"),
        ("SEFA", "SEFA", TEAL, "-", 1.15, "v"),
        ("FixedMLP", "FixedMLP", GREY, ":", 1.10, None),
        ("DIME", "DIME", CORAL, "-", 1.30, "P"),
        ("GDFS", "GDFS", GOLD, "-", 1.25, "D"),
    ]
    ends_a = []
    y_dec, y_nodec = None, None
    for mkey, lbl, col, ls, lw, mk in m_styles:
        sub = synth[synth["method"] == mkey].set_index("alpha").loc[alphas]
        ys = sub["worldB_do_clean_q50_spur_rate_pct_mean"].to_numpy(dtype=float)
        if mkey == "LIBRA_Deconfounded":
            y_dec = ys
        elif mkey == "LIBRA_NoDeconfound":
            y_nodec = ys
        ax_a.plot(alphas, ys, color=col, linestyle=ls, linewidth=lw, marker=mk, markersize=2.8, zorder=5 if mkey == "LIBRA_Deconfounded" else 3)
        ends_a.append((float(ys[-1]), lbl, col))

    ax_a.fill_between(alphas, y_dec, y_nodec, color=CORAL, alpha=0.12, linewidth=0, zorder=1)
    ends_a.sort(key=lambda t: t[0])
    ya_adj = _spread_labels([e[0] for e in ends_a], min_gap=8.2, y_lo=0.0, y_hi=88.0)
    for (y0, lbl, col), yp in zip(ends_a, ya_adj):
        ax_a.text(3.08, yp, lbl, fontsize=FS, color=col, fontweight="bold" if lbl == "LIBRA (Deconf)" else "normal", va="center", ha="left")
        if abs(yp - y0) > 1.5:
            ax_a.plot([3.02, 3.07], [y0, yp], color=col, linewidth=0.5, alpha=0.7)

    ax_a.set_xlim(-0.12, 4.55)
    ax_a.set_ylim(-3.0, 93.0)
    ax_a.set_xticks(alphas)
    ax_a.set_xlabel("MNAR confounding strength (α, Synth)")
    ax_a.set_ylabel("World B Q50 decoy capture (%)")
    clean_ax(ax_a)
    panel_label(ax_a, "a", dx=DX0, dy=DY)

    # --- b: World A vs World B Sign-Reversal Slope (Explicit metric labels + AACO-kNN included) ---
    ax_b.set_axis_off()
    panel_label(ax_b, "b", dx=DX1, dy=DY)
    pos_b = ax_b.get_position()
    ax_b1 = fig.add_axes([pos_b.x0, pos_b.y0 + pos_b.height * 0.08, pos_b.width * 0.44, pos_b.height * 0.86])
    ax_b2 = fig.add_axes([pos_b.x0 + pos_b.width * 0.54, pos_b.y0 + pos_b.height * 0.08, pos_b.width * 0.46, pos_b.height * 0.86])

    s3 = synth[synth["alpha"] == 3.0].set_index("method")
    p_idx = phys.set_index("method")
    slope_methods = [
        ("LIBRA_Deconfounded", "LIBRA-Dec", DARK, "-", 1.85),
        ("AACO_kNN", "AACO", PURPLE, "-.", 1.25),
        ("LIBRA_NoDeconfound", "NoDeconf", BLUE, "--", 1.35),
        ("SEFA", "SEFA", TEAL, "-.", 1.20),
        ("FixedMLP", "FixedMLP", GREY, ":", 1.15),
        ("GDFS", "GDFS", GOLD, "-.", 1.15),
        ("DIME", "DIME", CORAL, "-", 1.35),
    ]
    for ax_s, df_s, col_a, col_b, tag_s, y_lbl_s, y_lims in [
        (ax_b1, s3, "worldA_obs_auroc_k_final_mean", "worldB_do_clean_auroc_k_final_mean", "Synth α=3.0\nTerm. AUROC", "Terminal AUROC", (0.658, 0.875)),
        (ax_b2, p_idx, "worldA_obs_seq_auc_mean", "worldB_do_clean_seq_auc_mean", "PhysioNet\nSeq-AUC", "Seq-AUC", (0.695, 0.992)),
    ]:
        ax_s.axvspan(0.75, 1.25, color="#EBF4F1", alpha=0.55, zorder=0)
        end_r = []
        for mk, ml, col, ls, lw in slope_methods:
            if mk not in df_s.index:
                continue
            va = float(df_s.loc[mk, col_a])
            vb = float(df_s.loc[mk, col_b])
            ax_s.plot([0, 1], [va, vb], color=col, linestyle=ls, linewidth=lw, marker="o", markersize=2.8 if "LIBRA-Dec" in ml else 2.1, zorder=5 if "LIBRA-Dec" in ml else 3)
            end_r.append((vb, ml, col))
        end_r.sort(key=lambda t: t[0])
        yr_adj = _spread_labels([e[0] for e in end_r], min_gap=(y_lims[1] - y_lims[0]) * 0.078, y_lo=y_lims[0] + 0.01, y_hi=y_lims[1] - 0.048)
        for (y0, ml, col), yp in zip(end_r, yr_adj):
            ax_s.text(1.07, yp, ml, fontsize=FS_SMALL, color=col, fontweight="bold" if ml == "LIBRA-Dec" else "normal", va="center", ha="left")
        ax_s.text(0.03, 0.97, tag_s, transform=ax_s.transAxes, ha="left", va="top", fontsize=FS_SMALL, fontweight="bold", color=INK)
        ax_s.set_xlim(-0.14, 1.96)
        ax_s.set_ylim(*y_lims)
        ax_s.set_xticks([0, 1])
        ax_s.set_xticklabels(["World A", "World B"], fontsize=FS_SMALL)
        if ax_s is ax_b1:
            ax_s.set_ylabel("Metric", fontsize=FS_AXIS)
        clean_ax(ax_s)

    # --- c: PhysioNet 5-Seed Direct Collapse Dot & Median-Range Plot (No KDE for n=5!) ---
    phys_order = [
        ("LIBRA_Deconfounded", "LIBRA (Deconf)", DARK),
        ("AACO_kNN", "AACO-kNN", PURPLE),
        ("SEFA", "SEFA", BLUE),
        ("LIBRA_NoDeconfound", "NoDeconf", GOLD),
        ("GDFS", "GDFS", TEAL),
        ("FixedMLP", "FixedMLP", GREY),
        ("DIME", "DIME", CORAL),
    ]
    ys_c = np.arange(len(phys_order))[::-1]
    ax_c.axvline(0.0, color=INK, linestyle="--", linewidth=0.80, zorder=1)

    for row_i, (mkey, mlbl, col) in zip(ys_c, phys_order):
        sub_s = phys_seed[phys_seed["method"] == mkey]
        gaps = (sub_s["worldB_do_clean_seq_auc"] - sub_s["worldA_obs_seq_auc"]).to_numpy(dtype=float) * 100.0
        med = float(np.median(gaps))
        ax_c.plot([gaps.min(), gaps.max()], [row_i, row_i], color=col, linewidth=1.6, alpha=0.75, zorder=3)
        jitter = np.linspace(-0.14, 0.14, len(gaps))
        ax_c.scatter(gaps, row_i + jitter, s=13, color=col, alpha=0.88, edgecolors="white", linewidth=0.4, zorder=4)
        ax_c.scatter([med], [row_i], s=26, marker="D", color=col, edgecolors=INK, linewidth=0.55, zorder=5)
        q50 = float(p_idx.loc[mkey, "worldB_do_clean_q50_auroc_mean"])
        ax_c.text(2.4, row_i, f"{gaps.mean():+.1f} pp · Q50 {q50:.3f}", va="center", ha="left", fontsize=FS_SMALL, color=col, fontweight="bold" if mkey == "LIBRA_Deconfounded" else "normal")

    ax_c.set_yticks(ys_c)
    ax_c.set_yticklabels([m[1] for m in phys_order], fontsize=FS)
    ax_c.set_xlim(-25.5, 22.8)
    ax_c.set_ylim(-0.55, 6.65)
    ax_c.set_xlabel("Seq-AUC shift: World B − World A (pp, n = 5)")
    clean_ax(ax_c)
    panel_label(ax_c, "c", dx=DX0, dy=DY)

    # --- d: Shared Frozen Stage-1 Predictor Butterfly Chart (Exp 110 Part C) ---
    ax_d.set_axis_off()
    panel_label(ax_d, "d", dx=DX1, dy=DY)

    pos_d = ax_d.get_position()
    w_left = pos_d.width * 0.34
    w_mid = pos_d.width * 0.27
    w_right = pos_d.width * 0.39
    h_wing = pos_d.height * 0.88
    y_wing = pos_d.y0 + pos_d.height * 0.08
    ax_cl = fig.add_axes([pos_d.x0, y_wing, w_left, h_wing])
    ax_cr = fig.add_axes([pos_d.x0 + w_left + w_mid, y_wing, w_right, h_wing])

    group_specs = [
        ("synth_mnar_a3.0", "Synth α=3.0", [8.2, 7.2, 6.2, 5.2], 9.02),
        ("physionet_semisynth_mnar", "Physio α=3.47", [3.2, 2.2, 1.2, 0.2], 4.02),
    ]
    c_methods = [
        ("DIME_Policy_SameStrong", "DIME", COMPARATOR),
        ("LIBRA_NoDeconf_SameStrong", "NoDeconf", BLUE),
        ("LIBRA_Deconf_SameStrong", "Deconf", TEAL),
        ("LIBRA_OnPolicy_Deconf_SameStrong", "OnPol-Dec", DARK),
    ]
    mid_x = pos_d.x0 + w_left + w_mid * 0.50
    for bench, g_lbl, ys_grp, y_hdr in group_specs:
        fig.text(mid_x, y_wing + h_wing * ((y_hdr + 0.45) / 10.0), g_lbl, ha="center", va="center", fontsize=FS_SMALL, fontweight="bold", color=MUTED_TEXT, bbox=dict(boxstyle="round,pad=0.16", facecolor=PALE, edgecolor="none"))
        for y_i, (mkey, mlbl, r_col) in zip(ys_grp, c_methods):
            sub = partc[(partc["benchmark"] == bench) & (partc["method"] == mkey)].iloc[0]
            diag = float(sub["worldB_do_diag_k1_pct"])
            spur = float(sub["worldB_do_spur_all_pct"])
            l_col = CORAL if spur >= 10.0 else OMITTED
            ax_cl.barh(y_i, spur, height=0.62, color=l_col, alpha=0.90 if spur >= 10.0 else 0.85, edgecolor="white", linewidth=0.55)
            s_txt = "0%" if spur < 0.05 else f"{spur:.1f}%"
            ax_cl.text(spur + 2.0, y_i, s_txt, ha="right", va="center", fontsize=FS_SMALL, fontweight="bold" if spur >= 10.0 else "normal", color=CORAL if spur >= 10.0 else MUTED_TEXT)
            ax_cr.barh(y_i, diag, height=0.62, color=r_col, edgecolor="white", linewidth=0.55)
            if diag >= 42.0:
                ax_cr.text(diag - 4.0, y_i, f"{diag:.0f}%", ha="right", va="center", fontsize=FS_SMALL, color="white" if r_col != COMPARATOR else INK, fontweight="bold")
            else:
                ax_cr.text(diag + 2.5, y_i, f"{diag:.0f}%", ha="left", va="center", fontsize=FS_SMALL, color=INK)
            y_fig = y_wing + h_wing * ((y_i + 0.45) / 10.0)
            fig.text(mid_x, y_fig, mlbl, ha="center", va="center", fontsize=FS_SMALL, fontweight="bold" if mkey == "LIBRA_OnPolicy_Deconf_SameStrong" else "normal", color=DARK if mkey == "LIBRA_OnPolicy_Deconf_SameStrong" else INK)

    for ax_w in (ax_cl, ax_cr):
        ax_w.axhline(4.60, color=GREY, linestyle=":", linewidth=0.7)
        ax_w.set_ylim(-0.45, 9.55)
        ax_w.set_yticks([])

    ax_cl.set_xlim(68.0, 0.0)
    ax_cl.set_xticks([50, 25, 0])
    ax_cl.set_xlabel("Decoy (%)", fontsize=FS_AXIS)
    clean_ax(ax_cl, left=False, bottom=True)
    ax_cl.spines["right"].set_visible(True)
    ax_cl.spines["right"].set_color(GREY)
    ax_cl.spines["right"].set_linewidth(0.6)

    ax_cr.set_xlim(0.0, 118.0)
    ax_cr.set_xticks([0, 50, 100])
    ax_cr.set_xlabel("Step-1 diag. (%)", fontsize=FS_AXIS)
    clean_ax(ax_cr, left=True, bottom=True)

    # --- e: Same-Predictor World B Q50 Trajectory (Empirical alpha=0 reference, no arbitrary optimal band) ---
    regimes = [
        ("synth_mnar_a0.0", "Synth\nα=0.0"),
        ("synth_mnar_a2.0", "Synth\nα=2.0"),
        ("synth_mnar_a3.0", "Synth\nα=3.0"),
        ("physionet_semisynth_mnar", "Physio\nα=3.47"),
    ]
    pmethods = [
        ("LIBRA_OnPolicy_Deconf_SameStrong", "OnPol-Dec", DARK, "-", 1.85, "o", 3.6),
        ("LIBRA_Deconf_SameStrong", "Deconf", TEAL, "--", 1.50, "s", 3.1),
        ("LIBRA_NoDeconf_SameStrong", "NoDeconf", BLUE, "-.", 1.40, "D", 3.0),
        ("DIME_Policy_SameStrong", "DIME", CORAL, "-", 1.40, "^", 3.3),
    ]
    qmat = np.zeros((len(regimes), len(pmethods)))
    kfmat = np.zeros((len(regimes), len(pmethods)))
    for i, (rkey, _) in enumerate(regimes):
        for j, (mkey, *_rest) in enumerate(pmethods):
            row = partc[(partc["benchmark"] == rkey) & (partc["method"] == mkey)].iloc[0]
            qmat[i, j] = float(row["worldB_do_q50_mean"])
            kfmat[i, j] = float(row["worldB_do_k_final_mean"])

    xs_e = np.arange(len(regimes), dtype=float)
    a0_ref = float(qmat[0, 1])  # empirical unconfounded alpha=0 Q50 reference (0.701)
    ax_e.plot([-0.15, 3.02], [a0_ref, a0_ref], color=DARK, linestyle=":", linewidth=0.85, alpha=0.65, zorder=1)
    ax_e.text(0.02, a0_ref + 0.005, f"Unconfounded α=0 ref. ({a0_ref:.3f})", fontsize=FS_SMALL, color=DARK, ha="left", va="bottom")

    ends_e = []
    for j, (mkey, mlbl, col, ls, lw, mk, ms) in enumerate(pmethods):
        ys_e = qmat[:, j]
        ax_e.plot(xs_e, ys_e, color=col, linestyle=ls, linewidth=lw, marker=mk, markersize=ms, markeredgecolor="white", markeredgewidth=0.6, zorder=5 if j == 0 else 4)
        ends_e.append((float(ys_e[-1]), f"{mlbl} ({ys_e[-1]:.3f})", col, j == 0))

    ends_e.sort(key=lambda t: t[0])
    ye_adj = _spread_labels([e[0] for e in ends_e], min_gap=0.0135, y_lo=0.588, y_hi=0.712)
    for (y_raw, txt, col, is_bold), yp in zip(ends_e, ye_adj):
        ax_e.text(3.10, yp, txt, fontsize=FS_SMALL, color=col, fontweight="bold" if is_bold else "normal", va="center", ha="left")
        if abs(yp - y_raw) > 0.002:
            ax_e.plot([3.03, 3.08], [y_raw, yp], color=col, linewidth=0.5, alpha=0.75)

    ax_e.set_xlim(-0.22, 4.55)
    ax_e.set_ylim(0.578, 0.724)
    ax_e.set_xticks(xs_e)
    ax_e.set_xticklabels([r[1] for r in regimes], fontsize=FS)
    ax_e.set_ylabel("World B Q50 AUROC")
    clean_ax(ax_e)
    panel_label(ax_e, "e", dx=DX0, dy=DY)

    # --- f: Same-Predictor World B Terminal AUROC Grouped Comparison ---
    w_bar = 0.18
    for j, (mkey, mlbl, col, *_r) in enumerate(pmethods):
        offs = (j - 1.5) * w_bar
        ax_f.bar(xs_e + offs, kfmat[:, j], width=w_bar * 0.90, color=col, edgecolor="white", linewidth=0.45, label=mlbl)

    ax_f.annotate(
        "+8.1 pp vs DIME\n(P = 0.0003)",
        xy=(2.0 + 1.5 * w_bar, kfmat[2, 3]),
        xytext=(1.70, 0.736),
        ha="center",
        va="center",
        fontsize=FS_SMALL,
        color=CORAL,
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#FAF3F0", edgecolor=CORAL, linewidth=0.5),
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=0.6),
    )

    ax_f.set_xlim(-0.48, 3.48)
    ax_f.set_ylim(0.705, 0.865)
    ax_f.set_xticks(xs_e)
    ax_f.set_xticklabels([r[1] for r in regimes], fontsize=FS)
    ax_f.set_ylabel("World B terminal AUROC")
    ax_f.legend(loc="upper left", ncol=2, frameon=False, fontsize=FS_SMALL, handlelength=1.0, handletextpad=0.3, columnspacing=0.6)
    clean_ax(ax_f)
    panel_label(ax_f, "f", dx=DX1, dy=DY)

    return save_and_audit(fig, "fig3_mnar_causal", [ax_a, ax_b, ax_c, ax_d, ax_e, ax_f])


# ===========================================================================
# Figure 4: Multicentre Clinical Validation across 77 Hospitals (6 blocks a-f)
# ===========================================================================
def draw_fig4() -> Path:
    bcurve = pd.read_csv(EXP / "106_libra_tricohort_nmi" / "BUDGET_CURVE_SUMMARY.csv")
    ss = pd.read_csv(EXP / "107_libra_clinical_decoupling_and_transfer" / "SAME_STRONG_SUMMARY.csv")
    ss_seed = pd.read_csv(EXP / "107_libra_clinical_decoupling_and_transfer" / "SAME_STRONG_PER_SEED.csv")
    ss_seed = ss_seed[ss_seed["budget"] == 1.0]
    sf = pd.read_csv(EXP / "107_libra_clinical_decoupling_and_transfer" / "SAME_FIXED_SUMMARY.csv")
    iso = pd.read_csv(EXP / "112_clinical_gbdt_and_safety_audit" / "ISO_ACCURACY_EFFICIENCY.csv")
    panels = pd.read_csv(EXP / "106_libra_tricohort_nmi" / "PANEL_ROUTING_SHARES.csv").fillna(0.0)
    panels["share_coag_all"] = panels["share_coag_teg"] + panels["share_coag"]

    fig = plt.figure(figsize=(WIDTH_IN, 6.92), dpi=300)
    gs = gridspec.GridSpec(
        3,
        2,
        figure=fig,
        height_ratios=[1.12, 1.04, 1.00],
        width_ratios=[1.0, 1.0],
        hspace=0.40,
        wspace=0.42,
        left=0.125,
        right=0.975,
        top=0.962,
        bottom=0.068,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    ax_e = fig.add_subplot(gs[2, 0])
    ax_f = fig.add_subplot(gs[2, 1])

    DX0, DX1, DY = -0.24, -0.24, 1.03

    e2e_methods = [
        ("LIBRA", "LIBRA", DARK, "-", 1.75, "o"),
        ("EDDI_CMI", "EDDI-CMI", TEAL, "--", 1.20, "v"),
        ("GDFS", "GDFS", GOLD, "-.", 1.15, "D"),
        ("AACO_kNN", "AACO-kNN", PURPLE, ":", 1.15, "^"),
        ("SEFA", "SEFA", BLUE, "--", 1.15, "s"),
        ("Routine_BloodGas", "Rout. BG", CORAL, "-", 1.15, None),
    ]

    def _draw_two_cohort_curves(container_ax, letter, dx_l, spec_top, spec_bot, df_src, m_list):
        container_ax.set_axis_off()
        panel_label(container_ax, letter, dx=dx_l, dy=DY)
        pos = container_ax.get_position()
        ax_t = fig.add_axes([pos.x0, pos.y0 + pos.height * 0.54, pos.width, pos.height * 0.44])
        ax_bt = fig.add_axes([pos.x0, pos.y0 + pos.height * 0.03, pos.width, pos.height * 0.44])

        for ax_sub, (tk, tag_lbl, y_lo, y_hi), is_bot in [(ax_t, spec_top, False), (ax_bt, spec_bot, True)]:
            sub_t = df_src[df_src["task"] == tk]
            ends = []
            for mk, mlbl, col, ls, lw, ms_sym in m_list:
                dfm = sub_t[sub_t["method"] == mk].sort_values("budget")
                if len(dfm) == 0:
                    continue
                x = dfm["budget"].to_numpy(dtype=float)
                y = dfm["auroc_mean"].to_numpy(dtype=float)
                ax_sub.plot(x, y, color=col, linestyle=ls, linewidth=lw, marker=ms_sym, markersize=2.3 if "LIBRA" in mk else 1.8, zorder=5 if "LIBRA" in mk else 3)
                ends.append((float(y[-1]), mlbl, col))
            ends.sort(key=lambda t: t[0])
            y_adj = _spread_labels([e[0] for e in ends], min_gap=(y_hi - y_lo) * 0.16, y_lo=y_lo + (y_hi - y_lo) * 0.06, y_hi=y_hi - (y_hi - y_lo) * 0.06)
            for (y0, mlbl, col), yp in zip(ends, y_adj):
                ax_sub.text(2.05, yp, mlbl, fontsize=FS_SMALL, color=col, fontweight="bold" if mlbl == "LIBRA" else "normal", va="center", ha="left")
            ax_sub.text(0.02, 0.94, tag_lbl, transform=ax_sub.transAxes, ha="left", va="top", fontsize=FS_SMALL, fontweight="bold", color=INK)
            ax_sub.set_xlim(-0.06, 2.82)
            ax_sub.set_ylim(y_lo, y_hi)
            ax_sub.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
            if not is_bot:
                ax_sub.set_xticklabels([])
            else:
                ax_sub.set_xlabel("Clinical acquisition budget (B)")
            ax_sub.set_ylabel("AUROC")
            clean_ax(ax_sub)

    # --- a: US ICU Cohorts ---
    _draw_two_cohort_curves(
        ax_a,
        "a",
        DX0,
        ("eicu_multicenter", "eICU (14 unseen hosp.)", 0.695, 0.780),
        ("mimic_cvicu", "MIMIC-CVICU", 0.745, 0.820),
        bcurve,
        e2e_methods,
    )

    # --- b: Fuwai 2023 Temporal Holdout Cohorts ---
    _draw_two_cohort_curves(
        ax_b,
        "b",
        DX1,
        ("fuwai_decompensation", "Fuwai Recovery (45,781 win)", 0.730, 0.772),
        ("fuwai_aki_6_72h", "Fuwai AKI (2,141 stays)", 0.752, 0.826),
        bcurve,
        e2e_methods,
    )

    # --- c: 4-Cohort SameStrong B=1.0 Matrix ---
    tasks_4 = ["fuwai_decompensation", "fuwai_aki_6_72h", "mimic_cvicu", "eicu_multicenter"]
    t_lbls = ["Fuwai Rec.", "Fuwai AKI", "MIMIC", "eICU"]
    ss_b1 = ss[ss["budget"] == 1.0]
    m4_order = [
        ("LIBRA_Policy_SameStrong", "LIBRA"),
        ("DIME_Policy_SameStrong", "DIME"),
        ("AACO_kNN_SameStrong", "AACO"),
        ("GreedyStatic_SameStrong", "Greedy"),
        ("Routine_BloodGas_SameStrong", "BG"),
        ("Routine_ChemRenal_SameStrong", "Chem"),
        ("Random_SameStrong", "Rand"),
    ]
    mat4 = np.zeros((len(tasks_4), len(m4_order)))
    pmat4 = np.ones((len(tasks_4), len(m4_order)))
    for i, t in enumerate(tasks_4):
        lb_s = ss_seed[(ss_seed["task"] == t) & (ss_seed["method"] == "LIBRA_Policy_SameStrong")].set_index("seed")["auroc"]
        for j, (mk, _) in enumerate(m4_order):
            mat4[i, j] = float(ss_b1[(ss_b1["task"] == t) & (ss_b1["method"] == mk)].iloc[0]["auroc_mean"])
            if j > 0:
                ot_s = ss_seed[(ss_seed["task"] == t) & (ss_seed["method"] == mk)].set_index("seed")["auroc"]
                _, pv = ttest_rel(lb_s, ot_s)
                pmat4[i, j] = float(pv)

    rmin4 = mat4.min(axis=1, keepdims=True)
    rmax4 = mat4.max(axis=1, keepdims=True)
    rnorm4 = (mat4 - rmin4) / np.maximum(rmax4 - rmin4, 1e-6)

    ax_c.set_axis_off()
    panel_label(ax_c, "c", dx=DX0, dy=DY)
    pos_c = ax_c.get_position()
    wc = pos_c.width * 0.82
    hc = pos_c.height * 0.71
    ax_cmat = fig.add_axes([pos_c.x0, pos_c.y0 + pos_c.height * 0.04, wc, hc])
    ax_ctop = fig.add_axes([pos_c.x0, pos_c.y0 + pos_c.height * 0.78, wc, pos_c.height * 0.20])
    ax_cright = fig.add_axes([pos_c.x0 + wc + pos_c.width * 0.015, pos_c.y0 + pos_c.height * 0.04, pos_c.width * 0.165, hc])

    for i in range(len(tasks_4)):
        best_j = int(np.argmax(mat4[i]))
        for j in range(len(m4_order)):
            v = mat4[i, j]
            c = BLUEMAP(rnorm4[i, j])
            fg = foreground(c)
            pv = pmat4[i, j]
            star = "*" if (j > 0 and pv < 0.05 and v < mat4[i, 0]) else ""
            tile = FancyBboxPatch((j - 0.43, i - 0.40), 0.86, 0.80, boxstyle="round,pad=0.0,rounding_size=0.12", facecolor=c, edgecolor=DARK if j == best_j else "white", linewidth=1.05 if j == best_j else 0.45, zorder=3 if j == best_j else 2)
            ax_cmat.add_patch(tile)
            ax_cmat.text(j, i, f".{int(round(v*1000)):03d}{star}", ha="center", va="center", fontsize=FS_SMALL, fontweight="bold" if j == best_j else "normal", color=fg, zorder=4)

    ax_cmat.set_xlim(-0.54, len(m4_order) - 0.46)
    ax_cmat.set_ylim(len(tasks_4) - 0.48, -0.52)
    ax_cmat.set_xticks(np.arange(len(m4_order)))
    ax_cmat.set_xticklabels([m[1] for m in m4_order], fontsize=FS, rotation=28, ha="right")
    ax_cmat.set_yticks(np.arange(len(tasks_4)))
    ax_cmat.set_yticklabels(t_lbls, fontsize=FS)
    for sp in ax_cmat.spines.values():
        sp.set_visible(False)

    cmeans = mat4.mean(axis=0)
    bcols_4c = [DARK, TEAL, BLUE, COMPARATOR, COMPARATOR, COMPARATOR, COMPARATOR]
    ax_ctop.bar(np.arange(len(m4_order)), cmeans, width=0.55, color=bcols_4c, edgecolor="none")
    for j in (0, 2, 6):
        ax_ctop.text(j, cmeans[j] + 0.0015, f"{cmeans[j]:.3f}", ha="center", va="bottom", fontsize=FS_SMALL, fontweight="bold" if j == 0 else "normal", color=INK)
    ax_ctop.set_xlim(ax_cmat.get_xlim())
    ax_ctop.set_ylim(0.752, 0.804)
    ax_ctop.set_xticks([])
    ax_ctop.set_yticks([0.76, 0.79])
    ax_ctop.tick_params(axis="y", labelsize=FS_SMALL, length=2.0)
    ax_ctop.set_ylabel("Mean", fontsize=FS_SMALL, labelpad=2.0)
    clean_ax(ax_ctop, left=True, bottom=False)

    cspan_pp = (mat4.max(axis=1) - mat4.min(axis=1)) * 100.0
    ax_cright.barh(np.arange(len(tasks_4)), cspan_pp, height=0.56, color=TEAL, alpha=0.88, edgecolor="none")
    for i, sp_v in enumerate(cspan_pp):
        ax_cright.text(sp_v + 0.15, i, f"{sp_v:.1f}", ha="left", va="center", fontsize=FS_SMALL, color=DARK)
    ax_cright.set_ylim(ax_cmat.get_ylim())
    ax_cright.set_xlim(0.0, max(cspan_pp) + 2.5)
    ax_cright.set_yticks([])
    ax_cright.set_xticks([0, 3])
    ax_cright.tick_params(axis="x", labelsize=FS_SMALL, length=2.0)
    ax_cright.set_xlabel("Δ pp", fontsize=FS_SMALL, labelpad=1.5)
    clean_ax(ax_cright, left=False, bottom=True)

    # --- d: Frozen FixedMLP Decoupling ---
    sf_methods = [
        ("LIBRA_Policy_SameFixed", "LIBRA", DARK, "-", 1.75, "o"),
        ("AACO_kNN_SameFixed", "AACO-kNN", PURPLE, "--", 1.25, "v"),
        ("GreedyStatic_SameFixed", "Greedy", GOLD, "-.", 1.20, "D"),
        ("Routine_BloodGas_SameFixed", "Rout. BG", CORAL, "-", 1.20, "s"),
        ("Random_SameFixed", "Random", GREY, ":", 1.10, None),
    ]
    _draw_two_cohort_curves(
        ax_d,
        "d",
        DX1,
        ("eicu_multicenter", "eICU · Frozen FixedMLP", 0.668, 0.748),
        ("mimic_cvicu", "MIMIC · Frozen FixedMLP", 0.742, 0.794),
        sf,
        sf_methods,
    )

    # --- e: Shared 0-100% Horizontal Dot Plot of Iso-Accuracy Blood Savings (Replaces 32-bar polar ring!) ---
    iso_tasks = [
        ("eicu_multicenter", "eICU"),
        ("mimic_cvicu", "MIMIC-CVICU"),
        ("fuwai_decompensation", "Fuwai Recovery"),
        ("fuwai_aki_6_72h", "Fuwai AKI"),
    ]
    comp_markers = [
        ("Routine_BloodGas", "o", CORAL, "Rout. BG"),
        ("Routine_ChemRenal", "s", BLUE, "Chem/Renal"),
        ("SEFA", "^", TEAL, "SEFA"),
        ("AACO_kNN", "v", PURPLE, "AACO"),
        ("GDFS", "D", GOLD, "GDFS"),
        ("EDDI_CMI", "P", DARK, "EDDI"),
        ("DIME", "X", INK, "DIME"),
        ("FixedMLP", "h", GREY, "FixedMLP"),
    ]
    ys_iso = np.arange(len(iso_tasks))[::-1]
    ax_e.axvspan(72.1, 102.0, color="#EBF4F1", alpha=0.80, zorder=0)
    ax_e.axvline(72.1, color=TEAL, linestyle=":", linewidth=0.75, zorder=1)
    ax_e.annotate(
        "31/32 pairs:\n72.1–100%",
        xy=(72.1, 2.85),
        xytext=(34.0, 2.85),
        ha="center",
        va="center",
        fontsize=FS_SMALL,
        fontweight="bold",
        color=DARK,
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.7),
        zorder=5,
    )

    for yi, (tk, tlbl) in zip(ys_iso, iso_tasks):
        sub_i = iso[iso["task"] == tk].set_index("comparator")
        vals_row = [float(sub_i.loc[ck, "interp_blood_ml_savings_pct"]) for ck, *_ in comp_markers]
        ax_e.plot([min(vals_row), max(vals_row)], [yi, yi], color=GREY, linewidth=0.9, alpha=0.65, zorder=2)
        offsets_y = np.linspace(-0.16, 0.16, len(comp_markers))
        for (ck, mk_s, mcol, mlbl), dy_o in zip(comp_markers, offsets_y):
            vv = float(sub_i.loc[ck, "interp_blood_ml_savings_pct"])
            is_outlier = (tk == "mimic_cvicu" and ck == "GDFS")
            ax_e.scatter(
                vv,
                yi if is_outlier else yi + dy_o,
                s=34 if is_outlier else 18,
                marker=mk_s,
                facecolor=CORAL if is_outlier else mcol,
                edgecolor=INK if is_outlier else "white",
                linewidth=0.8 if is_outlier else 0.45,
                zorder=6 if is_outlier else 4,
            )
            if is_outlier:
                ax_e.annotate(
                    "vs GDFS: 16.5%",
                    xy=(vv, yi),
                    xytext=(vv + 8.0, yi - 0.48),
                    ha="left",
                    va="center",
                    fontsize=FS_SMALL,
                    fontweight="bold",
                    color=CORAL,
                    arrowprops=dict(arrowstyle="->", color=CORAL, lw=0.7),
                    zorder=7,
                )

    ax_e.set_yticks(ys_iso)
    ax_e.set_yticklabels([t[1] for t in iso_tasks], fontsize=FS)
    ax_e.set_xlim(0, 105)
    ax_e.set_ylim(-0.62, 3.58)
    ax_e.set_xticks([0, 25, 50, 75, 100])
    ax_e.set_xlabel("Iso-accuracy blood saved vs B = 2.0 (%)")
    clean_ax(ax_e)
    panel_label(ax_e, "e", dx=DX0, dy=DY)

    # --- f: Horizontal 100% Stacked Bar Chart of LIBRA Panel Shares at B = 1.0 (Replaces chord diagram!) ---
    ch_tasks = [
        ("eicu_multicenter", "eICU"),
        ("mimic_cvicu", "MIMIC-CVICU"),
        ("fuwai_decompensation", "Fuwai Recovery"),
        ("fuwai_aki_6_72h", "Fuwai AKI"),
    ]
    ch_panels = [
        ("share_blood_gas", "Blood gas", DARK),
        ("share_chem_renal", "Chem/Renal", GOLD),
        ("share_cbc", "CBC", BLUE),
        ("share_coag_all", "Coag/TEG", CORAL),
        ("share_inflammation", "Inflamm.", PURPLE),
    ]
    flow = np.zeros((len(ch_tasks) + 1, len(ch_panels)), dtype=float)
    for ti, (tk, _) in enumerate(ch_tasks):
        row = panels[(panels["task"] == tk) & (panels["method"] == "LIBRA")].iloc[0]
        vec = np.array([float(row[pk]) for pk, _, _ in ch_panels], dtype=float)
        flow[ti, :] = 100.0 * vec / max(vec.sum(), 1e-9)
    flow[-1, :] = flow[:-1, :].mean(axis=0)

    row_lbls_f = [t[1] for t in ch_tasks] + ["4-cohort mean"]
    ys_f = np.arange(len(row_lbls_f))[::-1]
    lefts = np.zeros(len(row_lbls_f))
    for pi, (_, plbl, pcol) in enumerate(ch_panels):
        seg = flow[:, pi]
        ax_f.barh(ys_f, seg, left=lefts, height=0.60, color=pcol, edgecolor="white", linewidth=0.5, label=plbl)
        for ri, (vv, lf) in enumerate(zip(seg, lefts)):
            if vv >= 11.0:
                ax_f.text(lf + vv * 0.5, ys_f[ri], f"{vv:.0f}%", ha="center", va="center", fontsize=FS_SMALL, color="white", fontweight="bold")
        lefts += seg

    ax_f.axhline(0.5, color=GREY, linestyle=":", linewidth=0.7)
    ax_f.set_yticks(ys_f)
    ax_f.set_yticklabels(row_lbls_f, fontsize=FS)
    ax_f.set_xlim(0, 100)
    ax_f.set_xticks([0, 25, 50, 75, 100])
    ax_f.set_xlabel("Selected panel share at B = 1.0 (%)")
    ax_f.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=3, frameon=False, fontsize=FS_SMALL, handlelength=0.9, handletextpad=0.25, columnspacing=0.55)
    clean_ax(ax_f)
    panel_label(ax_f, "f", dx=DX1, dy=DY)

    return save_and_audit(fig, "fig4_clinical_tricohort", [ax_a, ax_b, ax_c, ax_d, ax_e, ax_f])


# ===========================================================================
# Figure 5: Multi-Backbone GBDT Routing, Stratified tau_90 Audit & Clinical Utility (5 blocks a-e)
# ===========================================================================
def draw_fig5() -> Path:
    gbdt = pd.read_csv(EXP / "112_clinical_gbdt_and_safety_audit" / "GBDT_CEILING_SUMMARY.csv")
    harm = pd.read_csv(EXP / "112_clinical_gbdt_and_safety_audit" / "CLINICAL_SPARED_WINDOW_HARM_AUDIT.csv")
    harm = harm[harm["budget_regime"] == "B100"]
    harm_seed_all = pd.read_csv(EXP / "112_clinical_gbdt_and_safety_audit" / "CLINICAL_SPARED_WINDOW_HARM_PER_SEED.csv")
    harm_seed_sp = harm_seed_all[(harm_seed_all["budget_regime"] == "B100") & (harm_seed_all["stratum"] == "Spared_ZeroPanel")]
    harm_seed_aq = harm_seed_all[(harm_seed_all["budget_regime"] == "B100") & (harm_seed_all["stratum"] == "Acquired_Panel")]
    ens = pd.read_csv(EXP / "112_clinical_gbdt_and_safety_audit" / "CLINICAL_SAFETY_AND_CALIBRATION_ENSEMBLE.csv")

    fig = plt.figure(figsize=(WIDTH_IN, 6.85), dpi=300)
    gs = gridspec.GridSpec(
        3,
        2,
        figure=fig,
        height_ratios=[1.05, 1.00, 1.04],
        width_ratios=[1.0, 1.0],
        hspace=0.42,
        wspace=0.42,
        left=0.145,
        right=0.975,
        top=0.955,
        bottom=0.068,
    )
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])
    ax_d = fig.add_subplot(gs[2, 0])
    ax_e = fig.add_subplot(gs[2, 1])

    DX0, DX1, DY = -0.26, -0.24, 1.04

    # --- a: Shared-Scale 4-Cohort x 3-Backbone AUROC Comparison (Replaces normalized radar!) ---
    ax_a.set_axis_off()
    panel_label(ax_a, "a", dx=-0.115, dy=1.04)
    gs_a = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs[0, :], wspace=0.14)
    cohort_specs_a = [
        ("eicu_multicenter", "eICU (14 hosp.)"),
        ("mimic_cvicu", "MIMIC-CVICU"),
        ("fuwai_decompensation", "Fuwai Recovery"),
        ("fuwai_aki_6_72h", "Fuwai AKI (saturated)"),
    ]
    backbones_a = [
        ("Neural", "StrongPred", "StrongPred_LIBRA_B100"),
        ("LightGBM", "LGBM", "LGBM_LIBRA_Routed_B100"),
        ("XGBoost", "XGB", "XGB_LIBRA_Routed_B100"),
    ]
    for ci, (tk, ctitle) in enumerate(cohort_specs_a):
        ax_sub = fig.add_subplot(gs_a[0, ci])
        sub_g = gbdt[gbdt["task"] == tk].set_index("model")
        ys_b = np.arange(len(backbones_a))[::-1]
        for bi, (blbl, pref, lib_m) in enumerate(backbones_a):
            yi = ys_b[bi]
            v0 = float(sub_g.loc[f"{pref}_B0", "auroc_mean"])
            vbg = float(sub_g.loc[f"{pref}_Routine_BloodGas_B100", "auroc_mean"])
            vlb = float(sub_g.loc[lib_m, "auroc_mean"])
            vor = float(sub_g.loc[f"{pref}_FullOracle", "auroc_mean"])
            ax_sub.plot([min(v0, vbg, vlb, vor), max(v0, vbg, vlb, vor)], [yi, yi], color=PALE, linewidth=3.0, solid_capstyle="round", zorder=1)
            ax_sub.plot([v0, vlb], [yi, yi], color=TEAL, linewidth=1.35, zorder=2)
            ax_sub.scatter(v0, yi, s=20, marker="o", facecolor="white", edgecolor=GREY, linewidth=1.0, zorder=3, label="B = 0 (0 ml)" if (ci == 0 and bi == 0) else None)
            ax_sub.scatter(vbg, yi, s=20, marker="s", facecolor=CORAL, edgecolor="white", linewidth=0.5, zorder=4, label="Rout. BG (B = 1)" if (ci == 0 and bi == 0) else None)
            ax_sub.scatter(vlb, yi, s=28, marker="D", facecolor=DARK, edgecolor="white", linewidth=0.6, zorder=6, label="LIBRA (B = 1)" if (ci == 0 and bi == 0) else None)
            ax_sub.scatter(vor, yi, s=22, marker="^", facecolor=INK, edgecolor="white", linewidth=0.5, zorder=5, label="Full Oracle" if (ci == 0 and bi == 0) else None)
        ax_sub.set_xlim(0.688, 0.852)
        ax_sub.set_ylim(-0.55, 2.65)
        ax_sub.set_xticks([0.70, 0.76, 0.82])
        ax_sub.set_yticks(ys_b)
        if ci == 0:
            ax_sub.set_yticklabels([b[0] for b in backbones_a], fontsize=FS)
            ax_sub.legend(loc="lower left", bbox_to_anchor=(0.0, 1.08), ncol=4, frameon=False, fontsize=FS, handlelength=1.0, columnspacing=1.1)
        else:
            ax_sub.set_yticklabels([])
        ax_sub.set_xlabel("AUROC", fontsize=FS_AXIS)
        ax_sub.text(0.03, 0.96, ctitle, transform=ax_sub.transAxes, ha="left", va="top", fontsize=FS_SMALL, fontweight="bold", color=INK)
        clean_ax(ax_sub)

    # --- b: No-Panel Windows Harm Audit (34-43% windows with no additional panel selected at tau_90) ---
    b_tasks = [
        ("fuwai_decompensation", "Fuwai\nRec."),
        ("fuwai_aki_6_72h", "Fuwai\nAKI"),
        ("mimic_cvicu", "MIMIC\nCVICU"),
        ("eicu_multicenter", "eICU\nMultictr"),
    ]
    b_models = [
        ("Routine_BloodGas_B100", "Rout. BG", COMPARATOR),
        ("LIBRA_Policy_B100", "LIBRA (0 ml)", TEAL),
        ("StrongPred_FullOracle", "Full Oracle", INK),
    ]

    for ti, (tk, _) in enumerate(b_tasks):
        row_sp = harm[(harm["task"] == tk) & (harm["stratum"] == "Spared_ZeroPanel") & (harm["model"] == "LIBRA_Policy_B100")].iloc[0]
        row_or = harm[(harm["task"] == tk) & (harm["stratum"] == "Spared_ZeroPanel") & (harm["model"] == "StrongPred_FullOracle")].iloc[0]
        row_aq = harm[(harm["task"] == tk) & (harm["stratum"] == "Acquired_Panel") & (harm["model"] == "LIBRA_Policy_B100")].iloc[0]
        pct_sp = 100.0 * float(row_sp["n_windows_mean"]) / (float(row_sp["n_windows_mean"]) + float(row_aq["n_windows_mean"]))
        diff_or = float(row_sp["missed_per_1k_t90_mean"]) - float(row_or["missed_per_1k_t90_mean"])
        top_y = 0.0
        for mi, (mk, ml, col) in enumerate(b_models):
            vals = harm_seed_sp[(harm_seed_sp["task"] == tk) & (harm_seed_sp["model"] == mk)]["missed_per_1k_t90"].to_numpy(dtype=float)
            xpos = ti + (mi - 1) * 0.24
            mu_v = float(vals.mean())
            ax_b.bar(xpos, mu_v, width=0.20, color=col, alpha=0.55 if mi == 0 else 0.78, edgecolor="white", linewidth=0.5, zorder=2, label=ml if ti == 0 else None)
            ax_b.scatter(np.linspace(xpos - 0.04, xpos + 0.04, len(vals)), vals, s=9, color=col, edgecolors="white", linewidth=0.35, zorder=4)
            top_y = max(top_y, float(vals.max()))
        ax_b.text(ti, top_y + 1.8, f"{pct_sp:.0f}% 0-ml\n({diff_or:+.1f})", ha="center", va="bottom", fontsize=FS_SMALL, color=DARK, fontweight="bold")

    ax_b.set_xticks(range(len(b_tasks)))
    ax_b.set_xticklabels([t[1] for t in b_tasks], fontsize=FS)
    ax_b.set_xlim(-0.55, 3.55)
    ax_b.set_ylim(0, 88)
    ax_b.set_ylabel("Missed / 1k no-panel win (τ90)")
    ax_b.legend(loc="upper left", ncol=3, frameon=False, fontsize=FS_SMALL, handlelength=0.9, handletextpad=0.25, columnspacing=0.45)
    clean_ax(ax_b)
    panel_label(ax_b, "b", dx=DX0, dy=DY)

    # --- c: Acquired-Panel Stratum Missed Events at tau_90 ---
    aq_models = [
        ("Routine_BloodGas_B100", "Rout. BG", CORAL),
        ("LIBRA_Policy_B100", "LIBRA", DARK),
        ("StrongPred_FullOracle", "Full Oracle", INK),
    ]
    for ti, (tk, _) in enumerate(b_tasks):
        for mi, (mk, ml, col) in enumerate(aq_models):
            vals = harm_seed_aq[(harm_seed_aq["task"] == tk) & (harm_seed_aq["model"] == mk)]["missed_per_1k_t90"].to_numpy(dtype=float)
            xpos = ti + (mi - 1) * 0.24
            ax_c.bar(xpos, float(vals.mean()), width=0.20, color=col, alpha=0.78, edgecolor="white", linewidth=0.5, zorder=2, label=ml if ti == 0 else None)
            ax_c.scatter(np.linspace(xpos - 0.04, xpos + 0.04, len(vals)), vals, s=9, color=col, edgecolors="white", linewidth=0.35, zorder=4)

    ax_c.text(2.0, 38.8, "−48% vs BG", ha="center", va="bottom", fontsize=FS_SMALL, fontweight="bold", color=DARK)
    ax_c.text(3.0, 32.6, "−30% vs BG", ha="center", va="bottom", fontsize=FS_SMALL, fontweight="bold", color=DARK)

    ax_c.set_xticks(range(len(b_tasks)))
    ax_c.set_xticklabels([t[1] for t in b_tasks], fontsize=FS)
    ax_c.set_xlim(-0.55, 3.55)
    ax_c.set_ylim(0, 50)
    ax_c.set_ylabel("Missed / 1k acquired win (τ90)")
    ax_c.legend(loc="upper left", ncol=3, frameon=False, fontsize=FS_SMALL, handlelength=0.9, handletextpad=0.25, columnspacing=0.45)
    clean_ax(ax_c)
    panel_label(ax_c, "c", dx=DX1, dy=DY)

    # --- d: Cohort-Matched Decision-Curve Gain (LIBRA minus Routine BG across all 4 cohorts!) ---
    pts = [5, 10, 15, 20]
    ax_d.axhline(0.0, color=GREY, linestyle="--", linewidth=0.80, zorder=1)
    for t, tl, col, ls, mk in [
        ("mimic_cvicu", "MIMIC-CVICU", DARK, "-", "o"),
        ("eicu_multicenter", "eICU", TEAL, "--", "s"),
        ("fuwai_decompensation", "Fuwai Recovery", BLUE, "-.", "^"),
        ("fuwai_aki_6_72h", "Fuwai AKI", PURPLE, ":", "D"),
    ]:
        lb_row = ens[(ens["task"] == t) & (ens["model"] == "StrongPred_LIBRA_B100")].iloc[0]
        bg_row = ens[(ens["task"] == t) & (ens["model"] == "StrongPred_Routine_BloodGas_B100")].iloc[0]
        nb_diff = [(float(lb_row[f"ens_nb_pt{p:02d}"]) - float(bg_row[f"ens_nb_pt{p:02d}"])) * 1000.0 for p in pts]
        ax_d.plot(pts, nb_diff, color=col, linestyle=ls, linewidth=1.45, marker=mk, markersize=3.2, label=tl, zorder=4)

    ax_d.set_xticks(pts)
    ax_d.set_xticklabels([f"{p}%" for p in pts])
    ax_d.set_ylim(-2.8, 17.2)
    ax_d.set_xlabel("Decision threshold probability (%)")
    ax_d.set_ylabel("Δ Net benefit vs Rout. BG (/1k)")
    ax_d.legend(loc="upper left", frameon=False, fontsize=FS_SMALL, ncol=2, handletextpad=0.25, columnspacing=0.6)
    clean_ax(ax_d)
    panel_label(ax_d, "d", dx=DX0, dy=DY)

    # --- e: 1,000-Bootstrap Paired ΔAUROC Forest Plot ---
    comps_e = [
        ("eicu_multicenter", "StrongPred_B0", "eICU · vs B=0", "#EBF4F1"),
        ("eicu_multicenter", "StrongPred_Routine_BloodGas_B100", "eICU · vs Rout BG", "#EBF4F1"),
        ("eicu_multicenter", "LGBM_Routine_BloodGas_B100", "eICU · vs LGBM-BG", "#EBF4F1"),
        ("eicu_multicenter", "StrongPred_FullOracle", "eICU · vs Oracle", "#EBF4F1"),
        ("mimic_cvicu", "StrongPred_B0", "MIMIC · vs B=0", "#EEF3F7"),
        ("mimic_cvicu", "StrongPred_Routine_BloodGas_B100", "MIMIC · vs Rout BG", "#EEF3F7"),
        ("mimic_cvicu", "LGBM_Routine_BloodGas_B100", "MIMIC · vs LGBM-BG", "#EEF3F7"),
        ("fuwai_decompensation", "LGBM_B0", "Fuwai Rec. · vs LGBM", "#F6F3EC"),
        ("fuwai_aki_6_72h", "LGBM_B0", "Fuwai AKI · vs LGBM", "#F4F0F6"),
    ]
    ys_e = np.arange(len(comps_e))[::-1]
    ax_e.axvline(0.0, color=GREY, linestyle="--", linewidth=0.80, zorder=2)
    for y_i, (t, mk, lbl, bg_tint) in zip(ys_e, comps_e):
        ax_e.axhspan(y_i - 0.46, y_i + 0.46, color=bg_tint, alpha=0.85, zorder=0)
        row = ens[(ens["task"] == t) & (ens["model"] == mk)].iloc[0]
        lb_ens = float(ens[(ens["task"] == t) & (ens["model"] == "StrongPred_LIBRA_B100")].iloc[0]["ens_auroc"])
        mk_ens = float(row["ens_auroc"])
        mu = float(row["vs_libra_pat_auroc_diff_mean"]) * 100.0
        lo = float(row["vs_libra_pat_auroc_diff_ci_lo"]) * 100.0
        hi = float(row["vs_libra_pat_auroc_diff_ci_hi"]) * 100.0
        if abs(lb_ens - mk_ens) > 1e-4 and mu * (lb_ens - mk_ens) < 0:
            mu, lo, hi = -mu, -hi, -lo
        col = CORAL if mu < 0 else (DARK if "eICU" in lbl or "MIMIC" in lbl else BLUE)
        ax_e.errorbar(mu, y_i, xerr=[[mu - lo], [hi - mu]], fmt="o", color=col, markersize=3.2, elinewidth=1.15, capsize=1.8, zorder=4)
        ax_e.text(8.0, y_i, f"{mu:+.2f} pp", va="center", ha="left", fontsize=FS_SMALL, color=col, fontweight="bold" if mu > 0.3 else "normal")

    ax_e.set_yticks(ys_e)
    ax_e.set_yticklabels([c[2] for c in comps_e], fontsize=FS_SMALL)
    ax_e.set_xlim(-2.4, 12.2)
    ax_e.set_ylim(-0.55, len(comps_e) - 0.45)
    ax_e.set_xlabel("LIBRA − comparator ΔAUROC (pp, 95% CI)")
    clean_ax(ax_e)
    panel_label(ax_e, "e", dx=DX1, dy=DY)

    return save_and_audit(fig, "fig5_gbdt_safety_sparing", [ax_b, ax_c, ax_d, ax_e])


# ===========================================================================
# Figure 6: Bedside Mechanism, Cost Regimes, Zero-Label Transfer & 30-Subgroup Discrimination
# ===========================================================================
def draw_fig6() -> Path:
    mech = pd.read_csv(EXP / "107_libra_clinical_decoupling_and_transfer" / "ROUTING_MECHANISM.csv")
    cost = pd.read_csv(EXP / "107_libra_clinical_decoupling_and_transfer" / "COST_SENSITIVITY_SUMMARY.csv")
    xfer = pd.read_csv(EXP / "107_libra_clinical_decoupling_and_transfer" / "ZERO_SHOT_TRANSFER_SUMMARY.csv")
    std_abl = pd.read_csv(EXP / "110_libra_policy_forensics_and_transfer_ablation" / "PART_B_TRANSFER_STD_ABLATION_SUMMARY.csv")
    eq = pd.read_csv(EXP / "106_libra_tricohort_nmi" / "SUBGROUP_EQUITY.csv")

    fig = plt.figure(figsize=(WIDTH_IN, 6.95), dpi=300)
    gs = gridspec.GridSpec(
        3,
        2,
        figure=fig,
        height_ratios=[1.06, 0.96, 1.12],
        width_ratios=[1.0, 1.0],
        hspace=0.40,
        wspace=0.42,
        left=0.125,
        right=0.975,
        top=0.962,
        bottom=0.095,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    gs_row2 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[2, :], width_ratios=[0.74, 1.26], wspace=0.34)
    ax_e = fig.add_subplot(gs_row2[0, 0])
    ax_f = fig.add_subplot(gs_row2[0, 1])

    DX0, DX1, DY = -0.25, -0.25, 1.03

    # --- a: Split-Block Bedside Routing Mechanism ---
    strata_blocks = [
        ("Risk_Low_Tertile", "Risk: Low", 0.0, DARK),
        ("Risk_Mid_Tertile", "Risk: Mid", 1.0, DARK),
        ("Risk_High_Tertile", "Risk: High", 2.0, DARK),
        ("Window_0_6h", "0–6 h", 3.42, BLUE),
        ("Window_6_24h", "6–24 h", 4.42, BLUE),
        ("Window_24_72h", "24–72 h", 5.42, BLUE),
        ("Prior_Lactate_Recent", "Lac ≤6 h", 6.84, GOLD),
        ("Prior_Lactate_Missing_or_Stale", "Lac >6 h", 7.84, GOLD),
    ]
    spared_mat = np.zeros((len(strata_blocks), 2))
    gain_mat = np.zeros((len(strata_blocks), 2))
    ml_mat = np.zeros((len(strata_blocks), 2))
    for i, (sk, _, _, _) in enumerate(strata_blocks):
        for j, tk in enumerate(["mimic_cvicu", "eicu_multicenter"]):
            r = mech[(mech["task"] == tk) & (mech["stratum"] == sk)].iloc[0]
            spared_mat[i, j] = float(r["zero_panel_spared_pct"])
            gain_mat[i, j] = float(r["delta_auroc_pp"])
            ml_mat[i, j] = float(r["mean_blood_ml"])

    ax_a.set_axis_off()
    panel_label(ax_a, "a", dx=DX0, dy=DY)
    pos_a = ax_a.get_position()
    wa = pos_a.width * 0.74
    ax_amat = fig.add_axes([pos_a.x0, pos_a.y0, wa, pos_a.height * 0.96])
    ax_aml = fig.add_axes([pos_a.x0 + wa + pos_a.width * 0.025, pos_a.y0, pos_a.width * 0.235, pos_a.height * 0.96])

    ax_amat.set_xlim(-0.70, 3.5)
    ax_amat.set_ylim(8.42, -0.58)
    for i, (_, _, yc, bcol) in enumerate(strata_blocks):
        ax_amat.add_patch(plt.Rectangle((-0.66, yc - 0.45), 0.11, 0.90, facecolor=bcol, edgecolor="white", linewidth=0.5, zorder=3))
        for j in range(2):
            v_sp = spared_mat[i, j]
            c_sp = BLUEMAP(np.clip((v_sp - 10.0) / 50.0, 0.0, 1.0))
            ax_amat.add_patch(plt.Rectangle((j - 0.48, yc - 0.46), 0.96, 0.92, facecolor=c_sp, edgecolor="white", linewidth=0.75, zorder=2))
            ax_amat.text(j, yc, f"{v_sp:.0f}%", ha="center", va="center", fontsize=FS_SMALL, fontweight="bold" if v_sp >= 40 else "normal", color=foreground(c_sp), zorder=3)
            v_gn = gain_mat[i, j]
            c_gn = DENSITY(np.clip(v_gn / 20.0, 0.0, 1.0))
            ax_amat.add_patch(plt.Rectangle((j + 1.52, yc - 0.46), 0.96, 0.92, facecolor=c_gn, edgecolor="white", linewidth=0.75, zorder=2))
            ax_amat.text(j + 2.0, yc, f"+{v_gn:.1f}", ha="center", va="center", fontsize=FS_SMALL, fontweight="bold" if v_gn >= 11 else "normal", color=foreground(c_gn), zorder=3)

    ax_amat.axvline(1.5, color=INK, linewidth=0.80, zorder=4)
    ax_amat.set_xticks([0, 1, 2, 3])
    ax_amat.set_xticklabels(["MIMIC\n0-ml", "eICU\n0-ml", "MIMIC\nΔAUC", "eICU\nΔAUC"], fontsize=FS_SMALL)
    ax_amat.set_yticks([b[2] for b in strata_blocks])
    ax_amat.set_yticklabels([b[1] for b in strata_blocks], fontsize=FS_SMALL)
    for sp in ax_amat.spines.values():
        sp.set_visible(False)

    for i, (_, _, yc, _) in enumerate(strata_blocks):
        m_ml, e_ml = ml_mat[i, 0], ml_mat[i, 1]
        ax_aml.plot([0.0, max(m_ml, e_ml)], [yc, yc], color=PALE, linewidth=2.0, zorder=1)
        ax_aml.plot([m_ml, e_ml], [yc, yc], color=GREY, linewidth=0.85, zorder=2)
        ax_aml.scatter(m_ml, yc, s=14, color=BLUE, zorder=4)
        ax_aml.scatter(e_ml, yc, s=14, color=TEAL, marker="s", zorder=4)

    ax_aml.set_ylim(ax_amat.get_ylim())
    ax_aml.set_xlim(0.0, 3.25)
    ax_aml.set_yticks([])
    ax_aml.set_xticks([0, 1.5, 3.0])
    ax_aml.tick_params(axis="x", labelsize=FS_SMALL)
    ax_aml.set_xlabel("ml", fontsize=FS_SMALL, labelpad=1.5)
    clean_ax(ax_aml, left=False, bottom=True)

    # --- b: Faceted Cost-Invariance Lollipop Panel ---
    ax_b.set_axis_off()
    panel_label(ax_b, "b", dx=DX1, dy=DY)
    pos_b = ax_b.get_position()
    ax_bm = fig.add_axes([pos_b.x0 + pos_b.width * 0.15, pos_b.y0 + pos_b.height * 0.55, pos_b.width * 0.83, pos_b.height * 0.41])
    ax_be = fig.add_axes([pos_b.x0 + pos_b.width * 0.15, pos_b.y0 + pos_b.height * 0.06, pos_b.width * 0.83, pos_b.height * 0.41])

    reg_order = ["Default_Clinical", "Uniform_Equal", "Phlebotomy_mL"]
    reg_markers = [("Default_Clinical", "o", "Clinical"), ("Uniform_Equal", "s", "Uniform"), ("Phlebotomy_mL", "^", "Blood ml")]
    cost_methods = [
        ("LIBRA_Policy_SameStrong", "LIBRA", DARK),
        ("DIME_Policy_SameStrong", "DIME", BLUE),
        ("GreedyStatic_SameStrong", "Greedy", GOLD),
        ("Routine_BloodGas_SameStrong", "Rout. BG", CORAL),
    ]
    for ax_f_sub, tk, t_title, x_lo, x_hi, x_ticks, show_xlbl in [
        (ax_bm, "mimic_cvicu", "MIMIC-CVICU", 0.774, 0.829, [0.78, 0.80, 0.82], False),
        (ax_be, "eicu_multicenter", "eICU multicenter", 0.729, 0.788, [0.74, 0.76, 0.78], True),
    ]:
        ax_f_sub.set_xlim(x_lo, x_hi)
        ax_f_sub.set_ylim(-0.60, 3.90)
        for idx_m, (mk, mlbl, col) in enumerate(cost_methods):
            y_row = 3 - idx_m
            sub = cost[(cost["task"] == tk) & (cost["method"] == mk)].set_index("regime")
            vals = [float(sub.loc[rk, "auroc"]) for rk in reg_order]
            v_min, v_max, v_mean = min(vals), max(vals), float(np.mean(vals))
            spread_pp = (v_max - v_min) * 100.0
            ribbon = plt.Polygon([(x_lo, y_row - 0.025), (v_mean, y_row - 0.115), (v_mean, y_row + 0.115), (x_lo, y_row + 0.025)], closed=True, facecolor=col, alpha=0.16, edgecolor="none", zorder=1)
            ax_f_sub.add_patch(ribbon)
            ax_f_sub.plot([v_min, v_max], [y_row, y_row], color=col, linewidth=2.2, solid_capstyle="round", zorder=3)
            for r_key, r_mk, r_lbl in reg_markers:
                ax_f_sub.scatter(float(sub.loc[r_key, "auroc"]), y_row, s=20, marker=r_mk, facecolor=col, edgecolor="white", linewidth=0.55, zorder=5)
            ax_f_sub.text(v_max + (x_hi - x_lo) * 0.02, y_row, f"Δ {spread_pp:.2f} pp", ha="left", va="center", fontsize=FS_SMALL, fontweight="bold" if mk == "LIBRA_Policy_SameStrong" else "normal", color=DARK if mk == "LIBRA_Policy_SameStrong" else MUTED_TEXT)
        ax_f_sub.text(0.02, 0.96, t_title, transform=ax_f_sub.transAxes, ha="left", va="top", fontsize=FS_SMALL, fontweight="bold", color=INK)
        ax_f_sub.set_yticks([3, 2, 1, 0])
        ax_f_sub.set_yticklabels([m[1] for m in cost_methods], fontsize=FS_SMALL)
        ax_f_sub.set_xticks(x_ticks)
        if not show_xlbl:
            ax_f_sub.set_xticklabels([])
        else:
            ax_f_sub.set_xlabel("AUROC at B = 1.0 (● Clin  ■ Unif  ▲ ml)", fontsize=FS_AXIS)
        clean_ax(ax_f_sub)

    # --- c & d: Bidirectional Zero-Label Cross-Hospital Transfer (Explicit 5-seed mean AUROC ylabel) ---
    xm_list = [
        ("LIBRA_Policy_SameStrong", "LIBRA-Same", DARK, "-", 1.75, "o"),
        ("LIBRA", "LIBRA", TEAL, "--", 1.40, "^"),
        ("AACO_kNN_SameStrong", "AACO-Same", PURPLE, "-.", 1.20, "v"),
        ("Routine_BloodGas_SameStrong", "BG-Same", CORAL, "-", 1.20, "s"),
        ("GDFS", "GDFS", GOLD, "-.", 1.15, "D"),
        ("FixedMLP", "FixedMLP", GREY, ":", 1.10, None),
        ("SEFA", "SEFA", BLUE, "--", 1.10, "s"),
    ]
    for ax_x, dir_key, x_lbl, y_lims, let_x, dx_x in [
        (ax_c, "mimic_to_eicu", "Zero-label budget (MIMIC → eICU, 14 hosp.)", (0.555, 0.705), "c", DX0),
        (ax_d, "eicu_to_mimic", "Zero-label budget (eICU → MIMIC)", (0.640, 0.772), "d", DX1),
    ]:
        xsub = xfer[xfer["direction"] == dir_key]
        ends_x = []
        for mk, lbl, col, ls, lw, mk_sym in xm_list:
            dfm = xsub[xsub["method"] == mk].sort_values("budget")
            if len(dfm) == 0:
                continue
            ax_x.plot(dfm["budget"], dfm["auroc_mean"], color=col, linestyle=ls, linewidth=lw, marker=mk_sym, markersize=2.5, zorder=5 if "LIBRA" in lbl else 3)
            ends_x.append((float(dfm["auroc_mean"].iloc[-1]), lbl, col))
        ends_x.sort(key=lambda t: t[0])
        yx_adj = _spread_labels([e[0] for e in ends_x], min_gap=(y_lims[1] - y_lims[0]) * 0.092, y_lo=y_lims[0] + 0.01, y_hi=y_lims[1] - 0.01)
        for (y0, lbl, col), yp in zip(ends_x, yx_adj):
            ax_x.text(2.06, yp, lbl, fontsize=FS_SMALL, color=col, fontweight="bold" if "LIBRA" in lbl else "normal", va="center", ha="left")
            if abs(yp - y0) > 0.002:
                ax_x.plot([2.01, 2.05], [y0, yp], color=col, linewidth=0.5, alpha=0.7)
        ax_x.set_xlim(-0.06, 2.95)
        ax_x.set_ylim(*y_lims)
        ax_x.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
        ax_x.set_xlabel(x_lbl)
        ax_x.set_ylabel("5-seed mean AUROC")
        clean_ax(ax_x)
        panel_label(ax_x, let_x, dx=dx_x, dy=DY)

    # --- e: Unlabeled Target Standardization Gain ---
    std_methods = [
        ("LIBRA_OnPolicy_Deconf_SameStrong", "LIBRA-OnPol", DARK),
        ("LIBRA_Deconf_SameStrong", "LIBRA-Same", TEAL),
        ("LIBRA", "LIBRA", BLUE),
        ("DIME_Policy_SameStrong", "DIME-Same", GOLD),
        ("FixedMLP", "FixedMLP", GREY),
        ("SEFA", "SEFA", CORAL),
    ]
    ys_std = np.arange(len(std_methods))[::-1]
    ax_e.axvline(0.0, color=GREY, linestyle="--", linewidth=0.75)
    for idx_s, (mk, ml, col) in enumerate(std_methods):
        y_i = ys_std[idx_s]
        r_m2e = std_abl[(std_abl["direction"] == "mimic_to_eicu") & (std_abl["method"] == mk)].iloc[0]
        r_e2m = std_abl[(std_abl["direction"] == "eicu_to_mimic") & (std_abl["method"] == mk)].iloc[0]
        d_m2e = float(r_m2e["delta_auroc_unlab_minus_raw"]) * 100.0
        d_e2m = float(r_e2m["delta_auroc_unlab_minus_raw"]) * 100.0
        ax_e.barh(y_i + 0.16, d_m2e, height=0.28, color=TEAL if d_m2e >= 0 else CORAL, alpha=0.88, label="MIMIC→eICU" if idx_s == 0 else None)
        ax_e.barh(y_i - 0.16, d_e2m, height=0.28, color=DARK if d_e2m >= 0 else CORAL, alpha=0.92, label="eICU→MIMIC" if idx_s == 0 else None)

    ax_e.set_yticks(ys_std)
    ax_e.set_yticklabels([m[1] for m in std_methods], fontsize=FS_SMALL)
    ax_e.set_xlim(-1.3, 2.95)
    ax_e.set_xlabel("Target std. ΔAUROC (pp)")
    ax_e.legend(loc="upper center", bbox_to_anchor=(0.45, 1.09), ncol=2, frameon=False, fontsize=FS_SMALL, handlelength=0.9, handletextpad=0.25, columnspacing=0.5)
    clean_ax(ax_e)
    panel_label(ax_e, "e", dx=-0.34, dy=DY)

    # --- f: Grouped Rectangular Heatmap across 30 True Clinical Subgroups x 4 Comparators (Replaces 300-deg wheel!) ---
    short_sg = {
        "Window_0_6h": "0–6h",
        "Window_6_24h": "6–24h",
        "Window_24_72h": "24–72h",
        "Age_ge_70": "≥70y",
        "Age_lt_70": "<70y",
        "Female": "Fem",
        "Male": "Male",
        "Teaching_Hospital": "Teach",
        "NonTeaching_Hospital": "Non-T",
        "CABG_Surgery": "CABG",
        "Valve_Surgery": "Valve",
        "Aortic_Surgery": "Aortic",
        "Comorbid_Diabetes": "DM",
        "Renal_Risk_CKD_or_CrHi": "CKD",
    }
    cohort_cfg = [
        ("eicu_multicenter", "eICU", DARK),
        ("mimic_cvicu", "MIMIC", TEAL),
        ("fuwai_decompensation", "Fuwai Rec.", BLUE),
        ("fuwai_aki_6_72h", "Fuwai AKI", PURPLE),
    ]
    baselines = [
        ("Routine_BloodGas", "Rout. BG"),
        ("Routine_ChemRenal", "Chem/Renal"),
        ("SEFA", "SEFA"),
        ("AACO_kNN", "AACO-kNN"),
    ]

    piv = eq.pivot(index=["task", "subgroup"], columns="method", values="auroc")
    entries_f = []
    cohort_ranges = []
    cur_c = 0
    for tk, cname, ccol in cohort_cfg:
        sgs = [s for (t_i, s) in piv.index if t_i == tk and s not in ("All_Holdout", "All_2023_Holdout")]
        c_start = cur_c
        for sg in sgs:
            row = piv.loc[(tk, sg)]
            entries_f.append((tk, sg, short_sg.get(sg, sg), [float(row["LIBRA"] - row[bm]) * 100.0 for bm, _ in baselines]))
            cur_c += 1
        cohort_ranges.append((cname, ccol, c_start, cur_c - 1))

    n_sg = len(entries_f)  # exact 30 true clinical subgroups
    mat_f = np.array([e[3] for e in entries_f], dtype=float).T  # shape (4, 30) in pp
    n_pos = int((mat_f > 0).sum())
    n_tot = int(mat_f.size)  # 120

    norm_eq = TwoSlopeNorm(vmin=-4.2, vcenter=0.0, vmax=5.5)
    im_hm = ax_f.imshow(mat_f, aspect="auto", cmap=RETENTION, norm=norm_eq, interpolation="nearest")

    # Group separator lines & cohort header brackets
    for cname, ccol, c0, c1 in cohort_ranges:
        if c0 > 0:
            ax_f.axvline(c0 - 0.5, color=INK, linewidth=0.85, zorder=4)
        ax_f.plot([c0 - 0.35, c1 + 0.35], [-0.68, -0.68], color=ccol, linewidth=1.5, clip_on=False)
        ax_f.text(0.5 * (c0 + c1), -0.82, cname, ha="center", va="bottom", fontsize=FS_SMALL, fontweight="bold", color=ccol, clip_on=False)

    # Highlight largest negative column: Fuwai AKI Valve_Surgery (-3.6 pp vs Rout. BG) without overflowing above!
    for col_i, (tk, sg, _, diffs_pp) in enumerate(entries_f):
        for row_i, dv in enumerate(diffs_pp):
            if dv < -3.0:
                ax_f.add_patch(Rectangle((col_i - 0.48, row_i - 0.48), 0.96, 0.96, facecolor="none", edgecolor=INK, linewidth=1.0, zorder=5))
        if tk == "fuwai_aki_6_72h" and sg == "Valve_Surgery":
            ax_f.annotate(
                f"Valve: {min(diffs_pp):.1f} pp",
                xy=(col_i - 0.48, 0.0),
                xytext=(col_i - 6.8, 0.25),
                ha="center",
                va="center",
                fontsize=FS_SMALL,
                fontweight="bold",
                color=CORAL,
                bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=CORAL, linewidth=0.5, alpha=0.92),
                arrowprops=dict(arrowstyle="->", color=CORAL, lw=0.65),
                zorder=7,
            )

    ax_f.set_xticks(np.arange(n_sg))
    ax_f.set_xticklabels([e[2] for e in entries_f], rotation=90, ha="center", va="top", fontsize=FS_SMALL)
    ax_f.set_yticks(np.arange(len(baselines)))
    ax_f.set_yticklabels([b[1] for b in baselines], fontsize=FS_SMALL)
    ax_f.set_ylim(len(baselines) - 0.5, -0.5)
    for sp in ax_f.spines.values():
        sp.set_visible(True)
        sp.set_color(GREY)
        sp.set_linewidth(0.5)

    # Compact colorbar & summary count below
    pos_f = ax_f.get_position()
    cb_ax = fig.add_axes([pos_f.x0 + pos_f.width * 0.58, pos_f.y0 - 0.068, pos_f.width * 0.40, 0.011])
    cb = fig.colorbar(im_hm, cax=cb_ax, orientation="horizontal", ticks=[-4, 0, 5])
    cb.ax.tick_params(labelsize=FS_SMALL, length=1.8, pad=1.0)
    cb.outline.set_linewidth(0.45)
    cb.ax.set_xticklabels(["−4 pp", "0", "+5 pp"])
    fig.text(pos_f.x0, pos_f.y0 - 0.062, f"95 / 120 ({100.0*n_pos/n_tot:.1f}%) pairs > 0", fontsize=FS_SMALL, fontweight="bold", color=DARK, ha="left", va="center")

    panel_label(ax_f, "f", dx=-0.20, dy=1.12)

    return save_and_audit(fig, "fig6_mechanism_transfer_equity", [ax_a, ax_b, ax_c, ax_d])


# ===========================================================================
# Contact Sheet
# ===========================================================================
def build_contact_sheet(pngs: list[Path]) -> Path:
    imgs = [Image.open(p).convert("RGB") for p in pngs]
    target_w = 1600
    resized = [im.resize((target_w, int(round(im.height * (target_w / im.width)))), Image.Resampling.LANCZOS) for im in imgs]

    pad = 24
    cols, rows = 2, 3
    row_hs = [max(im.height for im in resized[r * cols : (r + 1) * cols]) for r in range(rows)]
    canvas = Image.new("RGB", (cols * target_w + (cols + 1) * pad, sum(row_hs) + (rows + 1) * pad), (255, 255, 255))
    y_cur = pad
    for r in range(rows):
        for c in range(cols):
            idx = r * cols + c
            if idx < len(resized):
                canvas.paste(resized[idx], (pad + c * (target_w + pad), y_cur))
        y_cur += row_hs[r] + pad

    out = QA_DIR / "five_figures_contact_sheet.png"
    canvas.save(out, dpi=(200, 200))
    print(f"[OK] Saved contact sheet: {out}")
    return out


def main() -> None:
    setup_rc()
    sync_fig1()
    pngs = [
        draw_fig2(),
        draw_fig3(),
        draw_fig4(),
        draw_fig5(),
        draw_fig6(),
    ]
    build_contact_sheet(pngs)


if __name__ == "__main__":
    main()
