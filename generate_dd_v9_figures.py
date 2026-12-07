"""Generate Digital Discovery (v9) publication figures: 17 cm x <=22 cm canvas, 12 pt bold axis labels,
8 pt ticks/annotations, 7 pt minimal legends, no panel titles (bold outer (a)/(b) tags), full 4-sided
spines, and enlarged metallic 3D ball-and-stick atomic structures."""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, PathPatch, Rectangle
from matplotlib.path import Path as MplPath
import numpy as np
import pandas as pd
from ase.io import read as read_atoms

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from metallic_structure_render import (
    ELEMENTS,
    bonds_for_positions,
    render_metallic,
    sphere,
    unwrap_fragments,
)
try:
    from vasp_analysis import (
        compute_dac_free_energy,
        ideal_gas_thermo,
        parse_poscar,
        parse_vib_outcar,
    )
except ImportError:
    from remote_compute.stage_and_parse_stage5_vib_zpe import (
        compute_dac_free_energy,
        ideal_gas_thermo,
        parse_poscar,
        parse_vib_outcar,
    )

REV = ROOT / "v6_dd_revision_dft"
CRIT = REV / "critical_results_20261206"
S4 = ROOT / "v6_top50_stage4_dft_results"
S5_DECKS = ROOT / "v6_top50_stage5_vib_decks"
S5B = ROOT / "v6_top50_stage5b_pdos_bader_results"
STORY = REV / "manuscript_revision" / "story_revision_20261130"
ANALYSIS = REV / "followup_12h_20261129" / "analysis"
LOB_OLD = REV / "lobster_top5_prerequisites_20261130" / "results"
OUT = ROOT / "figures" / "dd_v9_20261207"
OUT.mkdir(parents=True, exist_ok=True)

CM = 1.0 / 2.54
W_CM = 17.0  # Fixed 17 cm canvas width

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "mathtext.default": "regular",
    "font.size": 8.0,
    "axes.labelsize": 10.0,
    "axes.labelweight": "normal",
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.0,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.75,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
})

BLUE = "#0054A6"
ORANGE = "#D95F02"
TEAL = "#1B9E77"
RED = "#C0392B"
PURPLE = "#6C3483"
GRAY = "#64748B"
INK = "#0F172A"
GRID_C = "#E2E8F0"
DIV_CMAP = LinearSegmentedColormap.from_list("div_dd", ["#1E40AF", "#93C5FD", "#FFFFFF", "#FDBA74", "#9A3412"])
CORR_CMAP = LinearSegmentedColormap.from_list("corr_dd", ["#0054A6", "#FFFFFF", "#C0392B"])


def load_all():
    metrics = json.loads((ROOT / "afm_revision_metrics_20261206.json").read_text(encoding="utf-8"))
    hard = json.loads((ROOT / "dd_hardening_metrics_20261207.json").read_text(encoding="utf-8"))
    metrics["hardening"] = hard
    m1000 = pd.read_csv(ROOT / "v6_master_1000_complete.csv")
    m409 = pd.read_csv(ROOT / "v6_master_4lab_scored.csv")
    rev50 = pd.read_csv(ROOT / "revised_50_afm_and_escaped_r49.csv").set_index("Rank").sort_index()
    base50 = pd.read_csv(STORY / "baseline_geometry_and_thermochemistry.csv").set_index("Rank").sort_index()
    edesc = pd.read_csv(ROOT / "figures" / "individual_reference_style" / "data" / "electronic_descriptors.csv").set_index("Rank")
    for c in edesc.columns:
        rev50[c] = edesc[c]
        base50[c] = edesc[c]
    preds3 = pd.read_csv(REV / "consensus_development_20261130" / "three_model_consensus_selected50.csv").set_index("Rank").sort_index()
    return metrics, m1000, m409, rev50, base50, preds3


def style_ax(ax, grid_axis="both"):
    """Digital Discovery proof style: clean 4-sided box frame, subtle grid, no panel title."""
    for sp in ("top", "right", "bottom", "left"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color("#334155")
        ax.spines[sp].set_linewidth(0.75)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=GRID_C, lw=0.55, alpha=0.8)
    ax.set_axisbelow(True)


def fmt_chem(s: str) -> str:
    """Format plain oxide formulas into crisp Arial mathtext subscripts."""
    for plain, sub in (
        ("Al2O3", "Al$_2$O$_3$"),
        ("CeO2", "CeO$_2$"),
        ("Cr2O3", "Cr$_2$O$_3$"),
        ("Fe2O3", "Fe$_2$O$_3$"),
        ("SiO2", "SiO$_2$"),
        ("SnO2", "SnO$_2$"),
        ("TiO2", "TiO$_2$"),
        ("ZrO2", "ZrO$_2$"),
    ):
        s = s.replace(plain, sub)
    return s


def panel_tag(ax, letter, dx=-0.16, dy=1.04):
    """Bold outer (a), (b), ... panel tag matching Digital Discovery proof (no title above plot)."""
    ax.text(dx, dy, f"({letter})", transform=ax.transAxes,
            fontsize=11.5, fontweight="bold", color=INK, va="bottom", ha="left")
    return ax


def buck_p_h2o_bar(T_K: np.ndarray, rh_pct: float) -> np.ndarray:
    tc = T_K - 273.15
    p_hpa = 6.1121 * np.exp((18.678 - tc / 234.5) * (tc / (257.14 + tc)))
    return (rh_pct / 100.0) * p_hpa * 1e-3


def build_models_and_afm_dft(rev50, base50, preds3):
    """Uniform AFM DFT targets (rev50) and all 6 MLIP model arrays."""
    dft = np.column_stack([
        rev50.dE_CO2_Stage4_kJ.to_numpy(),
        rev50.dE_H2O_Stage4_kJ.to_numpy(),
        rev50.ddE_Selectivity_Stage4_kJ.to_numpy(),
    ])
    models = {
        "Sel. cons.": np.column_stack([base50.dE_CO2_SuperCons4_kJ, base50.dE_H2O_SuperCons4_kJ, base50.ddE_Selectivity_SuperCons4_kJ]),
        "3-mod. mean": np.column_stack([preds3.consensus_CO2_kJ_mol, preds3.consensus_H2O_kJ_mol, preds3.consensus_selectivity_kJ_mol]),
        "MACE r$^2$SCAN": np.column_stack([base50.dE_CO2_MH1_r2scan_kJ, base50.dE_H2O_MH1_r2scan_kJ, base50.ddE_MH1_r2scan_kJ]),
        "SevenNet": np.column_stack([base50.dE_CO2_7Net_i12_odac23_kJ, base50.dE_H2O_7Net_i12_odac23_kJ, base50.dE_CO2_7Net_i12_odac23_kJ - base50.dE_H2O_7Net_i12_odac23_kJ]),
        "Orb-v3": np.column_stack([base50.dE_CO2_Orb_v3_D3_kJ, base50.dE_H2O_Orb_v3_noD3_kJ, base50.dE_CO2_Orb_v3_D3_kJ - base50.dE_H2O_Orb_v3_noD3_kJ]),
        "UMA OMat24": np.column_stack([base50.dE_CO2_UMA_omat_kJ, base50.dE_H2O_UMA_omat_kJ, base50.ddE_UMA_omatD3_kJ]),
    }
    return dft, models


def draw_metallic_panel(ax, atoms, sel_idx, fg_idx, d1, d2, vecs, size=1.75, stick=1.35, pad=0.75):
    """Render an uncropped, auto-framed, high-gloss metallic 3D ball-and-stick structure."""
    d1 = np.asarray(d1, float); d1 /= np.linalg.norm(d1)
    d2 = np.asarray(d2, float); d2 -= np.dot(d2, d1) * d1; d2 /= np.linalg.norm(d2)
    d3 = np.cross(d1, d2)
    xyz = vecs @ np.stack([d1, d2, d3], axis=1)
    syms = atoms.get_chemical_symbols()
    bonds = bonds_for_positions(atoms, vecs, sel_idx)
    render_metallic(ax, xyz, syms, sel_idx, bonds, fg_idx, size=size, stick=stick)
    xs = xyz[sel_idx, 0]; ys = xyz[sel_idx, 1]
    cx, cy = 0.5 * (xs.min() + xs.max()), 0.5 * (ys.min() + ys.max())
    span = max(xs.max() - xs.min(), ys.max() - ys.min()) * 0.5 + pad
    ax.set_xlim(cx - span, cx + span)
    ax.set_ylim(cy - span, cy + span)
    ax.set_aspect("equal")
    ax.axis("off")
    return xyz, cx, cy, span


# ============================================================
# SCHEME 1: MULTI-FIDELITY SCREENING WORKFLOW (17 x 7.5 cm)
# ============================================================
def make_scheme_1(metrics):
    fig, ax = plt.subplots(figsize=(W_CM * CM, 7.5 * CM), dpi=400)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 36)
    ax.axis("off")

    boxes = [
        (1.0,  14.5, 14.8, 19.5, "#EFF6FF", "#1D4ED8", "1. Library",
         "20 oxide slabs\n× 50 modifiers\n= 1,000 interfaces\nMACE r$^2$SCAN\ninitial screen"),
        (17.7, 14.5, 14.8, 19.5, "#F0FDF4", "#15803D", "2. uMLIP Screen",
         "884 H$_2$O eval.\n409 4-MLIP scored\n253 ready\nStrict (47) →\nWidened (59)"),
        (34.4, 14.5, 14.8, 19.5, "#FFF7ED", "#C2410C", "3. DFT (n=50)",
         "Diversity cap\n(4 / 6 per family)\nPBE-D3(BJ)+U\n500 eV, 150 slab\n+ 2 gas triplets"),
        (51.1, 14.5, 14.8, 19.5, "#FAF5FF", "#7E22CE", "4. RRHO Vib.",
         "Site-matched\nHessians (50)\n50 cm$^{-1}$ floor\nSaddle escapes:\nR23, R49 (0 imag)"),
        (67.8, 14.5, 14.8, 19.5, "#FEF2F2", "#B91C1C", "5. Spin & COOP",
         "AFM Cr$_2$O$_3$ (all 4)\nBare ZnO/ZrO$_2$ ΔG\nMod. E$_{\\mathrm{bind}}$ (Top-5)\nLOBSTER 6.0.0\n(spill ≤ 1.74%)"),
        (84.5, 14.5, 14.5, 19.5, "#ECFEFF", "#0E7490", "6. Shortlist",
         "16 selective\nsorbents (298 K,\n400 ppm, 50% RH)\nTop-5 non-mag.:\nR29, R49, R23,\nR50, R12"),
    ]
    for x, y, w, h, fc, ec, head, body in boxes:
        ax.add_patch(FancyBboxPatch((x + 0.25, y - 0.30), w, h, boxstyle="round,pad=0.25,rounding_size=0.8",
                                    fc="#E2E8F0", ec="none", alpha=0.7, zorder=1))
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8", fc=fc, ec=ec, lw=1.15, zorder=2))
        ax.text(x + w / 2, y + h - 1.3, head, ha="center", va="top", fontsize=6.4, fontweight="bold", color=ec, zorder=3)
        ax.text(x + w / 2, y + h / 2 - 1.5, body, ha="center", va="center", fontsize=5.5, color=INK, linespacing=1.26, zorder=3)

    for i in range(len(boxes) - 1):
        x1 = boxes[i][0] + boxes[i][2] + 0.32
        x2 = boxes[i + 1][0] - 0.32
        ax.add_patch(FancyArrowPatch((x1, 24.2), (x2, 24.2), arrowstyle="-|>,head_length=4.0,head_width=2.4",
                                     lw=1.1, color="#334155"))

    ax.add_patch(FancyBboxPatch((1.0, 1.5), 98.0, 9.8, boxstyle="round,pad=0.25,rounding_size=0.7",
                                fc="#F8FAFC", ec="#94A3B8", lw=0.8, ls="--"))
    ax.text(50.0, 6.4,
            "Scope: 50/59 eligible interfaces evaluated by DFT (ZrO$_2$ right-censored at 6/6 cap). uMLIP comparisons carry 10,000-resample\n"
            "paired bootstrap CIs on the uniform AFM DFT cohort (n = 50 / 48 clean). Single-site 400 ppm / 50% RH equilibrium ranking;\n"
            "Top-5 are 0-imaginary-mode non-magnetic minima (3 lower sorbents carry R03 baseline or sub-floor R13/R14 modes).",
            ha="center", va="center", fontsize=5.8, color="#334155", linespacing=1.34)
    fig.savefig(OUT / "Scheme_1_workflow.png", dpi=400, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


# ============================================================
# FIGURE 1: SCREENING LANDSCAPE & F01 SHIFT (17 x 21 cm)
# ============================================================
def _sankey_ribbon(ax, x0, y0_bot, y0_top, x1, y1_bot, y1_top, color, alpha=0.38, zorder=2):
    """Draw a smooth cubic Bezier alluvial flow ribbon connecting two vertical intervals."""
    xm = 0.5 * (x0 + x1)
    verts = [
        (x0, y0_bot),
        (xm, y0_bot), (xm, y1_bot), (x1, y1_bot),
        (x1, y1_top),
        (xm, y1_top), (xm, y0_top), (x0, y0_top),
        (x0, y0_bot),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.LINETO,
        MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.CLOSEPOLY,
    ]
    ax.add_patch(PathPatch(MplPath(verts, codes), facecolor=color, edgecolor="none", alpha=alpha, zorder=zorder))


def make_fig_1(m1000, m409, rev50):
    fig = plt.figure(figsize=(W_CM * CM, 22.8 * CM), dpi=400)
    gs = fig.add_gridspec(4, 1, height_ratios=[0.66, 1.02, 1.50, 1.18], hspace=0.46)

    # (a) & (b) Side-by-side initial MACE CO2 and H2O binding distributions (top row)
    gs_r0 = gs[0, 0].subgridspec(1, 2, wspace=0.34)
    ax = fig.add_subplot(gs_r0[0, 0])
    panel_tag(ax, "a", dx=-0.18, dy=1.06)
    bins_c = np.arange(-290, 101, 20)
    ax.hist(m1000.dE_CO2_MH1_r2scan_kJ, bins=bins_c, weights=np.ones(len(m1000)) * 100 / len(m1000),
            histtype="stepfilled", alpha=0.35, color=PURPLE, label="All (1,000)")
    ax.hist(rev50.dE_CO2_MH1_r2scan_kJ, bins=bins_c, weights=np.ones(len(rev50)) * 100 / len(rev50),
            histtype="step", lw=1.6, color=BLUE, label="DFT (50)")
    ax.set(xlabel="MACE CO$_2$ ΔE (kJ mol$^{-1}$)", ylabel="Share (%)")
    style_ax(ax, "y")
    ax.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    ax = fig.add_subplot(gs_r0[0, 1])
    panel_tag(ax, "b", dx=-0.18, dy=1.06)
    h2o_all = m1000.dE_H2O_MH1_r2scan_kJ.dropna()
    bins_w = np.arange(-240, 61, 15)
    ax.hist(h2o_all, bins=bins_w, weights=np.ones(len(h2o_all)) * 100 / len(h2o_all),
            histtype="stepfilled", alpha=0.35, color=TEAL, label=f"Eval. ({len(h2o_all)})")
    ax.hist(rev50.dE_H2O_MH1_r2scan_kJ, bins=bins_w, weights=np.ones(len(rev50)) * 100 / len(rev50),
            histtype="step", lw=1.6, color=ORANGE, label="DFT (50)")
    ax.set(xlabel="MACE H$_2$O ΔE (kJ mol$^{-1}$)", ylabel="Share (%)")
    style_ax(ax, "y")
    ax.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    # (c) 4-stage Alluvial / Sankey library coverage & uniform-AFM DFT outcomes (1,000 interfaces)
    ax = fig.add_subplot(gs[1, 0])
    panel_tag(ax, "c", dx=-0.02, dy=1.03)
    ax.set_xlim(0.0, 1.09)
    ax.set_ylim(-0.04, 1.54)
    ax.axis("off")

    df_s = m1000.copy()
    def ox_grp(s):
        if any(s.startswith(p) for p in ("ZnO", "ZrO2", "Cr2O3")):
            return "ZnO/ZrO$_2$/Cr$_2$O$_3$"
        if s.startswith("CeO2"):
            return "CeO$_2$"
        if s.startswith("TiO2"):
            return "TiO$_2$"
        if any(s.startswith(p) for p in ("MgO", "Al2O3")):
            return "MgO/Al$_2$O$_3$"
        return "SiO$_2$/SnO$_2$/Fe/Ni"

    def ch_grp(r):
        if r == "Class4_Terrace_Carbonate":
            return "Terrace carb."
        if r == "Class3_Covalent_Carbamate":
            return "Carbamate"
        if r == "Class1_Physisorbed":
            return "Physisorbed"
        return "Other"

    dft_set = set(rev50.System_ID)
    hit_set = set(rev50[rev50.meets_DAC_criteria].System_ID)
    df_s["c1"] = df_s["Slab_ID"].map(ox_grp)
    df_s["c2"] = df_s["Rxn_Class_Win"].map(ch_grp)
    df_s["c3"] = np.where(df_s["dE_CO2_SuperCons4_kJ"].notna(), "4-MLIP scored", "Not cross-scored")
    df_s["c4"] = np.where(df_s["System_ID"].isin(hit_set), "Selective",
                          np.where(df_s["System_ID"].isin(dft_set), "Other DFT", "MLIP-Only"))

    stages = [
        ("c1", 0.23, "1. Oxide\nfamily",
         [("ZnO/ZrO$_2$/Cr$_2$O$_3$", "#1E824C"), ("CeO$_2$", "#D9820B"), ("TiO$_2$", "#2E86C1"),
          ("MgO/Al$_2$O$_3$", "#4B5D6B"), ("SiO$_2$/SnO$_2$/Fe/Ni", "#7D3C98")], 0.042),
        ("c2", 0.45, "2. MLIP\nchannel",
         [("Terrace carb.", "#1B9E77"), ("Carbamate", "#2471A3"),
          ("Other", "#D95F02"), ("Physisorbed", "#94A3B8")], 0.048),
        ("c3", 0.67, "3. Model\nscoring",
         [("4-MLIP scored", "#1B4F72"), ("Not cross-scored", "#AEB6BF")], 0.065),
        ("c4", 0.87, "4. DFT\noutcome",
         [("Selective", "#1E824C"), ("Other DFT", "#D9820B"), ("MLIP-Only", "#D5DBDB")], 0.045),
    ]
    bar_w = 0.017
    node_boxes = {}  # (stage_idx, name) -> (x, y_bot, y_top, color, count)
    total_n = len(df_s)

    for si, (col, xpos, hdr, spec, gap) in enumerate(stages):
        ax.text(xpos, 1.50, hdr, ha="center", va="top", fontsize=8.0, fontweight="bold", color="#1E3A5F", linespacing=1.08)
        counts = df_s[col].value_counts().to_dict()
        usable = 0.96 - gap * (len(spec) - 1)
        y_top = 0.98
        for name, color in spec:
            cnt = int(counts.get(name, 0))
            h = max(0.012, usable * cnt / total_n) if cnt > 0 else 0.0
            y_bot = y_top - h
            node_boxes[(si, name)] = (xpos, y_bot, y_top, color, cnt)
            ax.add_patch(Rectangle((xpos - bar_w / 2, y_bot), bar_w, h, fc=color, ec="#1E293B", lw=0.75, zorder=4))
            y_top = y_bot - gap

    # Draw smooth cubic Bezier ribbons between adjacent stages
    for si in range(len(stages) - 1):
        c_left, _, _, spec_l, _ = stages[si]
        c_right, _, _, spec_r, _ = stages[si + 1]
        l_cur = {name: node_boxes[(si, name)][2] for name, _ in spec_l}
        r_cur = {name: node_boxes[(si + 1, name)][2] for name, _ in spec_r}
        l_scale = {name: (node_boxes[(si, name)][2] - node_boxes[(si, name)][1]) / max(1, node_boxes[(si, name)][4]) for name, _ in spec_l}
        r_scale = {name: (node_boxes[(si + 1, name)][2] - node_boxes[(si + 1, name)][1]) / max(1, node_boxes[(si + 1, name)][4]) for name, _ in spec_r}
        ctab = pd.crosstab(df_s[c_left], df_s[c_right])
        for nl, col_l in spec_l:
            for nr, col_r in spec_r:
                n_flow = int(ctab.loc[nl, nr]) if (nl in ctab.index and nr in ctab.columns) else 0
                if n_flow == 0:
                    continue
                x0 = node_boxes[(si, nl)][0] + bar_w / 2
                x1 = node_boxes[(si + 1, nr)][0] - bar_w / 2
                dy0 = n_flow * l_scale[nl]
                dy1 = n_flow * r_scale[nr]
                r_col = col_r if (si == 2 and nr in ("Selective", "Other DFT")) else col_l
                r_alp = 0.65 if (si == 2 and nr == "Selective") else 0.34
                _sankey_ribbon(ax, x0, l_cur[nl] - dy0, l_cur[nl], x1, r_cur[nr] - dy1, r_cur[nr], r_col, alpha=r_alp)
                l_cur[nl] -= dy0
                r_cur[nr] -= dy1

    # Crisp non-overlapping node labels (8 pt)
    for name, _ in stages[0][3]:
        x, yb, yt, _, cnt = node_boxes[(0, name)]
        ax.text(x - bar_w / 2 - 0.012, 0.5 * (yb + yt), f"{name} ({cnt})", ha="right", va="center", fontsize=7.6, color=INK)
    for name, _ in stages[1][3]:
        x, yb, yt, _, cnt = node_boxes[(1, name)]
        if name == "Other":
            ax.text(x + bar_w / 2 + 0.012, 0.5 * (yb + yt), f"{name} ({cnt})", ha="left", va="center",
                    fontsize=7.2, color="#9A3412", fontweight="bold",
                    bbox=dict(fc="#FFFFFF", ec="none", alpha=0.88, pad=0.8), zorder=7)
        elif name == "Physisorbed":
            ax.text(x, 0.5 * (yb + yt), f"{name} ({cnt})", ha="center", va="center", fontsize=7.3, color=INK,
                    bbox=dict(fc="#FFFFFF", ec="none", alpha=0.88, pad=1.0), zorder=6)
        else:
            ax.text(x, yt + 0.018, f"{name} ({cnt})", ha="center", va="bottom", fontsize=7.3, color=INK,
                    bbox=dict(fc="#FFFFFF", ec="none", alpha=0.88, pad=1.0), zorder=6)
    for name, _ in stages[2][3]:
        x, yb, yt, _, cnt = node_boxes[(2, name)]
        ax.text(x, yt + 0.016, f"{name} ({cnt})", ha="center", va="bottom", fontsize=7.3, color=INK,
                bbox=dict(fc="#FFFFFF", ec="none", alpha=0.86, pad=1.0), zorder=6)
    for name, _ in stages[3][3]:
        x, yb, yt, _, cnt = node_boxes[(3, name)]
        yc = 0.5 * (yb + yt)
        if name == "Selective":
            yc += 0.048
        elif name == "Other DFT":
            yc -= 0.035
        ax.text(x + bar_w / 2 + 0.012, yc, f"{name} ({cnt})", ha="left", va="center",
                fontsize=7.8, fontweight="bold" if name == "Selective" else "normal",
                color="#14532D" if name == "Selective" else INK)

    # (d) 20x49 bare-vs-modifier shift heatmap (equal height to panel e)
    ax = fig.add_subplot(gs[2, 0])
    panel_tag(ax, "d", dx=-0.10, dy=1.06)
    f01 = m1000[m1000.Modifier_ID == "F01_Bare"].set_index("Slab_ID")["ddE_MH1_r2scan_kJ"]
    non_bare = m1000[m1000.Modifier_ID != "F01_Bare"].copy()
    non_bare["ddE_gain_vs_bare"] = non_bare["ddE_MH1_r2scan_kJ"] - non_bare["Slab_ID"].map(f01)

    mods = non_bare[["Modifier_ID", "Mod_Class"]].drop_duplicates()
    groups = {"Hydroxide": "Ctrl", "Hydrate": "Ctrl", "Cooperative_Pair": "Pair",
              "Cyclic_Diamine": "Diam./Poly", "Diamine": "Diam./Poly", "Polyamine": "Diam./Poly",
              "Alkanolamine": "Alkanol.", "Amino_Acid": "Amino", "Phosphonate": "Phos."}
    mods["family"] = mods.Mod_Class.map(groups).fillna("Other")
    fams = ["Ctrl", "Pair", "Diam./Poly", "Alkanol.", "Amino", "Phos.", "Other"]
    mods["family"] = pd.Categorical(mods.family, categories=fams, ordered=True)
    mods = mods.sort_values(["family", "Modifier_ID"])

    mat = non_bare.pivot(index="Slab_ID", columns="Modifier_ID", values="ddE_gain_vs_bare").loc[:, mods.Modifier_ID]
    cmap_hm = DIV_CMAP.copy()
    cmap_hm.set_bad("#F1F5F9")
    im = ax.imshow(mat.to_numpy(), aspect="auto", cmap=cmap_hm, norm=TwoSlopeNorm(vmin=-120, vcenter=0, vmax=120))
    x = -0.5
    for fname, blk in mods.groupby("family", observed=True, sort=True):
        n = len(blk)
        ax.axvline(x, c="white", lw=0.7)
        ax.text(x + n / 2, 1.015, fname, ha="center", va="bottom", transform=ax.get_xaxis_transform(), fontsize=7.0, fontweight="bold")
        x += n
    ax.set_yticks(range(20), [fmt_chem(s.rsplit("_", 1)[0]) for s in mat.index], fontsize=6.4)
    ax.set_xticks(range(0, 49, 4), [c.split("_")[0] for c in mat.columns[::4]], fontsize=7.0)
    ax.set(xlabel="Modifier ID (F02–F50)", ylabel="Oxide slab")

    hits = rev50[(rev50.dG_CO2 < 0) & (rev50.ddG_DAC < 0)]
    hits_f = hits[hits.Modifier_ID.isin(mat.columns)]
    ax.scatter([mat.columns.get_loc(k) for k in hits_f.Modifier_ID],
               [mat.index.get_loc(k) for k in hits_f.Slab_ID],
               s=42, marker="*", fc="#FACC15", ec="#111827", lw=0.7, label="Selective (16)", zorder=5)
    cb = fig.colorbar(im, ax=ax, pad=0.015, extend="both")
    cb.set_label("ΔΔE(mod) − ΔΔE(F01) (kJ mol$^{-1}$)", fontsize=9.5, fontweight="normal")
    cb.ax.tick_params(labelsize=8.0)
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", framealpha=0.92, edgecolor="#CBD5E1")

    # (e) FULL-WIDTH 409-scored consensus screening window (strict 47 / widened +12; equal height to heatmap)
    ax = fig.add_subplot(gs[3, 0])
    panel_tag(ax, "e", dx=-0.10, dy=1.05)
    scored = m1000.dE_CO2_SuperCons4_kJ.notna()
    base_mask = (m1000.N_Mod > 0) & m1000.Ready_For_4Lab_Score.eq(True) & scored
    strict = base_mask & m1000.dE_CO2_SuperCons4_kJ.between(-105, -34) & m1000.ddE_Selectivity_SuperCons4_kJ.le(18) & m1000.Spread_4Lab_CO2_kJ.le(28)
    wide = base_mask & m1000.dE_CO2_SuperCons4_kJ.between(-108, -32) & m1000.ddE_Selectivity_SuperCons4_kJ.le(22) & m1000.Spread_4Lab_CO2_kJ.le(35)
    for mask, col, mk, sz, alpha, lbl in [
        (scored & ~wide, "#94A3B8", "o", 15, 0.72, "Other (350)"),
        (strict, BLUE, "o", 26, 0.95, "Strict (47)"),
        (wide & ~strict, ORANGE, "D", 28, 0.95, "Widened (+12)"),
    ]:
        sub = m1000[mask]
        ax.scatter(sub.dE_CO2_SuperCons4_kJ, sub.ddE_Selectivity_SuperCons4_kJ,
                   s=sz, marker=mk, c=col, alpha=alpha, edgecolors="none", label=lbl, zorder=3)
    ax.plot([-108, -108, -32, -32], [-110, 22, 22, -110], c=ORANGE, ls="--", lw=1.0, zorder=2)
    ax.plot([-105, -105, -34, -34], [-110, 18, 18, -110], c=BLUE, ls=":", lw=1.1, zorder=2)
    ax.set(xlim=(-160, 85), ylim=(-110, 128),
           xlabel="Consensus CO$_2$ ΔE (kJ mol$^{-1}$)", ylabel="Cons. ΔΔE (kJ mol$^{-1}$)")
    style_ax(ax)
    ax.legend(loc="upper right", ncol=3, frameon=True, facecolor="#FFFFFF", framealpha=0.92, edgecolor="#CBD5E1")

    fig.savefig(OUT / "Fig_1_screening_landscape.png", dpi=400, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


# ============================================================
# FIGURE 2: MLIP ERRORS (UNIFORM AFM TARGETS) & METALLIC FAILURE STRUCTURES (17 x 22 cm)
# ============================================================
def make_fig_2(metrics, rev50, base50, preds3):
    dft, models = build_models_and_afm_dft(rev50, base50, preds3)
    dft_co2, dft_h2o, dft_dde = dft[:, 0], dft[:, 1], dft[:, 2]
    keys = list(models.keys())
    mnames = ["Sel.", "3-mod.", "MACE", "7Net", "Orb-v3", "UMA"]

    fig = plt.figure(figsize=(W_CM * CM, 22.0 * CM), dpi=400)
    gs = fig.add_gridspec(4, 2, height_ratios=[0.95, 0.95, 1.25, 0.95], hspace=0.54, wspace=0.40)

    # (a) Parity on uniform AFM DFT targets
    ax = fig.add_subplot(gs[0, 0])
    panel_tag(ax, "a", dx=0.0, dy=1.04)
    est = models["Sel. cons."][:, 2]
    ax.plot([-100, 170], [-100, 170], "--", c=GRAY, lw=0.85)
    ax.fill_between([-100, 170], [-115, 155], [-85, 185], color="#DBEAFE", alpha=0.55)
    ax.scatter(dft_dde, est, s=20, c=BLUE, ec="white", lw=0.35, zorder=3)
    for rk, off in [(7, (-24, -13)), (20, (-22, 8)), (37, (-22, -12))]:
        x, y = dft_dde[rk - 1], est[rk - 1]
        ax.scatter(x, y, s=34, marker="D", c=RED, ec="white", lw=0.45, zorder=4)
        ax.annotate(f"R{rk:02d}", (x, y), xytext=off, textcoords="offset points", fontsize=8.0, fontweight="bold")
    ax.set(xlim=(-95, 170), ylim=(-95, 170), xlabel="DFT ΔΔE (kJ mol$^{-1}$)", ylabel="ML ΔΔE (kJ mol$^{-1}$)")
    style_ax(ax)

    # (b) Separated MaxAE by target
    ax = fig.add_subplot(gs[0, 1])
    panel_tag(ax, "b", dx=0.0, dy=1.04)
    xx = np.arange(len(keys))
    w = 0.25
    for j, (tname, c) in enumerate(zip(["CO$_2$", "H$_2$O", "ΔΔE"], [BLUE, TEAL, RED])):
        maxes = [np.abs(models[k][:, j] - dft[:, j]).max() for k in keys]
        ax.bar(xx + (j - 1) * w, maxes, w, color=c, label=tname, alpha=0.9)
    ax.set_xticks(xx, mnames, fontsize=7.5, rotation=20, ha="right")
    ax.set(ylabel="MaxAE (kJ mol$^{-1}$)", ylim=(0, 200))
    ax.legend(loc="upper left", ncol=3, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    style_ax(ax, "y")

    # (c) CO2 residual vs AFM DFT showing selection-window slope (all50 vs excl R20)
    ax = fig.add_subplot(gs[1, 0])
    panel_tag(ax, "c", dx=0.0, dy=1.04)
    res_co2 = models["Sel. cons."][:, 0] - dft_co2
    sl = metrics["bootstrap_cis"]["co2_residual_slopes"]
    ax.axhline(0, c=GRAY, ls="--", lw=0.85)
    ax.scatter(dft_co2, res_co2, s=20, c=BLUE, ec="white", lw=0.35, zorder=3)
    xs_all = np.linspace(dft_co2.min(), dft_co2.max(), 60)
    xs_n20 = np.linspace(dft_co2.min(), dft_co2[np.arange(50) != 19].max(), 60)
    ax.plot(xs_all, sl["ols_all50"] * xs_all + sl["intercept_all50"], c=RED, lw=1.2, label=f"All 50 ({sl['ols_all50']:.2f})")
    ax.plot(xs_n20, sl["ols_excl_R20"] * xs_n20 + sl["intercept_excl_R20"], c=TEAL, ls="--", lw=1.2, label=f"−R20 ({sl['ols_excl_R20']:.2f})")
    ax.scatter(dft_co2[19], res_co2[19], s=36, marker="D", c=RED, ec="white", zorder=4)
    ax.annotate("R20 (−127)", (dft_co2[19], res_co2[19]), xytext=(-52, 6), textcoords="offset points", fontsize=8.0, fontweight="bold", color=RED)
    ax.scatter(dft_co2[46], res_co2[46], s=34, marker="D", c=ORANGE, ec="white", zorder=4)
    ax.annotate("R47 (+26)", (dft_co2[46], res_co2[46]), xytext=(10, 12), textcoords="offset points", fontsize=8.0, fontweight="bold", color=ORANGE)
    ax.set(xlim=(-155, 55), ylim=(-145, 65), xlabel="DFT CO$_2$ ΔE (kJ mol$^{-1}$)", ylabel="ML − DFT (kJ mol$^{-1}$)")
    ax.legend(loc="lower left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    style_ax(ax)

    # (d) Joint MAE across n=50, n=48 (clean AFM), n=47 (-R07)
    ax = fig.add_subplot(gs[1, 1])
    panel_tag(ax, "d", dx=0.0, dy=1.04)
    idx48 = rev50.index[rev50.Clean_Hamiltonian].to_numpy() - 1
    idx47 = rev50.index[rev50.Clean_Hamiltonian & (rev50.index != 7)].to_numpy() - 1
    for s_i, (slbl, sidx, c) in enumerate([("n=50", np.arange(50), BLUE), ("n=48", idx48, TEAL), ("n=47 (−R07)", idx47, ORANGE)]):
        jmaes = [np.mean(np.abs(models[k][sidx] - dft[sidx])) for k in keys]
        ax.bar(xx + (s_i - 1) * 0.25, jmaes, 0.24, color=c, label=slbl)
    ax.set_xticks(xx, mnames, fontsize=7.5, rotation=20, ha="right")
    ax.set(ylabel="Joint MAE (kJ mol$^{-1}$)", ylim=(0, 26.5))
    ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    style_ax(ax, "y")

    # (e) FULL-WIDTH ENLARGED metallic 3D ball-and-stick failure structures (R07 & R20)
    gs_e = gs[2, :].subgridspec(1, 4, wspace=0.04)
    e_specs = [
        (7, "h2o", "MLIP", "R07 H$_2$O (ML)"),
        (7, "h2o", "DFT", "R07 H$_2$O (DFT)"),
        (20, "host", "MLIP", "R20 Host (ML)"),
        (20, "host", "DFT", "R20 Host (DFT)"),
    ]
    for col_i, (rk, sp, src, lbl) in enumerate(e_specs):
        ax = fig.add_subplot(gs_e[0, col_i])
        if col_i == 0:
            panel_tag(ax, "e", dx=-0.16, dy=1.03)
        sid = rev50.loc[rk, "System_ID"]
        if src == "DFT":
            atoms = read_atoms(str(S4 / f"Rank_{rk:02d}_{sid}" / sp / "CONTCAR"))
        else:
            fn = "POSCAR_host" if sp == "host" else f"POSCAR_{sp}_win"
            atoms = read_atoms(str(ROOT / "v6_poscars_top50_cache" / sid / fn))
        syms = atoms.get_chemical_symbols()
        ads = []
        if sp == "h2o":
            for sym, cnt in (("O", 1), ("H", 2)):
                idx = np.where(np.asarray(syms) == sym)[0]
                ads.extend(idx[-cnt:].tolist())
            ctr = ads[0]
        else:
            ctr = 27 if 27 < len(syms) else [i for i, s in enumerate(syms) if s == "H"][-1]
        vecs, _ = unwrap_fragments(atoms, ctr)
        sel = [i for i, v in enumerate(vecs) if np.linalg.norm(v) < 3.9 or i in ads]
        fg = set(ads) if sp != "host" else {ctr}
        xyz, cx, cy, span = draw_metallic_panel(
            ax, atoms, sel, fg, [0.84, 0.54, 0.0], [-0.18, 0.28, 0.94], vecs, size=1.85, stick=1.35, pad=0.85
        )
        ax.text(0.5, 0.02, lbl, transform=ax.transAxes, ha="center", va="bottom",
                fontsize=8.0, fontweight="bold", color=INK,
                bbox=dict(fc="#FFFFFF", ec="#CBD5E1", lw=0.6, pad=1.5, alpha=0.92), zorder=1100)
        if rk == 20 and sp == "host":
            for ai, (dx_f, dy_f) in [(6, (-0.72, -0.58)), (12, (0.72, -0.45)), (27, (0.0, 0.78))]:
                if ai < len(syms):
                    ax.annotate(f"{syms[ai]}{ai+1}", xyz[ai, :2], xytext=(cx + dx_f * span, cy + dy_f * span),
                                fontsize=7.5, fontweight="bold", ha="center", va="center", zorder=1100,
                                bbox=dict(fc="#FFFFFF", ec="#475569", lw=0.55, pad=1.0),
                                arrowprops=dict(arrowstyle="->", color=INK, lw=0.85))

    # (f) CO2 |error| by oxide family: individual points + mean + non-negative bootstrap 95% CIs (n>=3)
    ax = fig.add_subplot(gs[3, :])
    panel_tag(ax, "f", dx=0.0, dy=1.04)
    ox_col = rev50["Slab_ID"].apply(lambda s: re.split(r"[-(]", s, maxsplit=1)[0])
    df_ox = pd.DataFrame({"Oxide": ox_col, "err": np.abs(models["Sel. cons."][:, 0] - dft_co2)})
    order_ox = df_ox.groupby("Oxide")["err"].mean().sort_values(ascending=False).index.tolist()
    rng = np.random.default_rng(7)
    xx_ox = np.arange(len(order_ox))
    for i_ox, ox in enumerate(order_ox):
        vals = df_ox[df_ox.Oxide == ox]["err"].to_numpy()
        jit = np.linspace(-0.14, 0.14, len(vals)) if len(vals) > 1 else np.array([0.0])
        ax.scatter(np.full(len(vals), i_ox) + jit, vals, s=22, c=BLUE, alpha=0.72, ec="white", lw=0.35, zorder=3)
        mu = float(vals.mean())
        ax.hlines(mu, i_ox - 0.25, i_ox + 0.25, colors=RED, lw=1.8, zorder=4)
        if len(vals) >= 3:
            bs = [rng.choice(vals, size=len(vals), replace=True).mean() for _ in range(2000)]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            ax.vlines(i_ox, max(0.0, lo), hi, colors=RED, lw=1.1, zorder=4)
    lbls_ox = [f"{fmt_chem(ox)}\n(n={int((df_ox.Oxide==ox).sum())})" for ox in order_ox]
    ax.set_xticks(xx_ox, lbls_ox, fontsize=7.5)
    ax.set(ylim=(-3, 138), ylabel="CO$_2$ |Error| (kJ mol$^{-1}$)")
    ax.annotate("R20 (127)", (order_ox.index("CeO2"), 126.9), xytext=(8, -6), textcoords="offset points",
                fontsize=7.8, fontweight="bold", color=RED)
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=BLUE, ms=5, label="System |err|"),
        Line2D([0], [0], color=RED, lw=1.6, label="Mean & 95% CI (n≥3)"),
    ]
    ax.legend(handles=handles, loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    style_ax(ax, "y")

    fig.savefig(OUT / "Fig_2_mlip_errors.png", dpi=400, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


# ============================================================
# FIGURE 3: BENCHMARK RANKING & BOOTSTRAP CIs ON AFM TARGETS (17 x 16 cm)
# ============================================================
def make_fig_3(metrics, rev50, base50, preds3):
    dft, models = build_models_and_afm_dft(rev50, base50, preds3)
    dft_dde = dft[:, 2]
    keys = list(models.keys())
    mnames = ["Sel.", "3-mod.", "MACE", "7Net", "Orb-v3", "UMA"]
    boot = metrics["bootstrap_cis"]

    fig = plt.figure(figsize=(W_CM * CM, 16.0 * CM), dpi=400)
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.38)

    # (a) MAE + bootstrap 95% CI on uniform AFM targets
    ax = fig.add_subplot(gs[0, 0])
    panel_tag(ax, "a", dx=-0.22, dy=1.05)
    rng = np.random.default_rng(123)
    xx = np.arange(len(keys))
    w = 0.25
    for j, (tname, c) in enumerate(zip(["CO$_2$", "H$_2$O", "ΔΔE"], [BLUE, TEAL, ORANGE])):
        means, lo_e, hi_e = [], [], []
        for k in keys:
            ae = np.abs(models[k][:, j] - dft[:, j])
            mu = ae.mean()
            bs = [ae[rng.integers(0, 50, 50)].mean() for _ in range(2000)]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            means.append(mu); lo_e.append(mu - lo); hi_e.append(hi - mu)
        ax.bar(xx + (j - 1) * w, means, w, yerr=[lo_e, hi_e], capsize=2, color=c, alpha=0.88,
               error_kw={"lw": 0.75}, label=tname)
    ax.set_xticks(xx, mnames, fontsize=7.5, rotation=20, ha="right")
    ax.set(ylim=(0, 34.5), ylabel="MAE (kJ mol$^{-1}$)")
    ax.legend(loc="upper left", ncol=3, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    style_ax(ax, "y")

    # (b) Precision-Recall AP
    ax = fig.add_subplot(gs[0, 1])
    panel_tag(ax, "b", dx=-0.22, dy=1.05)
    pos = dft_dde < 0
    for k, c, ls in [("Sel. cons.", BLUE, "-"), ("3-mod. mean", TEAL, "--"), ("MACE r$^2$SCAN", PURPLE, "-."),
                     ("SevenNet", ORANGE, ":"), ("Orb-v3", "#0EA5E9", "-"), ("UMA OMat24", RED, "-")]:
        ord_i = np.argsort(models[k][:, 2])
        tp = np.cumsum(pos[ord_i])
        rec = tp / pos.sum()
        prec = tp / np.arange(1, 51)
        ap = float(np.sum(prec * pos[ord_i]) / pos.sum())
        short = k.replace(" mean", "").replace(" OMat24", "").replace(" r$^2$SCAN", "")
        ax.step(rec, prec, where="post", lw=1.35, c=c, ls=ls, label=f"{short} ({ap:.3f})")
    ax.axhline(pos.mean(), c=GRAY, ls=":", lw=0.8)
    ax.set(xlim=(0, 1.02), ylim=(0.45, 1.04), xlabel="Recall", ylabel="Precision")
    ax.legend(loc="lower left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    style_ax(ax)

    # (c) Paired bootstrap 95% CIs separated by units: ΔMAE (kJ/mol, top) vs ΔAP (dimensionless, bottom)
    gs_c = gs[1, 0].subgridspec(2, 1, height_ratios=[3.6, 1.35], hspace=0.58)
    pd_ci = boot["paired_diff_selection_minus_3model"]
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    panel_tag(ax_c1, "c", dx=-0.26, dy=1.08)
    mae_items = [
        ("ΔMAE CO$_2$", pd_ci["dMAE_CO2"]),
        ("ΔMAE H$_2$O", pd_ci["dMAE_H2O"]),
        ("ΔMAE ΔΔE", pd_ci["dMAE_ddE"]),
        ("ΔJoint MAE", pd_ci["dMAE_joint"]),
    ]
    ys = np.arange(len(mae_items))
    ax_c1.axvline(0, c=INK, ls="--", lw=0.85)
    for y, (lbl, rec) in enumerate(mae_items):
        m_d = rec["mean_diff"]
        lo, hi = rec["ci95"]
        col = RED if (lo > 0 or hi < 0) else BLUE
        ax_c1.errorbar(m_d, y, xerr=[[m_d - lo], [hi - m_d]], fmt="o", ms=4.5, c=col, capsize=3, lw=1.3)
    ax_c1.set_yticks(ys, [x[0] for x in mae_items], fontsize=7.8)
    ax_c1.invert_yaxis()
    ax_c1.set(xlim=(-1.5, 4.2), xlabel="Sel. − 3-mod. ΔMAE (kJ mol$^{-1}$)")
    style_ax(ax_c1, "x")

    ax_c2 = fig.add_subplot(gs_c[1, 0])
    ap_rec = pd_ci["dAP"]
    m_ap = ap_rec["mean_diff"]; lo_ap, hi_ap = ap_rec["ci95"]
    ax_c2.axvline(0, c=INK, ls="--", lw=0.85)
    ax_c2.errorbar(m_ap, 0, xerr=[[m_ap - lo_ap], [hi_ap - m_ap]], fmt="o", ms=4.5, c=BLUE, capsize=3, lw=1.3)
    ax_c2.set_yticks([0], ["ΔAP"], fontsize=7.8)
    ax_c2.set(xlim=(-0.050, 0.030), ylim=(-0.6, 0.6), xlabel="Sel. − 3-mod. ΔAP (dimensionless)")
    style_ax(ax_c2, "x")

    # (d) BOTH |CO2 error| (top, showing R20=127!) and |ΔΔE error| (bottom, showing R07=154) vs spread sigma
    gs_d = gs[1, 1].subgridspec(2, 1, hspace=0.52)
    sig = base50.Spread_4Lab_CO2_kJ.to_numpy()
    abs_co2 = np.abs(models["Sel. cons."][:, 0] - dft[:, 0])
    abs_dde = np.abs(models["Sel. cons."][:, 2] - dft_dde)

    ax_d1 = fig.add_subplot(gs_d[0, 0])
    panel_tag(ax_d1, "d", dx=-0.26, dy=1.10)
    ax_d1.scatter(sig, abs_co2, s=16, c=BLUE, alpha=0.82, ec="white", lw=0.3, zorder=3)
    for rk, off in [(20, (7, -4)), (37, (6, 4))]:
        ax_d1.scatter(sig[rk - 1], abs_co2[rk - 1], s=30, marker="D", c=RED, ec="white", zorder=4)
        ax_d1.annotate(f"R{rk:02d}", (sig[rk - 1], abs_co2[rk - 1]), xytext=off, textcoords="offset points",
                       fontsize=7.5, fontweight="bold", color=RED)
    ax_d1.set_ylabel("|CO$_2$ err.|\n(kJ mol$^{-1}$)", fontsize=8.8)
    ax_d1.set(ylim=(-6, 150))
    ax_d1.set_xticklabels([])
    style_ax(ax_d1)

    ax_d2 = fig.add_subplot(gs_d[1, 0])
    ax_d2.scatter(sig, abs_dde, s=16, c=BLUE, alpha=0.82, ec="white", lw=0.3, zorder=3)
    for rk, off in [(7, (-28, -8)), (20, (-14, 24)), (37, (6, 4))]:
        ax_d2.scatter(sig[rk - 1], abs_dde[rk - 1], s=30, marker="D", c=RED, ec="white", zorder=4)
        ap = dict(arrowstyle="-", color=RED, lw=0.65) if rk == 20 else None
        ax_d2.annotate(f"R{rk:02d}", (sig[rk - 1], abs_dde[rk - 1]), xytext=off, textcoords="offset points",
                       fontsize=7.5, fontweight="bold", color=RED, arrowprops=ap)
    ax_d2.set_ylabel("|ΔΔE err.|\n(kJ mol$^{-1}$)", fontsize=8.8)
    ax_d2.set(xlabel="CO$_2$ spread σ (kJ mol$^{-1}$)", ylim=(-6, 178))
    style_ax(ax_d2)

    fig.savefig(OUT / "Fig_3_benchmark_ranking.png", dpi=400, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


# ============================================================
# FIGURE 4: DFT ENERGETICS, 16 SELECTIVE SORBENTS, MOTIFS, MODIFIERS (17 x 21 cm)
# ============================================================
def make_fig_4(metrics, rev50):
    fig = plt.figure(figsize=(W_CM * CM, 21.0 * CM), dpi=400)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.05, 1.0, 0.90], hspace=0.44, wspace=0.38)

    # (a) dG_CO2 vs dG_H2O
    ax = fig.add_subplot(gs[0, 0])
    panel_tag(ax, "a", dx=-0.22, dy=1.04)
    hits = rev50[rev50.meets_DAC_criteria]
    non = rev50[~rev50.meets_DAC_criteria]
    ax.fill_between([-75, 0], [-75, 0], [50, 50], color="#DCFCE7", alpha=0.55, zorder=0)
    ax.plot([-75, 60], [-75, 60], "--", c=GRAY, lw=0.85)
    ax.axvline(0, c=GRAY, ls=":", lw=0.8); ax.axhline(0, c=GRAY, ls=":", lw=0.8)
    ax.scatter(non.dG_CO2, non.dG_H2O, s=18, c="#94A3B8", alpha=0.75, label="Non-sel. (34)")
    ax.scatter(hits.dG_CO2, hits.dG_H2O, s=30, c=BLUE, ec="white", lw=0.35, label="Selective (16)", zorder=3)
    top5 = [29, 49, 23, 50, 12]
    ax.scatter(rev50.loc[top5, "dG_CO2"], rev50.loc[top5, "dG_H2O"], s=58, marker="*", c="#FACC15", ec=INK, lw=0.6, label="Top-5", zorder=4)
    ax.annotate("R07 (+154)", (rev50.loc[7, "dG_CO2"], rev50.loc[7, "dG_H2O"]), xytext=(-44, 6),
                textcoords="offset points", fontsize=7.5, fontweight="bold", color=RED)
    ax.set(xlim=(-72, 120), ylim=(-95, 38), xlabel="CO$_2$ ΔG (kJ mol$^{-1}$)", ylabel="H$_2$O ΔG (kJ mol$^{-1}$)")
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    style_ax(ax)

    # (b) 16 DAC hits bar chart
    ax = fig.add_subplot(gs[0, 1])
    panel_tag(ax, "b", dx=-0.24, dy=1.04)
    hs = hits.sort_values("ddG_DAC")
    ys = np.arange(len(hs))
    cols = [BLUE if r in top5 else (RED if r in (36, 46, 47, 48) else TEAL) for r in hs.index]
    ax.barh(ys, hs.ddG_DAC, color=cols, height=0.68)
    ax.axvline(0, c=INK, lw=0.8)
    ax.set_yticks(ys, [f"R{r:02d}{'*' if r in (36,46,47,48) else ''}" for r in hs.index], fontsize=7.2)
    ax.invert_yaxis()
    ax.set(xlim=(-38, 1.5), xlabel="ΔΔG (kJ mol$^{-1}$)")
    ax.legend(handles=[
        Line2D([0], [0], color=BLUE, lw=4.5, label="Top-5"),
        Line2D([0], [0], color=RED, lw=4.5, label="Cr$_2$O$_3$ AFM*"),
        Line2D([0], [0], color=TEAL, lw=4.5, label="Other sel."),
    ], loc="lower left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    style_ax(ax, "x")

    # (c) Binding motifs (n=48 clean cohort)
    ax = fig.add_subplot(gs[1, 0])
    panel_tag(ax, "c", dx=-0.22, dy=1.04)
    ctrl = rev50[rev50.Clean_Hamiltonian].copy()
    order_m = ["carbonate/bicarbonate", "bent/activated", "carbamate", "physisorbed"]
    short_m = ["Carb./\nbicarb.\n(19)", "Bent/\nact.\n(4)", "Carba-\nmate\n(23)", "Physi-\nsorbed\n(2)"]
    data_m = [ctrl[ctrl.co2_class == m].ddG_DAC.to_numpy() for m in order_m]
    ax.boxplot(data_m, positions=range(4), widths=0.46, patch_artist=True,
               boxprops=dict(fc="#EFF6FF", ec=BLUE, lw=0.9),
               medianprops=dict(color=INK, lw=1.8), showfliers=False)
    for i_m, vals in enumerate(data_m):
        jit = np.linspace(-0.12, 0.12, len(vals)) if len(vals) > 1 else np.array([0.0])
        ax.scatter(np.full(len(vals), i_m) + jit, vals, s=16, c=ORANGE, alpha=0.85, zorder=4)
    ax.axhline(0, c=GRAY, ls="--", lw=0.8)
    ax.annotate("R07 (+154)", (2.0, 154), xytext=(-46, -12), textcoords="offset points", fontsize=7.5, fontweight="bold", color=RED)
    ax.set_xticks(range(4), short_m, fontsize=7.5)
    ax.set(ylim=(-42, 168), ylabel="ΔΔG (kJ mol$^{-1}$)")
    style_ax(ax, "y")

    # (d) Modifier classes: individual points + median line ONLY when n>=3 (mark n=1 explicitly)
    ax = fig.add_subplot(gs[1, 1])
    panel_tag(ax, "d", dx=-0.28, dy=1.04)
    grp_map = {"Alkanolamine": "Alkanolamine", "Diamine": "Diamine", "Polyamine": "Polyamine",
               "Cyclic_Diamine": "Cyclic diam.", "Amino_Acid": "Amino acid",
               "Cooperative_Pair": "Paired", "Hydroxide": "Hydroxide", "Hydrate": "Hydrate*",
               "Catechol_Amine": "Catechol*", "Heterocycle": "Heterocycle*", "Amidine": "Amidine"}
    ctrl["mc"] = ctrl.Mod_Class.map(grp_map).fillna("Other")
    order_c = ctrl.groupby("mc")["ddG_DAC"].median().sort_values().index.tolist()
    for iy, cname in enumerate(order_c):
        vals = ctrl[ctrl.mc == cname]["ddG_DAC"].to_numpy()
        col_pt = BLUE if np.median(vals) < 0 else ORANGE
        ax.scatter(vals, np.full(len(vals), iy), s=22, c=col_pt, alpha=0.85, ec="white", lw=0.3, zorder=3)
        if len(vals) >= 3:
            ax.vlines(np.median(vals), iy - 0.30, iy + 0.30, colors=INK, lw=1.8, zorder=4)
    ax.axvline(0, c=GRAY, ls="--", lw=0.8)
    lbls_c = [f"{c} ({int((ctrl.mc==c).sum())})" for c in order_c]
    ax.set_yticks(range(len(order_c)), lbls_c, fontsize=7.0)
    ax.invert_yaxis()
    ax.set(xlim=(-40, 82), xlabel="ΔΔG (kJ mol$^{-1}$)")
    ax.legend(handles=[Line2D([0], [0], color=INK, lw=1.8, label="Median (n≥3)")],
              loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    style_ax(ax, "x")

    # (e) Signed thermodynamic waterfall for R29 CO2 vs H2O
    ax = fig.add_subplot(gs[2, :])
    panel_tag(ax, "e", dx=-0.10, dy=1.05)
    r29 = rev50.loc[29]
    terms = ["ΔE$_{\\mathrm{elec}}$", "ΔZPE", "ΔH$_{\\mathrm{therm}}$", "−TΔS", "ΔG$_{\\mathrm{ads}}$"]
    co2_v = [r29.dE_CO2_Stage4_kJ, r29.dZPE_CO2, r29.dH_corr_CO2 - r29.dZPE_CO2, r29.dG_corr_CO2 - r29.dH_corr_CO2, r29.dG_CO2]
    h2o_v = [r29.dE_H2O_Stage4_kJ, r29.dZPE_H2O, r29.dH_corr_H2O - r29.dZPE_H2O, r29.dG_corr_H2O - r29.dH_corr_H2O, r29.dG_H2O]
    x_w = np.arange(len(terms))
    ax.bar(x_w - 0.18, co2_v, 0.34, color=BLUE, label="R29 CO$_2$")
    ax.bar(x_w + 0.18, h2o_v, 0.34, color=TEAL, label="R29 H$_2$O")
    for xi, (vc, vw) in enumerate(zip(co2_v, h2o_v)):
        ax.text(xi - 0.18, vc + (4 if vc >= 0 else -11), f"{vc:+.1f}", ha="center", fontsize=7.2, fontweight="bold", color=BLUE)
        ax.text(xi + 0.18, vw + (4 if vw >= 0 else -11), f"{vw:+.1f}", ha="center", fontsize=7.2, fontweight="bold", color=TEAL)
    ax.axhline(0, c=INK, lw=0.8)
    ax.set_xticks(x_w, terms, fontsize=8.0)
    ax.set(ylim=(-138, 86), ylabel="Energy (kJ mol$^{-1}$)")
    ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    style_ax(ax, "y")

    fig.savefig(OUT / "Fig_4_dft_energetics.png", dpi=400, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


# ============================================================
# FIGURE 5: ENLARGED TOP-5 METALLIC 3D STRUCTURES + THERMO + BARE dG (17 x 22 cm)
# ============================================================
def make_fig_5(metrics, rev50):
    fig = plt.figure(figsize=(W_CM * CM, 22.0 * CM), dpi=400)
    gs = fig.add_gridspec(3, 3, height_ratios=[1.15, 1.15, 1.10], hspace=0.34, wspace=0.28)

    top5 = [
        (29, "R29  ZnO / DBN",        [0.92, 0.39, 0.0],  [-0.14, 0.33, 0.93]),
        (49, "R49  ZrO$_2$ / MEA",       [0.82, 0.57, 0.0],  [-0.18, 0.26, 0.95]),
        (23, "R23  ZnO / Piperazine", [0.45, 0.89, 0.0],  [-0.31, 0.16, 0.94]),
        (50, "R50  ZrO$_2$ / DETA",      [0.72, 0.69, 0.0],  [-0.22, 0.23, 0.95]),
        (12, "R12  ZrO$_2$ / EDA",       [0.55, 0.84, 0.0],  [-0.28, 0.18, 0.94]),
    ]
    ct = metrics["top5_contacts_and_tcross"]

    # (a) 2x3 grid of BIG uncropped metallic 3D ball-and-stick structures + Element key in cell (1,2)
    positions_a = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)]
    for idx_t, ((rk, lbl, d1, d2), (gr, gc)) in enumerate(zip(top5, positions_a)):
        ax = fig.add_subplot(gs[gr, gc])
        if idx_t == 0:
            panel_tag(ax, "a", dx=-0.12, dy=1.02)
        sid = rev50.loc[rk, "System_ID"]
        co2_path = (CRIT / "r49_co2_escape_relax" / "CONTCAR") if rk == 49 else (S4 / f"Rank_{rk:02d}_{sid}" / "co2" / "CONTCAR")
        atoms = read_atoms(str(co2_path))
        syms = np.array(atoms.get_chemical_symbols())
        c_ads = int(np.where(syms == "C")[0][-1])
        o_ads = [int(x) for x in np.where(syms == "O")[0][-2:]]
        ads_set = {c_ads, *o_ads}
        vecs, frags = unwrap_fragments(atoms, c_ads)
        dmat = atoms.get_all_distances(mic=True)
        # Include full modifier fragment(s) + top slab layers within 5.5 A of CO2 or modifier
        mod_atoms = [i for i, s in enumerate(syms) if s in ("C", "N", "H") and i != c_ads]
        mod_o = [i for i, s in enumerate(syms) if s == "O" and i not in ads_set and any(dmat[i, j] < 1.6 for j in mod_atoms)]
        mod_set = set(mod_atoms + mod_o)
        # Keep top slab atoms near CO2 or modifier (z above slab midplane)
        z_mid = np.median(atoms.positions[:, 2]) - 0.6
        slab_keep = [
            i for i in range(len(atoms))
            if i not in ads_set and i not in mod_set
            and atoms.positions[i, 2] >= z_mid
            and (np.linalg.norm(vecs[i]) < 5.6 or min(np.linalg.norm(vecs[i] - vecs[m]) for m in mod_set) < 3.4)
        ]
        sel = sorted(ads_set | mod_set | set(slab_keep))
        xyz, cx, cy, span = draw_metallic_panel(ax, atoms, sel, ads_set, d1, d2, vecs, size=1.80, stick=1.35, pad=0.85)
        # Draw dashed contact line between closest CO2 atom and modifier atom
        pair_str = ct[f"R{rk}"]["min_co2_mod_pair"]
        a_id, b_id = [int(re.findall(r"\d+", tok)[0]) - 1 for tok in pair_str.split("–")]
        if a_id in sel and b_id in sel:
            ax.plot([xyz[a_id, 0], xyz[b_id, 0]], [xyz[a_id, 1], xyz[b_id, 1]],
                    ls="--", color="#B45309", lw=1.1, zorder=1050)
        # Clean compact label at top & contact distance at bottom
        ax.text(0.5, 0.99, lbl, transform=ax.transAxes, ha="center", va="top",
                fontsize=8.0, fontweight="bold", color=INK,
                bbox=dict(fc="#FFFFFF", ec="#CBD5E1", lw=0.6, pad=1.6, alpha=0.92), zorder=1100)
        dist_val = ct[f"R{rk}"]["min_co2_mod_dist_A"]
        ax.text(0.5, 0.02, f"CO$_2$···mod: {dist_val:.2f} Å", transform=ax.transAxes, ha="center", va="bottom",
                fontsize=7.5, fontweight="bold", color="#92400E" if dist_val < 3.0 else "#334155",
                bbox=dict(fc="#FFFBEB" if dist_val < 3.0 else "#F8FAFC", ec="#CBD5E1", lw=0.5, pad=1.3, alpha=0.92), zorder=1100)

    # Cell (1, 2): Dedicated metallic element legend & structural key
    ax_k = fig.add_subplot(gs[1, 2])
    ax_k.set_xlim(0, 10); ax_k.set_ylim(0, 10); ax_k.axis("off")
    ax_k.add_patch(FancyBboxPatch((0.5, 0.5), 9.0, 9.0, boxstyle="round,pad=0.2,rounding_size=0.5",
                                  fc="#F8FAFC", ec="#CBD5E1", lw=0.8))
    ax_k.text(5.0, 8.9, "Atomic Key", ha="center", va="top", fontsize=9.0, fontweight="bold", color=INK)
    elem_list = [("Zn", "Zn (slab)"), ("Zr", "Zr (slab)"), ("O", "O (slab / CO$_2$)"),
                 ("C", "C (CO$_2$ / mod.)"), ("N", "N (amine)"), ("H", "H (modifier)")]
    for idx_e, (el, desc) in enumerate(elem_list):
        col, rad = ELEMENTS[el]
        yy = 7.7 - idx_e * 1.05
        r_d = rad * 1.40
        ax_k.imshow(sphere(col), extent=(1.7 - r_d, 1.7 + r_d, yy - r_d, yy + r_d), interpolation="bilinear", zorder=5)
        ax_k.text(2.55, yy, desc, va="center", ha="left", fontsize=7.8, color=INK)
    ax_k.plot([1.2, 2.2], [1.25, 1.25], ls="--", color="#B45309", lw=1.2)
    ax_k.text(2.55, 1.25, "Min CO$_2$···mod", va="center", ha="left", fontsize=7.5, color="#92400E", fontweight="bold")

    # Bottom row with generous wspace so 10 pt y-labels never collide
    gs_bot = gs[2, :].subgridspec(1, 3, width_ratios=[1.18, 1.02, 0.90], wspace=0.44)

    # (b) Branched competitive adsorption free-energy levels (H2O* <- * + gases -> CO2*)
    ax = fig.add_subplot(gs_bot[0, 0])
    panel_tag(ax, "b", dx=-0.26, dy=1.06)
    t5_ids = [29, 49, 23, 50, 12]
    lead_cols = [BLUE, ORANGE, TEAL, PURPLE, RED]
    step_x = np.array([0.0, 1.0, 2.0])
    w_plat = 0.25
    ax.axhline(0, c=GRAY, ls=":", lw=0.75)
    # Shared gas + bare/functionalized host reference plateau at center (0.0 kJ/mol)
    ax.plot([1.0 - w_plat, 1.0 + w_plat], [0.0, 0.0], c=INK, lw=2.2, zorder=5)
    for rk, col in zip(t5_ids, lead_cols):
        gh = float(rev50.loc[rk, "dG_H2O"])
        gc = float(rev50.loc[rk, "dG_CO2"])
        ddg = float(rev50.loc[rk, "ddG_DAC"])
        # Branched dashed connectors from * + gases (0.0) left to H2O* and right to CO2*
        ax.plot([1.0 - w_plat, 0.0 + w_plat], [0.0, gh], ls="--", lw=0.80, c=col, alpha=0.75, zorder=2)
        ax.plot([1.0 + w_plat, 2.0 - w_plat], [0.0, gc], ls="--", lw=0.80, c=col, alpha=0.75, zorder=2)
        # Solid equilibrium adsorption plateaus
        ax.plot([0.0 - w_plat, 0.0 + w_plat], [gh, gh], c=col, lw=2.1, zorder=4)
        ax.plot([2.0 - w_plat, 2.0 + w_plat], [gc, gc], c=col, lw=2.1, zorder=4,
                label=f"R{rk} ({ddg:.1f})")
    ax.set_xticks(step_x, ["H$_2$O*", "* + gases", "CO$_2$*"], fontsize=7.6)
    ax.set(xlim=(-0.44, 2.44), ylim=(-50, 27), xlabel="Adsorption state", ylabel="Relative ΔG (kJ mol$^{-1}$)")
    ax.legend(loc="upper center", ncol=2, fontsize=5.8, columnspacing=0.9, handlelength=1.0,
              title="Lead (ΔΔG, kJ mol$^{-1}$)", title_fontsize=6.0,
              frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    style_ax(ax, "y")

    # (c) Buck (1996) T-sweep showing exact 418-487 K crossovers
    ax = fig.add_subplot(gs_bot[0, 1])
    panel_tag(ax, "c", dx=-0.28, dy=1.06)
    Ts = np.linspace(275, 515, 49)
    gc_p = parse_poscar(S4 / "Gas_CO2" / "CONTCAR")
    gc_f = parse_vib_outcar(S5_DECKS / "Gas_CO2_vib" / "OUTCAR")["real_cm1"]
    def te(p: Path): return float(re.findall(r"free\s+energy\s+TOTEN\s*=\s*([-\d.E+]+)", p.read_text(errors="ignore"))[-1])
    e_gc = te(S4 / "Gas_CO2" / "OUTCAR")
    for rk, col in zip(t5_ids, [BLUE, ORANGE, TEAL, PURPLE, RED]):
        sid = rev50.loc[rk, "System_ID"]
        eh = te(S4 / f"Rank_{rk:02d}_{sid}" / "host" / "OUTCAR")
        ec = te((CRIT / "r49_co2_escape_relax" / "OUTCAR") if rk == 49 else (S4 / f"Rank_{rk:02d}_{sid}" / "co2" / "OUTCAR"))
        fh = parse_vib_outcar(S5_DECKS / f"Rank_{rk:02d}_{sid}" / "host_vib" / "OUTCAR")["real_cm1"]
        fc = parse_vib_outcar((CRIT / "r49_co2_escape_vib" / "OUTCAR") if rk == 49 else (S5_DECKS / f"Rank_{rk:02d}_{sid}" / "co2_vib" / "OUTCAR"))["real_cm1"]
        dgs = [compute_dac_free_energy(ec, eh, e_gc, fc, fh, ideal_gas_thermo(gc_p, gc_f, "linear", 2, T=float(T), p_bar=0.0004), T=float(T))["dG_ads_kJ"] for T in Ts]
        ax.plot(Ts, dgs, lw=1.4, c=col, label=f"R{rk} ({ct[f'R{rk}']['T_cross_400ppm_K']:.0f}K)")
    ax.axhline(0, c=INK, ls="--", lw=0.85)
    ax.axvline(298.15, c=GRAY, ls=":", lw=0.8)
    ax.set(xlim=(275, 515), ylim=(-50, 22), xlabel="T (K)", ylabel="CO$_2$ ΔG (kJ mol$^{-1}$)")
    ax.legend(loc="lower right", ncol=1, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    style_ax(ax)

    # (d) Bare vs modifier-grafted separate CO2 and H2O ΔG (shows H2O stays nearly invariant while CO2 deepens)
    ax = fig.add_subplot(gs_bot[0, 2])
    panel_tag(ax, "d", dx=-0.28, dy=1.06)
    bare = metrics["bare_oxide_thermochemistry"]
    lbls_d = ["Bare ZnO", "R29", "R23", "Bare ZrO$_2$", "R49", "R50", "R12"]
    co2_d = [bare["bare_zno"]["dG_CO2_kJ"], rev50.loc[29, "dG_CO2"], rev50.loc[23, "dG_CO2"],
             bare["bare_zro2"]["dG_CO2_kJ"], rev50.loc[49, "dG_CO2"], rev50.loc[50, "dG_CO2"], rev50.loc[12, "dG_CO2"]]
    h2o_d = [bare["bare_zno"]["dG_H2O_kJ"], rev50.loc[29, "dG_H2O"], rev50.loc[23, "dG_H2O"],
             bare["bare_zro2"]["dG_H2O_kJ"], rev50.loc[49, "dG_H2O"], rev50.loc[50, "dG_H2O"], rev50.loc[12, "dG_H2O"]]
    xd = np.arange(len(lbls_d))
    ax.bar(xd - 0.19, co2_d, 0.36, color=BLUE, label="CO$_2$ ΔG")
    ax.bar(xd + 0.19, h2o_d, 0.36, color=ORANGE, label="H$_2$O ΔG")
    ax.axvline(2.5, c=GRAY, ls=":", lw=0.8)
    ax.axhline(0, c=INK, lw=0.8)
    ax.set_xticks(xd, lbls_d, fontsize=6.6, rotation=32, ha="right")
    ax.set(ylim=(-49, 8), ylabel="ΔG (kJ mol$^{-1}$)")
    ax.legend(loc="lower right", ncol=1, fontsize=5.8, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    style_ax(ax, "y")

    fig.savefig(OUT / "Fig_5_top5_structures_thermo.png", dpi=400, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


# ============================================================
# FIGURE 6 & FIGURE S4: SPIN-RESOLVED PDOS, 10-90% BANDS, BADER Δn_e, & COOP
# ============================================================
def parse_coopcar_curves(path: Path, pair_indices: list[int]):
    """Read energy grid and spin-summed pCOOP curves for 1-based interaction indices."""
    lines = path.read_text(errors="ignore").splitlines()
    hdr = lines[1].split()
    n_int, n_spin, n_pts = int(hdr[0]), int(hdr[1]), int(hdr[2])
    start = 2 + n_int
    data = np.loadtxt(lines[start:start + n_pts])
    e = data[:, 0]
    out = np.zeros_like(e)
    for idx1 in pair_indices:
        col_up = 1 + 2 * idx1
        out += data[:, col_up]
        if n_spin == 2:
            col_dn = 1 + 2 * n_int + 2 * idx1
            out += data[:, col_dn]
    return e, out


def _find_lob_idx(icohp_path: Path, pair_str: str) -> int:
    a, b = pair_str.split("–")
    for line in icohp_path.read_text(errors="ignore").splitlines():
        ps = line.split()
        if len(ps) >= 7 and ps[0].isdigit() and {ps[1], ps[2]} == {a, b}:
            return int(ps[0])
    raise KeyError(f"Pair {pair_str} not found in {icohp_path}")


def parse_vasp_doscar_atoms(doscar_path: Path):
    """Parse VASP lm-decomposed closed-shell (9 orbital cols/atom) DOSCAR."""
    with doscar_path.open("r", encoding="utf-8", errors="ignore") as f:
        nat = int(f.readline().split()[0])
        for _ in range(4):
            f.readline()
        hdr = f.readline().split()
        nedos, efermi = int(hdr[2]), float(hdr[3])
        for _ in range(nedos):
            f.readline()
        E = None
        blocks = []
        for _ in range(nat):
            f.readline()
            rows = [[float(x) for x in f.readline().split()] for _ in range(nedos)]
            arr = np.asarray(rows, dtype=float)
            if E is None:
                E = arr[:, 0] - efermi
            blocks.append(arr[:, 1:])
    return E, blocks


def parse_bader_acf(acf_path: Path) -> np.ndarray:
    """Read net Bader valence electron counts (n_e) from Henkelman ACF.dat."""
    vals = []
    for line in acf_path.read_text(errors="ignore").splitlines():
        ps = line.split()
        if len(ps) >= 5 and ps[0].isdigit():
            vals.append(float(ps[4]))
    return np.asarray(vals, dtype=float)


def _occ_quantiles(E: np.ndarray, dos: np.ndarray, e_lo: float = -10.0, e_hi: float = 0.0):
    """Return 10th, 50th (median), and 90th percentiles of PDOS weight in [e_lo, e_hi]."""
    m = (E >= e_lo) & (E <= e_hi)
    ee = E[m]
    ww = np.maximum(dos[m], 0.0)
    cdf = np.cumsum(ww)
    cdf /= cdf[-1]
    return tuple(float(v) for v in np.interp([0.10, 0.50, 0.90], cdf, ee))


def load_elec_system(rk: int, sid: str, lob_co2_dir: Path, metrics: dict) -> dict:
    """Load real DOSCAR PDOS, Henkelman Bader ACF delta_n_e, geometry, and LOBSTER COOP."""
    lob = metrics["lobster_suite"]
    rkey = f"R{rk}"
    rdir = S5B / f"Rank_{rk:02d}_{sid}"
    pos_h = read_atoms(str(rdir / "host_pdos" / "POSCAR"))
    pos_c = read_atoms(str(rdir / "co2_pdos" / "POSCAR"))
    syms_h = pos_h.get_chemical_symbols()
    syms_c = pos_c.get_chemical_symbols()

    c_ads = [i for i, s in enumerate(syms_c) if s == "C"][-1]
    o_ads = [i for i, s in enumerate(syms_c) if s == "O"][-2:]
    co2_idx0 = [c_ads, o_ads[0], o_ads[1]]
    host_map = [i for i in range(len(syms_c)) if i not in co2_idx0]
    if [syms_c[i] for i in host_map] != syms_h:
        raise ValueError(f"Host atom alignment mismatch for {rkey}")

    acf_h = parse_bader_acf(rdir / "host_pdos" / "ACF.dat")
    acf_c = parse_bader_acf(rdir / "co2_pdos" / "ACF.dat")
    gas_acf = parse_bader_acf(S5B / "Gas_CO2_pdos" / "ACF.dat")
    dn_e = np.zeros(len(syms_c), dtype=float)
    for j, ci in enumerate(host_map):
        dn_e[ci] = acf_c[ci] - acf_h[j]
    for k, ci in enumerate(co2_idx0):
        dn_e[ci] = acf_c[ci] - gas_acf[k]
    q_co2 = -float(np.sum(dn_e[co2_idx0]))

    # Active O_surf and M atoms from verified LOBSTER pairs
    cs_pair = lob["co2_bound"][rkey]["C_Osurf"]["pair"]
    c_tag = f"C{c_ads + 1}"
    a, b = cs_pair.split("–")
    o_surf_tag = b if a == c_tag else a
    o_surf_c = int(re.findall(r"\d+", o_surf_tag)[0]) - 1
    o_surf_h = host_map.index(o_surf_c)

    m_tags = []
    for mp in lob["co2_bound"][rkey]["M_Oads"]:
        ma, mb = mp["pair"].split("–")
        mt = ma if ma.startswith(("Zn", "Zr")) else mb
        if mt not in m_tags:
            m_tags.append(mt)
    m_c_list = [int(re.findall(r"\d+", t)[0]) - 1 for t in m_tags]
    m_h_list = [host_map.index(i) for i in m_c_list]

    Eh, bh = parse_vasp_doscar_atoms(rdir / "host_pdos" / "DOSCAR")
    Ec, bc = parse_vasp_doscar_atoms(rdir / "co2_pdos" / "DOSCAR")
    o_surf_clean = bh[o_surf_h][:, 1:4].sum(axis=1)
    o_surf_ads = bc[o_surf_c][:, 1:4].sum(axis=1)
    md_clean = sum(bh[j][:, 4:9].sum(axis=1) for j in m_h_list) / len(m_h_list)
    md_ads = sum(bc[i][:, 4:9].sum(axis=1) for i in m_c_list) / len(m_c_list)
    co2_2p = sum(bc[i][:, 1:4].sum(axis=1) for i in co2_idx0)

    # Occupied [-10.0, 0.0] eV 10-50-90% PDOS weight bands
    q_o_clean = _occ_quantiles(Eh, o_surf_clean)
    q_o_ads = _occ_quantiles(Ec, o_surf_ads)
    q_m_clean = _occ_quantiles(Eh, md_clean)
    q_m_ads = _occ_quantiles(Ec, md_ads)

    # Spin-summed LOBSTER pCOOP curves (CO2 C-Osurf, M-Oads; plus H2O surface channels)
    ic_path = lob_co2_dir / "ICOHPLIST.lobster"
    ecoop, y_cs = parse_coopcar_curves(lob_co2_dir / "COOPCAR.lobster", [_find_lob_idx(ic_path, cs_pair)])
    _, y_m = parse_coopcar_curves(
        lob_co2_dir / "COOPCAR.lobster",
        [_find_lob_idx(ic_path, m["pair"]) for m in lob["co2_bound"][rkey]["M_Oads"]],
    )
    dw = CRIT / f"{rkey.lower()}_h2o_lobster"
    idxs_w = (
        [_find_lob_idx(dw / "ICOHPLIST.lobster", x["pair"]) for x in lob["h2o_bound"][rkey]["M_Oh2o_lobster"]]
        + [_find_lob_idx(dw / "ICOHPLIST.lobster", x["pair"]) for x in lob["h2o_bound"][rkey]["H_bonds"]]
    )
    ew, y_w = parse_coopcar_curves(dw / "COOPCAR.lobster", idxs_w)

    occ_anti = metrics["hardening"]["lobster_occ_coop_bonding_antibonding"][rkey]
    return dict(
        rk=rk, pos_c=pos_c, syms_c=syms_c, co2_idx0=co2_idx0, o_surf_c=o_surf_c, m_c_list=m_c_list,
        dn_e=dn_e, q_co2=q_co2, Eh=Eh, Ec=Ec,
        o_surf_clean=o_surf_clean, o_surf_ads=o_surf_ads, md_clean=md_clean, md_ads=md_ads, co2_2p=co2_2p,
        q_o_clean=q_o_clean, q_o_ads=q_o_ads, q_m_clean=q_m_clean, q_m_ads=q_m_ads,
        ecoop=ecoop, y_cs=y_cs, y_m=y_m, ew=ew, y_w=y_w, occ_anti=occ_anti,
    )


def draw_elec_bonding_row(fig, gs_row, panel_letter: str, title_pill: str, metal_lbl: str, d: dict, view_d1, view_d2):
    """Render adsorption-native 3-column electronic structure & bonding row."""
    gs_c = gs_row.subgridspec(1, 3, width_ratios=[0.96, 1.38, 1.00], wspace=0.35)
    m_sym = "Zn" if "Zn" in metal_lbl else "Zr"

    # ---- Column 0: Closed-shell positive-only PDOS (no artificial spin-mirror) ----
    ax0 = fig.add_subplot(gs_c[0, 0])
    panel_tag(ax0, panel_letter, dx=-0.32, dy=1.03)
    mc = (d["Ec"] >= -10.5) & (d["Ec"] <= 4.4)
    mh = (d["Eh"] >= -10.5) & (d["Eh"] <= 4.4)
    ec, eh = d["Ec"][mc], d["Eh"][mh]
    oc = d["o_surf_clean"][mh]
    oa = d["o_surf_ads"][mc]
    c2 = 0.5 * d["co2_2p"][mc]  # scaled x0.5 to sit cleanly beside O_surf 2p

    ax0.plot(oc, eh, c=GRAY, ls="--", lw=0.85, label="Clean O$_{\\mathrm{surf}}$ 2p")
    ax0.plot(oa, ec, c=BLUE, lw=1.05, label="CO$_2$* O$_{\\mathrm{surf}}$ 2p")
    ax0.fill_betweenx(ec, 0.0, oa, color=BLUE, alpha=0.11, lw=0)
    ax0.plot(c2, ec, c=ORANGE, lw=0.95, label="CO$_2$* CO$_2$ 2p")
    ax0.fill_betweenx(ec, 0.0, c2, color=ORANGE, alpha=0.11, lw=0)
    ax0.axhline(0, c=INK, ls=":", lw=0.75)
    xmax = max(6.8, float(np.ceil(max(oc.max(), oa.max(), c2.max()) * 1.15)))
    ax0.set(xlim=(0.0, xmax), ylim=(-10.5, 4.4), xlabel="PDOS (states eV$^{-1}$)", ylabel="E − E$_{\\mathrm{F}}$ (eV)")
    ax0.text(0.96, 0.03, "CO$_2$ 2p ×0.5", transform=ax0.transAxes, fontsize=6.0, color=ORANGE,
             ha="right", va="bottom", bbox=dict(fc="#FFFFFF", ec="none", alpha=0.84, pad=0.4))
    leg0 = ax0.legend(title=title_pill, title_fontsize=6.2, loc="upper center", bbox_to_anchor=(0.50, 0.985),
                      fontsize=5.4, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1",
                      handlelength=1.1, borderpad=0.25, labelspacing=0.22)
    leg0.get_title().set_fontweight("bold")
    style_ax(ax0, "y")

    # ---- Column 1: 10-90% occ. bands + enlarged local 3D cluster + real Bader Δn_e + CO2 2p trace ----
    ax1 = fig.add_subplot(gs_c[0, 1])
    for sp in ("top", "right", "bottom"):
        ax1.spines[sp].set_visible(False)
    ax1.spines["left"].set_visible(True)
    ax1.spines["left"].set_color("#334155")
    ax1.spines["left"].set_linewidth(0.75)
    ax1.set_xlim(0.0, 6.8)
    ax1.set_ylim(-14.8, 6.6)
    ax1.set_yticks([-10, -8, -6, -4, -2, 0, 2, 4])
    ax1.set_xticks([])
    ax1.set_ylabel("E − E$_{\\mathrm{F}}$ (eV)")
    ax1.set_xlabel("Bands: 10–90% occ. PDOS; ticks: median\nCO$_2$ 2p normalized", fontsize=8.0)
    ax1.axhline(0, c=GRAY, ls="--", lw=0.75, zorder=1)
    ax1.text(6.65, 0.28, "E$_{\\mathrm{F}}$", fontsize=7.6, fontweight="bold", color=INK, ha="right", va="bottom")

    band_specs = [
        (0.68, d["q_o_clean"], "#C7D2FE", "#4338CA", "clean"),
        (1.52, d["q_o_ads"],   "#FBCFE8", "#9D174D", "CO$_2$*"),
        (2.58, d["q_m_clean"], "#E2E8F0", "#475569", "clean"),
        (3.42, d["q_m_ads"],   "#FED7AA", "#C2410C", "CO$_2$*"),
    ]
    bw = 0.48
    for bx, (q10, q50, q90), face_col, edge_col, st_lbl in band_specs:
        ax1.add_patch(Rectangle((bx - bw / 2, q10), bw, q90 - q10, fc=face_col, ec=edge_col,
                                lw=0.75, hatch="////", zorder=3))
        ax1.plot([bx - bw / 2, bx + bw / 2], [q50, q50], c=INK, lw=1.4, zorder=4)
        ax1.text(bx, 0.25, st_lbl, ha="center", va="bottom", fontsize=5.8, color=INK)
    ax1.text(1.10, 1.05, "O$_{\\mathrm{surf}}$ 2p", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=INK)
    ax1.text(3.00, 1.05, metal_lbl, ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=INK)

    # Normalized CO2 2p vertical trace on right side in [-10.5, 3.0] eV
    mc_tr = (d["Ec"] >= -10.5) & (d["Ec"] <= 3.0)
    ec_tr = d["Ec"][mc_tr]
    c2_norm = d["co2_2p"][mc_tr] / max(float(d["co2_2p"][mc_tr].max()), 1e-9)
    ax1.plot(4.95 + 1.40 * c2_norm, ec_tr, c=ORANGE, lw=0.85, zorder=3)
    ax1.text(5.72, 2.05, "CO$_2$ 2p", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=ORANGE)

    # Enlarged top-left inset: local active-site metallic 3D cluster
    atoms = d["pos_c"]
    c_ads = d["co2_idx0"][0]
    vecs, _ = unwrap_fragments(atoms, c_ads)
    dmat = atoms.get_all_distances(mic=True)
    seed_set = set(d["co2_idx0"]) | {d["o_surf_c"]} | set(d["m_c_list"])
    local_nbrs = set(seed_set)
    for si in list(seed_set):
        if d["syms_c"][si] in (m_sym, "O"):
            near = [j for j in range(len(atoms)) if dmat[si, j] < 2.25 and d["syms_c"][j] in (m_sym, "O")]
            local_nbrs.update(near[:4])
    sel_top = sorted(local_nbrs)
    ax_top = ax1.inset_axes([0.01, 0.74, 0.54, 0.25])
    draw_metallic_panel(ax_top, atoms, sel_top, set(d["co2_idx0"]), view_d1, view_d2, vecs, size=1.65, stick=1.2, pad=0.60)

    # Circular atomic color key inside equal-aspect inset
    ax_key = ax1.inset_axes([0.55, 0.84, 0.44, 0.13])
    ax_key.set_xlim(0, 6.2); ax_key.set_ylim(-1.0, 1.0); ax_key.set_aspect("equal"); ax_key.axis("off")
    for ki, (el, ktxt) in enumerate([(m_sym, m_sym), ("O", "O"), ("C", "C")]):
        kx = 0.55 + ki * 2.05
        ecol, erad = ELEMENTS[el]
        kr = erad * 1.48
        ax_key.imshow(sphere(ecol), extent=(kx - kr, kx + kr, -kr, kr), interpolation="bilinear", zorder=5)
        ax_key.text(kx + kr + 0.18, 0.0, ktxt, fontsize=6.4, fontweight="bold", va="center", ha="left", color=INK)

    # Enlarged bottom-left inset: real Bader Δn_e redistribution on CO2 + O_surf + active M cluster
    ax_bot = ax1.inset_axes([0.01, 0.01, 0.53, 0.23])
    sel_bot = sorted(seed_set)
    xyz_b, cx_b, cy_b, span_b = draw_metallic_panel(ax_bot, atoms, sel_bot, set(d["co2_idx0"]), view_d1, view_d2, vecs, size=1.75, stick=1.25, pad=0.72)
    for ai in sel_bot:
        dn = float(d["dn_e"][ai])
        if abs(dn) < 0.015:
            continue
        hcol = "#06B6D4" if dn > 0 else "#EAB308"
        hr = 0.35 + 1.55 * float(np.sqrt(abs(dn)))
        ax_bot.add_patch(Circle((xyz_b[ai, 0], xyz_b[ai, 1]), hr, fc=hcol, ec=hcol, lw=0.6, alpha=0.32, zorder=900))
    ax1.add_patch(Rectangle((3.68, -11.45), 0.25, 0.44, fc="#06B6D4", ec="#0891B2", lw=0.5, alpha=0.75))
    ax1.text(4.02, -11.22, "Gain (Δn$_{\\mathrm{e}}$ > 0)", fontsize=6.1, va="center", color=INK)
    ax1.add_patch(Rectangle((3.68, -12.48), 0.25, 0.44, fc="#EAB308", ec="#CA8A04", lw=0.5, alpha=0.75))
    ax1.text(4.02, -12.25, "Loss (Δn$_{\\mathrm{e}}$ < 0)", fontsize=6.1, va="center", color=INK)
    ax1.text(3.68, -13.45, f"Bader q(CO$_2$) = −{abs(d['q_co2']):.2f} e", fontsize=6.0, fontweight="bold", va="center", color=INK)

    # ---- Column 2: Spin-summed LOBSTER pCOOP + integrated valence antibonding ----
    ax2 = fig.add_subplot(gs_c[0, 2])
    m_cp = (d["ecoop"] >= -10.5) & (d["ecoop"] <= 4.4)
    m_w = (d["ew"] >= -10.5) & (d["ew"] <= 4.4)
    ax2.plot(d["y_cs"][m_cp], d["ecoop"][m_cp], c=RED, lw=1.10, label="C–O$_{\\mathrm{surf}}$")
    ax2.plot(d["y_m"][m_cp], d["ecoop"][m_cp], c=BLUE, lw=1.00, label=f"{m_sym}–O$_{{\\mathrm{{ads}}}}$")
    ax2.plot(d["y_w"][m_w], d["ew"][m_w], c="#15803D", lw=0.90, ls="--", label="H$_2$O surf.")
    ax2.axhline(0, c=INK, ls="--", lw=0.75)
    ax2.axvline(0, c=GRAY, lw=0.65)
    ax2.text(0.04, 0.97, "Antibonding", transform=ax2.transAxes, fontsize=6.4, color="#475569",
             va="top", ha="left", bbox=dict(fc="#FFFFFF", ec="none", alpha=0.86, pad=0.5))
    ax2.text(0.96, 0.97, "Bonding", transform=ax2.transAxes, fontsize=6.4, color="#475569",
             va="top", ha="right", bbox=dict(fc="#FFFFFF", ec="none", alpha=0.86, pad=0.5))
    cxmin = float(min(d["y_cs"][m_cp].min(), d["y_m"][m_cp].min(), d["y_w"][m_w].min()))
    cxmax = float(max(d["y_cs"][m_cp].max(), d["y_m"][m_cp].max(), d["y_w"][m_w].max()))
    ax2.set(xlim=(min(-0.18, cxmin * 1.15), max(0.36, cxmax * 1.15)), ylim=(-10.5, 4.4),
            xlabel="Spin-summed COOP", ylabel="E − E$_{\\mathrm{F}}$ (eV)")
    ax2.legend(loc="upper right", bbox_to_anchor=(0.98, 0.89), fontsize=5.6, frameon=True,
               facecolor="#FFFFFF", edgecolor="#CBD5E1", handlelength=1.1, borderpad=0.22)
    oa_cs = d["occ_anti"]["C_Osurf_ICOOP_anti"]
    ax2.text(0.03, 0.03, f"Occ. anti: {oa_cs:.2f}", transform=ax2.transAxes, fontsize=5.6, color=RED,
             va="bottom", ha="left", bbox=dict(fc="#FFFFFF", ec="#E2E8F0", lw=0.4, alpha=0.90, pad=0.8))
    style_ax(ax2, "y")


def make_fig_6(metrics, rev50):
    lob = metrics["lobster_suite"]
    top5 = ["R29", "R49", "R23", "R50", "R12"]

    fig = plt.figure(figsize=(W_CM * CM, 20.6 * CM), dpi=400)
    gs = fig.add_gridspec(3, 1, height_ratios=[1.15, 1.15, 0.80], hspace=0.40)

    d29 = load_elec_system(29, rev50.loc[29, "System_ID"], LOB_OLD / "lobster_6.0.0_compact" / "lobster_6.0.0" / "rank_29_co2_static", metrics)
    d49 = load_elec_system(49, rev50.loc[49, "System_ID"], CRIT / "r49_co2_escaped_lobster", metrics)

    draw_elec_bonding_row(fig, gs[0], "a", "R29: ZnO/DBN", "Zn 3d", d29, [0.92, 0.39, 0.0], [-0.14, 0.33, 0.93])
    draw_elec_bonding_row(fig, gs[1], "b", "R49: ZrO$_2$/MEA", "Zr 4d", d49, [0.82, 0.57, 0.0], [-0.18, 0.26, 0.95])

    gs_bot = gs[2].subgridspec(1, 2, wspace=0.34)
    # (c) C-O_ads weakening vs gas CO2
    ax = fig.add_subplot(gs_bot[0, 0])
    panel_tag(ax, "c", dx=-0.22, dy=1.05)
    xx = np.arange(5)
    gas_co = float(np.mean([abs(b["ICOHP_eV"]) for b in lob["gas_co2"]["bonds"]]))
    co1 = [abs(lob["co2_bound"][rk]["C_Oads_1"]["ICOHP"]) for rk in top5]
    co2 = [abs(lob["co2_bound"][rk]["C_Oads_2"]["ICOHP"]) for rk in top5]
    csurf = [abs(lob["co2_bound"][rk]["C_Osurf"]["ICOHP"]) for rk in top5]
    ax.axhline(gas_co, c=RED, ls="--", lw=1.1, label=f"Gas CO$_2$ ({gas_co:.2f})")
    ax.bar(xx - 0.24, co1, 0.22, color=ORANGE, label="C–O$_{\\mathrm{ads1}}$")
    ax.bar(xx, co2, 0.22, color="#F59E0B", label="C–O$_{\\mathrm{ads2}}$")
    ax.bar(xx + 0.24, csurf, 0.22, color=BLUE, label="C–O$_{\\mathrm{surf}}$")
    ax.set_xticks(xx, top5, fontsize=8.0)
    ax.set(ylim=(0, 24.5), ylabel="−ICOHP (eV)")
    ax.legend(loc="upper center", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    style_ax(ax, "y")

    # (d) Net |ICOHP| balance (formed minus internal weakening) vs H2O surface channels
    ax = fig.add_subplot(gs_bot[0, 1])
    panel_tag(ax, "d", dx=-0.22, dy=1.05)
    nb = lob["net_icohp_balance"]
    formed = [nb[rk]["co2_formed_eV"] for rk in top5]
    net_v = [nb[rk]["co2_net_balance_eV"] for rk in top5]
    h2o_v = [nb[rk]["h2o_surface_eV"] for rk in top5]
    ax.bar(xx - 0.24, formed, 0.22, color="#93C5FD", ec=BLUE, lw=0.6, label="CO$_2$ formed")
    ax.bar(xx, net_v, 0.22, color=BLUE, label="CO$_2$ net (Δ)")
    ax.bar(xx + 0.24, h2o_v, 0.22, color="#94A3B8", label="H$_2$O surf.")
    for xi, (nv, hv) in enumerate(zip(net_v, h2o_v)):
        ax.text(xi - 0.04, nv + 0.50, f"+{nv:.1f}", ha="center", fontsize=6.3, fontweight="bold", color=BLUE)
        ax.text(xi + 0.30, hv + 0.40, f"{hv:.1f}", ha="center", fontsize=6.3, color="#475569")
    ax.set_xticks(xx, top5, fontsize=8.0)
    ax.set(ylim=(0, 21.0), ylabel="Σ|ICOHP| (eV)")
    ax.legend(loc="upper center", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    style_ax(ax, "y")

    fig.savefig(OUT / "Fig_6_lobster_coop.png", dpi=400, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def make_fig_s4(metrics, rev50):
    """SI companion electronic-structure & LOBSTER COOP figure for R23 (ZnO/Pip) & R50 (ZrO2/DETA)."""
    fig = plt.figure(figsize=(W_CM * CM, 14.8 * CM), dpi=400)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.0], hspace=0.40)

    d23 = load_elec_system(23, rev50.loc[23, "System_ID"], LOB_OLD / "lobster_6.0.0_compact" / "lobster_6.0.0" / "rank_23_co2_static", metrics)
    d50 = load_elec_system(50, rev50.loc[50, "System_ID"], LOB_OLD / "cohp_band_repair" / "cohp_band_repair" / "rank_50_co2_static", metrics)

    draw_elec_bonding_row(fig, gs[0], "a", "R23: ZnO/Piperazine", "Zn 3d", d23, [0.45, 0.89, 0.0], [-0.31, 0.16, 0.94])
    draw_elec_bonding_row(fig, gs[1], "b", "R50: ZrO$_2$/DETA", "Zr 4d", d50, [0.72, 0.69, 0.0], [-0.22, 0.23, 0.95])

    fig.savefig(OUT / "Fig_S4_pdos_coop_r23_r50.png", dpi=400, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


# ============================================================
# FIGURE 7: SENSITIVITY (FLOOR + POST-ESCAPE k) & Cr2O3 AFM (17 x 16.5 cm, 2x2; Pareto -> SI)
# ============================================================
def make_fig_7(metrics, rev50):
    fig = plt.figure(figsize=(W_CM * CM, 16.5 * CM), dpi=400)
    gs = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.38)

    # (a) Frequency-floor rank heatmap (16 hits)
    ax = fig.add_subplot(gs[0, 0])
    panel_tag(ax, "a", dx=-0.26, dy=1.04)
    floors = pd.read_csv(ANALYSIS / "frequency_floor_by_candidate.csv")
    hits = rev50[rev50.meets_DAC_criteria].sort_values("ddG_DAC")
    mat_a = np.zeros((len(hits), 4), dtype=int)
    for fi, fl in enumerate((25, 50, 75, 100)):
        ddg_col = []
        for rk in hits.index:
            if rk in (36, 46, 47, 48):
                ddg_col.append(float(hits.loc[rk, "ddG_DAC"]))
            else:
                sub = floors[(floors.Rank == rk) & (floors.floor_cm1 == fl)]
                f50 = float(floors[(floors.Rank == rk) & (floors.floor_cm1 == 50)]["ddG"].iloc[0])
                ddg_col.append(float(sub["ddG"].iloc[0]) + (float(hits.loc[rk, "ddG_DAC"]) - f50))
        mat_a[:, fi] = pd.Series(ddg_col).rank(method="min").astype(int).to_numpy()
    ax.imshow(mat_a, aspect="auto", cmap=LinearSegmentedColormap.from_list("rk", ["#0F766E", "#CCFBF1", "#FEF3C7"]))
    for (r, c), val in np.ndenumerate(mat_a):
        ax.text(c, r, str(val), ha="center", va="center", fontsize=7.0, fontweight="bold", color="white" if val <= 5 else INK)
    ax.set_xticks(range(4), ["25", "50", "75", "100"], fontsize=8.0)
    ax.set_yticks(range(len(hits)), [f"R{r:02d}{'*' if r in (36,46,47,48) else ''}" for r in hits.index], fontsize=7.0)
    ax.set(xlabel="Floor ν$_{\\mathrm{min}}$ (cm$^{-1}$)", ylabel="Selective sorbent (*AFM)")

    # (b) Rank-vs-k (post-escape R49 consistent with Table 4!)
    ax = fig.add_subplot(gs[0, 1])
    panel_tag(ax, "b", dx=-0.22, dy=1.04)
    kr = metrics["rank_vs_k_non_cr2o3_hits"]
    top5_set = {"R29", "R49", "R23", "R50", "R12"}
    for row in kr:
        ys_r = [row["k1_rank"], row["k2_rank"], row["k3cap_rank"]]
        is5 = row["rank_id"] in top5_set
        ax.plot([1, 2, 3], ys_r, marker="o", ms=4.5 if is5 else 3.0, lw=1.6 if is5 else 0.85,
                color=BLUE if is5 else "#94A3B8", zorder=4 if is5 else 2)
        ax.text(3.08, ys_r[-1], f"{row['rank_id']} ({row['span_kJ']:.1f})", va="center",
                fontsize=6.8 if is5 else 6.2, fontweight="bold" if is5 else "normal", color=BLUE if is5 else GRAY)
    ax.invert_yaxis()
    ax.set_xticks([1, 2, 3], ["k = 1", "k = 2", "k ≤ 3"], fontsize=8.0)
    ax.set(xlim=(0.85, 3.78), ylim=(12.6, 0.4), xlabel="Host atoms k", ylabel="Selectivity rank")
    style_ax(ax)

    # (c) R47 Cr 3d PDOS: FM vs AFM host (metallic bottom layer) vs AFM CO2 (gapped to 0.00!)
    def vasp_dos_cr(folder: Path):
        p = folder / "CONTCAR"
        if not p.exists() or p.stat().st_size == 0:
            p = folder / "POSCAR"
        atoms = read_atoms(str(p))
        lines = (folder / "DOSCAR").read_text(errors="ignore").splitlines()
        n = int(lines[5].split()[2]); ef = float(lines[5].split()[3])
        ns = 2 if len(lines[6].split()) == 5 else 1
        e = np.loadtxt(lines[6:6 + n])[:, 0] - ef
        cr_sites = [i for i, a in enumerate(atoms) if a.symbol == "Cr"]
        vals = np.zeros((n, ns))
        for i in cr_sites:
            st = 6 + n + i * (n + 1) + 1
            arr = np.loadtxt(lines[st:st + n])[:, 1:].reshape(n, -1, ns)
            vals += arr[:, 4:9, :].sum(axis=1)
        return e, vals

    ax = fig.add_subplot(gs[1, 0])
    panel_tag(ax, "c", dx=-0.24, dy=1.04)
    fm_dir = ROOT / "v6_top50_stage5b_pdos_bader_results" / f"Rank_47_{rev50.loc[47, 'System_ID']}" / "co2_pdos"
    e_fm, y_fm = vasp_dos_cr(fm_dir)
    e_ah, y_ah = vasp_dos_cr(REV / "results" / "r47_afm_pdos_host")
    e_ac, y_ac = vasp_dos_cr(REV / "results" / "r47_afm_pdos_co2")
    ax.plot(e_fm, y_fm[:, 0], c=RED, lw=1.0, alpha=0.85, label="FM CO$_2$")
    ax.plot(e_fm, -y_fm[:, 1], c=RED, lw=0.85, ls="--", alpha=0.85)
    ax.plot(e_ah, y_ah[:, 0], c=ORANGE, lw=1.1, label="AFM host")
    ax.plot(e_ah, -y_ah[:, 1], c=ORANGE, lw=0.9, ls="--")
    ax.plot(e_ac, y_ac[:, 0], c=BLUE, lw=1.2, label="AFM CO$_2$")
    ax.plot(e_ac, -y_ac[:, 1], c=BLUE, lw=0.95, ls="--")
    ax.axvline(0, c=INK, ls=":", lw=0.85)
    ax.axhline(0, c=GRAY, lw=0.6)
    ax.set(xlim=(-7, 3), xlabel="E − E$_{\\mathrm{F}}$ (eV)", ylabel="Cr 3d PDOS (eV$^{-1}$)")
    ax.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    style_ax(ax, "x")

    # (d) R47 local Cr moments
    def cr_mags(oc: Path):
        txt = oc.read_text(errors="ignore").rsplit("magnetization (x)", 1)[-1]
        out = []
        for l in txt.splitlines()[3:18]:
            ps = l.split()
            if len(ps) == 5 and ps[0].isdigit():
                out.append(float(ps[-1]))
        return out[:12]

    ax = fig.add_subplot(gs[1, 1])
    panel_tag(ax, "d", dx=-0.22, dy=1.04)
    m_fm = cr_mags(fm_dir / "OUTCAR")
    m_afm = cr_mags(REV / "results" / "r47_afm_pdos_co2" / "OUTCAR")
    xc = np.arange(1, 13)
    ax.bar(xc - 0.17, m_fm, 0.32, color=RED, alpha=0.85, label="FM")
    ax.bar(xc + 0.17, m_afm, 0.32, color=BLUE, alpha=0.85, label="AFM")
    ax.axhline(0, c=INK, lw=0.7)
    ax.set_xticks(xc, [str(i) for i in xc], fontsize=7.5)
    ax.set(ylim=(-3.8, 4.2), xlabel="Cr atom index", ylabel="Moment (μ$_{\\mathrm{B}}$)")
    ax.legend(loc="lower left", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    style_ax(ax, "y")

    fig.savefig(OUT / "Fig_7_sensitivity_afm.png", dpi=400, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


# ============================================================
# FIGURE S1: VIBRATIONAL DIAGNOSTICS (17 x 16 cm)
# ============================================================
def make_fig_s1(rev50, base50):
    fig = plt.figure(figsize=(W_CM * CM, 16.0 * CM), dpi=400)
    gs = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.40)

    # (a) True initial baseline vs final ΔΔG (explicitly including R23=-49.48, R49=-26.39, R47=-42.36, R46=+8.99)
    ax = fig.add_subplot(gs[0, 0])
    panel_tag(ax, "a", dx=-0.24, dy=1.05)
    init_ddg = (base50.dG_CO2 - base50.dG_H2O).copy()
    init_ddg.loc[23] = -49.48  # pre-escape H2O saddle baseline reported in metrics & Section 3.4
    fin_ddg = rev50.ddG_DAC
    moved_rks = [23, 49, 47, 46, 36, 48]
    unmod = [r for r in init_ddg.index if r not in moved_rks]
    ax.scatter(init_ddg.loc[unmod], fin_ddg.loc[unmod], s=18, c=BLUE, ec="white", lw=0.3, zorder=3, label="Unchanged (44)")
    ax.scatter(init_ddg.loc[[23, 49]], fin_ddg.loc[[23, 49]], s=34, marker="D", c=ORANGE, ec="white", lw=0.4, zorder=4, label="Saddle esc. (R23, R49)")
    ax.scatter(init_ddg.loc[[36, 46, 47, 48]], fin_ddg.loc[[36, 46, 47, 48]], s=34, marker="s", c=RED, ec="white", lw=0.4, zorder=4, label="AFM Cr$_2$O$_3$ (4)")
    for rk, txt, off in [(23, "R23", (-4, 22)), (49, "R49", (-20, -14)), (47, "R47 AFM", (12, 16)), (46, "R46 U+AFM", (14, -12))]:
        ax.annotate(txt, (init_ddg.loc[rk], fin_ddg.loc[rk]), xytext=off, textcoords="offset points",
                    fontsize=6.5, fontweight="bold", color=ORANGE if rk in (23, 49) else RED,
                    arrowprops=dict(arrowstyle="-", color=ORANGE if rk in (23, 49) else RED, lw=0.6))
    ax.plot([-56, 165], [-56, 165], "--", c=GRAY, lw=0.8)
    ax.set(xlim=(-58, 168), ylim=(-58, 168), xlabel="Initial baseline ΔΔG (kJ mol$^{-1}$)", ylabel="Final ΔΔG (kJ mol$^{-1}$)")
    ax.legend(loc="upper left", fontsize=6.0, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    style_ax(ax)

    # (b) Floor shift relative to 50 cm^-1
    ax = fig.add_subplot(gs[0, 1])
    panel_tag(ax, "b", dx=-0.24, dy=1.05)
    floors = pd.read_csv(ANALYSIS / "frequency_floor_by_candidate.csv")
    f50 = floors[floors.floor_cm1 == 50].set_index("Rank").ddG
    deltas = [(floors[floors.floor_cm1 == fl].set_index("Rank").ddG - f50).to_numpy() for fl in (25, 75, 100)]
    ax.boxplot(deltas, positions=[1, 2, 3], widths=0.42)
    ax.axhline(0, c=GRAY, ls="--", lw=0.8)
    ax.set_xticks([1, 2, 3], ["25−50", "75−50", "100−50"], fontsize=8.0)
    ax.set(xlabel="Floor pair (cm$^{-1}$)", ylabel="ΔΔG shift (kJ mol$^{-1}$)")
    style_ax(ax, "y")

    # (c) Complete 18-triplet imaginary-mode resolution breakdown (sum = 50!)
    ax = fig.add_subplot(gs[1, 0])
    panel_tag(ax, "c", dx=-0.30, dy=1.05)
    cats = ["Clean (0 imag)", "Escaped 0-imag\n(R23, R49)", "Lower selective\n(R03, R13, R14)", "Non-selective\n(residual imag)"]
    cnts = [32, 2, 3, 13]
    ax.barh(range(4), cnts, color=[TEAL, BLUE, ORANGE, "#94A3B8"], height=0.56)
    for i, c in enumerate(cnts):
        ax.text(c + 0.7, i, str(c), va="center", fontsize=8.0, fontweight="bold")
    ax.set_yticks(range(4), cats, fontsize=7.5)
    ax.invert_yaxis()
    ax.set(xlim=(0, 38), xlabel="Triplets (Σ = 50)")
    style_ax(ax, "x")

    # (d) R29 T-RH contour (Buck 1996)
    ax = fig.add_subplot(gs[1, 1])
    panel_tag(ax, "d", dx=-0.24, dy=1.05)
    T_vals = np.linspace(273.15, 360, 36)
    RH_vals = np.linspace(10, 90, 36)
    TT, RR = np.meshgrid(T_vals, RH_vals)
    sid29 = rev50.loc[29, "System_ID"]
    def te(p: Path): return float(re.findall(r"free\s+energy\s+TOTEN\s*=\s*([-\d.E+]+)", p.read_text(errors="ignore"))[-1])
    eh = te(S4 / f"Rank_29_{sid29}" / "host" / "OUTCAR")
    ec = te(S4 / f"Rank_29_{sid29}" / "co2" / "OUTCAR")
    ew = te(S4 / f"Rank_29_{sid29}" / "h2o" / "OUTCAR")
    fh = parse_vib_outcar(S5_DECKS / f"Rank_29_{sid29}" / "host_vib" / "OUTCAR")["real_cm1"]
    fc = parse_vib_outcar(S5_DECKS / f"Rank_29_{sid29}" / "co2_vib" / "OUTCAR")["real_cm1"]
    fw = parse_vib_outcar(S5_DECKS / f"Rank_29_{sid29}" / "h2o_vib" / "OUTCAR")["real_cm1"]
    gcp = parse_poscar(S4 / "Gas_CO2" / "CONTCAR"); gcf = parse_vib_outcar(S5_DECKS / "Gas_CO2_vib" / "OUTCAR")["real_cm1"]
    gwp = parse_poscar(S4 / "Gas_H2O" / "CONTCAR"); gwf = parse_vib_outcar(S5_DECKS / "Gas_H2O_vib" / "OUTCAR")["real_cm1"]
    egc, egw = te(S4 / "Gas_CO2" / "OUTCAR"), te(S4 / "Gas_H2O" / "OUTCAR")
    Z = np.zeros_like(TT)
    for ti, T in enumerate(T_vals):
        thc = ideal_gas_thermo(gcp, gcf, "linear", 2, T=float(T), p_bar=0.0004)
        dgc = compute_dac_free_energy(ec, eh, egc, fc, fh, thc, T=float(T))["dG_ads_kJ"]
        for ri, rh in enumerate(RH_vals):
            pw = float(buck_p_h2o_bar(np.array([T]), float(rh))[0])
            thw = ideal_gas_thermo(gwp, gwf, "nonlinear", 2, T=float(T), p_bar=pw)
            dgw = compute_dac_free_energy(ew, eh, egw, fw, fh, thw, T=float(T))["dG_ads_kJ"]
            Z[ri, ti] = dgc - dgw
    cf = ax.contourf(TT, RR, Z, levels=14, cmap=DIV_CMAP)
    ax.scatter([298.15], [50], s=50, marker="*", c="#FACC15", ec=INK, lw=0.7, zorder=5)
    cb = fig.colorbar(cf, ax=ax, pad=0.02)
    cb.set_label("ΔΔG (kJ mol$^{-1}$)", fontsize=9.5, fontweight="normal")
    cb.ax.tick_params(labelsize=8.0)
    ax.set(xlabel="T (K)", ylabel="RH (%)")
    style_ax(ax, grid_axis=None)

    fig.savefig(OUT / "Fig_S1_vib_diagnostics.png", dpi=400, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


# ============================================================
# FIGURE S2: ELECTRONIC & GEOMETRIC DESCRIPTORS (17 x 16.5 cm)
# ============================================================
def make_fig_s2(metrics, rev50):
    fig = plt.figure(figsize=(W_CM * CM, 16.5 * CM), dpi=400)
    gs = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.38)

    ctrl = rev50[rev50.Clean_Hamiltonian].copy()
    flag = rev50[~rev50.Clean_Hamiltonian]
    cls_cols = {"carbonate/bicarbonate": BLUE, "carbamate": ORANGE, "bent/activated": TEAL, "physisorbed": PURPLE}

    ax = fig.add_subplot(gs[0, 0])
    panel_tag(ax, "a", dx=-0.24, dy=1.05)
    for cname, col in cls_cols.items():
        sub = ctrl[ctrl.co2_class == cname]
        short = cname.split("/")[0][:5] + "."
        ax.scatter(sub.dE_CO2_Stage4_kJ, sub.q_CO2_e, s=20, c=col, ec="white", lw=0.3, label=f"{short} ({len(sub)})")
    ax.scatter(flag.dE_CO2_Stage4_kJ, flag.q_CO2_e, s=34, marker="D", c=RED, ec="white", lw=0.4, label=f"Excl. ({len(flag)})")
    ax.set(xlim=(-145, 58), ylim=(-0.51, 0.05), xlabel="CO$_2$ ΔE (kJ mol$^{-1}$)", ylabel="q(CO$_2$) (e)")
    ax.legend(loc="lower right", ncol=1, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    style_ax(ax)

    ax = fig.add_subplot(gs[0, 1])
    panel_tag(ax, "b", dx=-0.24, dy=1.05)
    for cname, col in cls_cols.items():
        sub = ctrl[ctrl.co2_class == cname]
        ax.scatter(sub.delta_dCO_A, sub.angle_OCO_deg, s=20, c=col, ec="white", lw=0.3)
    ax.scatter(flag.delta_dCO_A, flag.angle_OCO_deg, s=34, marker="D", c=RED, ec="white", lw=0.4)
    ax.set(xlabel="Δd(C–O) (Å)", ylabel="$\\angle$OCO (°)")
    style_ax(ax)

    ax = fig.add_subplot(gs[1, 0])
    panel_tag(ax, "c", dx=-0.24, dy=1.05)
    sp48 = metrics["hardening"]["descriptors_n48_and_mc"]["n48_spearman_8tests"]
    names = ["q(CO$_2$)", "$\\angle$OCO", "ε$_{\\mathrm{p}}$", "ΔE$_{\\mathrm{F}}$"]
    keys_sp = ["q_CO2_e", "angle_OCO_deg", "occupied_adsorbate_p_centroid_eV", "CO2_minus_host_Fermi_shift_eV"]
    r_g = [sp48[k]["vs_dG_CO2"]["rho"] for k in keys_sp]
    r_d = [sp48[k]["vs_ddG"]["rho"] for k in keys_sp]
    xx = np.arange(len(names))
    ax.axhspan(-0.285, 0.285, color="#F1F5F9", alpha=0.95, zorder=0, label="Unadj. p ≥ 0.05")
    ax.bar(xx - 0.17, r_g, 0.32, color=BLUE, label="vs ΔG")
    ax.bar(xx + 0.17, r_d, 0.32, color=ORANGE, label="vs ΔΔG")
    ax.annotate("ρ=−0.30*\n(p$_{Bonf}$=0.31)", (-0.17, r_g[0]), xytext=(14, -18), textcoords="offset points",
                fontsize=6.2, color=BLUE, fontweight="bold", arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.6))
    ax.axhline(0, c=INK, lw=0.75)
    ax.set_xticks(xx, names, fontsize=8.0)
    ax.set(ylim=(-0.48, 0.44), ylabel="Spearman ρ (n = 48)")
    ax.legend(loc="upper right", ncol=2, fontsize=6.4, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    style_ax(ax, "y")

    ax = fig.add_subplot(gs[1, 1])
    panel_tag(ax, "d", dx=-0.24, dy=1.05)
    cols_m = ["dE_CO2_Stage4_kJ", "dG_CO2", "ddG_DAC", "q_CO2_e", "angle_OCO_deg", "delta_dCO_A", "occupied_adsorbate_p_centroid_eV", "CO2_minus_host_Fermi_shift_eV"]
    lbls_m = ["ΔE", "ΔG", "ΔΔG", "q", "$\\angle$OCO", "Δd", "ε$_{\\mathrm{p}}$", "ΔE$_{\\mathrm{F}}$"]
    corr = ctrl[cols_m].corr(method="spearman").to_numpy()
    im = ax.imshow(corr, cmap=CORR_CMAP, vmin=-1, vmax=1)
    for (r, c), v in np.ndenumerate(corr):
        ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=5.8, color="white" if abs(v) > 0.6 else INK)
    ax.set_xticks(range(len(lbls_m)), lbls_m, rotation=40, ha="right", fontsize=7.5)
    ax.set_yticks(range(len(lbls_m)), lbls_m, fontsize=7.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Spearman ρ", fontsize=9.5, fontweight="normal")
    cb.ax.tick_params(labelsize=8.0)

    fig.savefig(OUT / "Fig_S2_electronic_descriptors.png", dpi=400, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


# ============================================================
# FIGURE S3: PARETO FRONT (MOVED FROM MAIN TEXT) & Cr2O3 LAYER PDOS (17 x 9.5 cm)
# ============================================================
def make_fig_s3(metrics, rev50):
    fig = plt.figure(figsize=(W_CM * CM, 9.5 * CM), dpi=400)
    gs = fig.add_gridspec(1, 2, wspace=0.38)

    # (a) 16-hit Pareto front
    ax = fig.add_subplot(gs[0, 0])
    panel_tag(ax, "a", dx=-0.22, dy=1.05)
    hits = rev50[rev50.meets_DAC_criteria].copy()
    x_p = hits.dG_CO2.to_numpy(); y_p = hits.ddG_DAC.to_numpy(); rks = hits.index.to_numpy()
    nd = []
    for i in range(len(hits)):
        dom = any((x_p[j] >= x_p[i] and y_p[j] <= y_p[i] and (x_p[j] > x_p[i] or y_p[j] < y_p[i])) for j in range(len(hits)))
        if not dom:
            nd.append(i)
    nd = sorted(nd, key=lambda i: x_p[i])
    ax.scatter(x_p, y_p, s=26, c="#94A3B8", label=f"Dominated ({len(hits) - len(nd)})")
    ax.scatter(x_p[nd], y_p[nd], s=42, c=BLUE, ec="white", lw=0.4, zorder=4, label=f"Pareto ({len(nd)}; regen.–sel.)")
    ax.plot(x_p[nd], y_p[nd], "--", c=BLUE, lw=1.1, zorder=3)
    for i in nd:
        rk = rks[i]
        off_map = {29: (5, -8), 49: (5, -8), 2: (-22, -4), 3: (6, -6), 9: (-24, 4)}
        off = off_map.get(int(rk), (5, 3))
        ax.annotate(f"R{rk:02d}", (x_p[i], y_p[i]), xytext=off, textcoords="offset points", fontsize=7.2, fontweight="bold")
    ax.set(xlim=(-68, 4), ylim=(-36, -1), xlabel="CO$_2$ ΔG (kJ mol$^{-1}$, easier regen. →)", ylabel="ΔΔG (kJ mol$^{-1}$)")
    ax.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    style_ax(ax)

    # (b) Layer-resolved Cr 3d DOS(E_F) and gap across 4 Cr layers of R47 AFM host vs CO2 (exact layer z!)
    ax = fig.add_subplot(gs[0, 1])
    panel_tag(ax, "b", dx=-0.22, dy=1.05)
    lp = metrics["cr2o3_magnetic_audit"]["layer_resolved_pdos"]
    zh = [r["z_A"] for r in lp["host"]]
    dh = [r["DOS_d_at_EF"] for r in lp["host"]]
    gh = [r["gap_eV"] for r in lp["host"]]
    zc = [r["z_A"] for r in lp["co2"]]
    dc = [r["DOS_d_at_EF"] for r in lp["co2"]]
    gc = [r["gap_eV"] for r in lp["co2"]]
    ax.scatter(zh, dh, s=34, c=ORANGE, marker="o", label="AFM host DOS(E$_{\\mathrm{F}}$)")
    ax.scatter(zc, dc, s=34, c=BLUE, marker="s", label="AFM CO$_2$ DOS(E$_{\\mathrm{F}}$)")
    ax2 = ax.twinx()
    ax2.scatter(zh, gh, s=36, fc="none", ec=ORANGE, lw=1.1, marker="^", label="AFM host gap (eV)")
    ax2.scatter(zc, gc, s=30, c=TEAL, marker="^", label="AFM CO$_2$ gap (eV)")
    ax2.set_ylabel("Local gap (eV)", fontsize=10.0, fontweight="normal", color=TEAL)
    ax2.tick_params(axis="y", labelcolor=TEAL, labelsize=8.0)
    ax2.set_ylim(-0.1, 2.1)
    ax.set(xlim=(8.0, 12.7), ylim=(-0.2, 3.5), xlabel="Cr z-coordinate (Å)", ylabel="Cr 3d DOS(E$_{\\mathrm{F}}$) (eV$^{-1}$)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.56, 0.99), fontsize=6.0,
              frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    style_ax(ax)

    fig.savefig(OUT / "Fig_S3_pareto_and_cr2o3_layers.png", dpi=400, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def main():
    metrics, m1000, m409, rev50, base50, preds3 = load_all()
    make_scheme_1(metrics)
    make_fig_1(m1000, m409, rev50)
    make_fig_2(metrics, rev50, base50, preds3)
    make_fig_3(metrics, rev50, base50, preds3)
    make_fig_4(metrics, rev50)
    make_fig_5(metrics, rev50)
    make_fig_6(metrics, rev50)
    make_fig_7(metrics, rev50)
    make_fig_s1(rev50, base50)
    make_fig_s2(metrics, rev50)
    make_fig_s3(metrics, rev50)
    make_fig_s4(metrics, rev50)
    print(f"Generated all 12 Digital Discovery v9 figures in {OUT}")


if __name__ == "__main__":
    main()
