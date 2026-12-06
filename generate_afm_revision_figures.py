"""Generate all revised publication figures + workflow schematic for the AFM manuscript revision."""
from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import numpy as np
import pandas as pd
from ase.io import read as read_atoms

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from metallic_structure_render import (
    bonds_for_positions,
    project_modifier,
    render_metallic,
    unwrap_fragments,
)
from vasp_analysis import (
    compute_dac_free_energy,
    ideal_gas_thermo,
    parse_poscar,
    parse_vib_outcar,
)

REV = ROOT / "v6_dd_revision_dft"
CRIT = REV / "critical_results_20261206"
S4 = ROOT / "v6_top50_stage4_dft_results"
S5_DECKS = ROOT / "v6_top50_stage5_vib_decks"
STORY = REV / "manuscript_revision" / "story_revision_20261130"
ANALYSIS = REV / "followup_12h_20261129" / "analysis"
LOB_OLD = REV / "lobster_top5_prerequisites_20261130" / "results"
OUT = ROOT / "figures" / "afm_revision_20261206"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.6,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.75,
})

BLUE = "#0054A6"
ORANGE = "#D95F02"
TEAL = "#1B9E77"
RED = "#C0392B"
PURPLE = "#6C3483"
GRAY = "#64748B"
INK = "#0F172A"
GRID_C = "#E2E8F0"
DIV_CMAP = LinearSegmentedColormap.from_list("div_rev", ["#1E40AF", "#93C5FD", "#FFFFFF", "#FDBA74", "#9A3412"])
CORR_CMAP = LinearSegmentedColormap.from_list("corr_rev", ["#0054A6", "#FFFFFF", "#C0392B"])


def load_all():
    metrics = json.loads((ROOT / "afm_revision_metrics_20261206.json").read_text())
    m1000 = pd.read_csv(ROOT / "v6_master_1000_complete.csv")
    m409 = pd.read_csv(ROOT / "v6_master_4lab_scored.csv")
    rev50 = pd.read_csv(ROOT / "revised_50_afm_and_escaped_r49.csv").set_index("Rank").sort_index()
    base50 = pd.read_csv(STORY / "baseline_geometry_and_thermochemistry.csv").set_index("Rank").sort_index()
    edesc = pd.read_csv(ROOT / "figures" / "individual_reference_style" / "data" / "electronic_descriptors.csv").set_index("Rank")
    for c in edesc.columns:
        rev50[c] = edesc[c]
        base50[c] = edesc[c]
    preds = pd.read_csv(REV / "consensus_development_20261130" / "all50_predictions.csv").set_index("Rank").sort_index()
    preds3 = pd.read_csv(REV / "consensus_development_20261130" / "three_model_consensus_selected50.csv").set_index("Rank").sort_index()
    return metrics, m1000, m409, rev50, base50, preds, preds3


def style_ax(ax, grid_axis="both"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=GRID_C, lw=0.6, alpha=0.8)
    ax.set_axisbelow(True)


def panel_tag(ax, letter, title="", loc="left", pad=6):
    if title:
        ax.set_title(f"({letter})  {title}", loc=loc, pad=pad, fontsize=9.2, fontweight="bold", color=INK)
    else:
        ax.text(-0.08, 1.04, f"({letter})", transform=ax.transAxes, fontsize=9.5, fontweight="bold", color=INK)
    return ax


def buck_p_h2o_bar(T_K: np.ndarray, rh_pct: float) -> np.ndarray:
    """Buck (1996) saturation vapor pressure in bar: T_C in degC."""
    tc = T_K - 273.15
    p_hpa = 6.1121 * np.exp((18.678 - tc / 234.5) * (tc / (257.14 + tc)))
    return (rh_pct / 100.0) * p_hpa * 1e-3


# ============================================================
# SCHEME 1: MULTI-FIDELITY PIPELINE WORKFLOW DIAGRAM
# ============================================================
def make_scheme_1(metrics):
    fig, ax = plt.subplots(figsize=(11.5, 3.8), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 34)
    ax.axis("off")
    ax.text(50, 31.8, "Multi-Fidelity MLIP-to-DFT Screening and Verification Workflow",
            ha="center", va="center", fontsize=11.5, fontweight="bold", color=INK)

    boxes = [
        (2,  14, 14.5, 13.5, "#EFF6FF", "#1D4ED8", "1. Library Build",
         "20 oxide slabs ×\n50 modifiers (F01–F50)\n= 1,000 interfaces\nMACE r²SCAN initial\nenergy screen"),
        (19, 14, 14.5, 13.5, "#F0FDF4", "#15803D", "2. 4-Model Ensemble",
         "884 H₂O evaluated\n409 consensus scores\n253 readiness checks\nStrict (47) →\nWidened (59)"),
        (36, 14, 14.5, 13.5, "#FFF7ED", "#C2410C", "3. DFT Window (n=50)",
         "Ordering score + cap\n(4 pass 1; 6 pass 2)\nPBE-D3(BJ)+U, 500 eV\n150 slab + 2 gas\nDFT relaxations"),
        (53, 14, 14.5, 13.5, "#FAF5FF", "#7E22CE", "4. Vibrational RRHO",
         "Site-matched local\nHessians (50 triplets)\n50 cm⁻¹ floor; k-check\nSaddle escapes:\nR23, R49 (0 imag)"),
        (70, 14, 13.5, 13.5, "#FEF2F2", "#B91C1C", "5. Controls & Bonding",
         "All 4 Cr₂O₃ in AFM\n(E_AFM > E_FM, metallic)\nLOBSTER 6.0.0 COOP/\nICOHP (gas CO₂, H₂O,\nTop-5 CO₂; spill ≤1.7%)"),
        (86, 14, 12.2, 13.5, "#ECFEFF", "#0E7490", "6. Output Ranking",
         f"{metrics['revised_dac_hits_count']} DAC hits (298.15 K,\n400 ppm, 50% RH)\nTop-5 non-magnetic:\nR29, R49, R23,\nR50, R12"),
    ]
    for x, y, w, h, fc, ec, head, body in boxes:
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=0.9", fc=fc, ec=ec, lw=1.4)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 1.4, head, ha="center", va="top", fontsize=6.9, fontweight="bold", color=ec)
        ax.text(x + w / 2, y + h / 2 - 1.3, body, ha="center", va="center", fontsize=6.9, color=INK, linespacing=1.32)

    for i in range(len(boxes) - 1):
        x1 = boxes[i][0] + boxes[i][2] + 0.45
        x2 = boxes[i + 1][0] - 0.45
        y_mid = 20.75
        ax.add_patch(FancyArrowPatch((x1, y_mid), (x2, y_mid), arrowstyle="-|>,head_length=5,head_width=3.2",
                                     lw=1.4, color="#334155"))

    # Bottom caveat strip
    caveat = FancyBboxPatch((2, 2.2), 96.2, 7.6, boxstyle="round,pad=0.3,rounding_size=0.8",
                            fc="#F8FAFC", ec="#94A3B8", lw=0.9, ls="--")
    ax.add_patch(caveat)
    ax.text(50, 6.0,
            "Scope & Benchmarking Window Caveat: 50 of 59 eligible interfaces were evaluated in DFT (ZrO₂ hits cap at 6/6, indicating right-censoring).\n"
            "Retrospective MLIP model selection is bounded by paired bootstrap CIs on the 50-case window. DAC ranking reflects single-site 400 ppm / 50% RH\n"
            "equilibrium criteria (R14/R13 escapes softened <50i cm⁻¹ at |ΔE| < 0.1 kJ/mol; R03 +0.15 Å reached a +61.1 kJ/mol higher minimum).",
            ha="center", va="center", fontsize=7.4, color="#334155", linespacing=1.35)
    fig.savefig(OUT / "Scheme_1_workflow.png", dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


# ============================================================
# FIGURE 1: SCREENING LANDSCAPE + F01 BARE-VS-MODIFIER HEATMAP
# ============================================================
def make_fig_1(m1000, m409, rev50):
    fig = plt.figure(figsize=(11.5, 11.6), dpi=300)
    gs = fig.add_gridspec(3, 2, height_ratios=[0.88, 1.42, 0.92], hspace=0.50, wspace=0.34)

    # (a) 409 scored landscape
    ax = panel_tag(fig.add_subplot(gs[0, :]), "a", "Consensus screening landscape (n = 409 scored)")
    scored = m1000.dE_CO2_SuperCons4_kJ.notna()
    base_mask = (m1000.N_Mod > 0) & m1000.Ready_For_4Lab_Score.eq(True) & scored
    strict = base_mask & m1000.dE_CO2_SuperCons4_kJ.between(-105, -34) & m1000.ddE_Selectivity_SuperCons4_kJ.le(18) & m1000.Spread_4Lab_CO2_kJ.le(28)
    wide = base_mask & m1000.dE_CO2_SuperCons4_kJ.between(-108, -32) & m1000.ddE_Selectivity_SuperCons4_kJ.le(22) & m1000.Spread_4Lab_CO2_kJ.le(35)
    sel = m1000.System_ID.isin(rev50.System_ID)

    for mask, col, mk, sz, alpha, lbl in [
        (scored & ~wide, "#64748B", "o", 15, 0.72, "Other scored"),
        (strict, BLUE, "o", 30, 0.95, "Strict pool"),
        (wide & ~strict, ORANGE, "D", 34, 0.98, "Added by widening"),
    ]:
        sub = m1000[mask]
        ax.scatter(sub.dE_CO2_SuperCons4_kJ, sub.ddE_Selectivity_SuperCons4_kJ,
                   s=sz, marker=mk, c=col, alpha=alpha, edgecolors="none", label=f"{lbl} ({len(sub)})", zorder=3)
    ax.scatter(rev50.dE_CO2_SuperCons4_kJ, rev50.ddE_Selectivity_SuperCons4_kJ,
               s=82, fc="none", ec=INK, lw=1.1, label="DFT window (50 / 59 eligible)", zorder=4)
    ax.plot([-108, -108, -32, -32], [-110, 22, 22, -110], c=ORANGE, ls="--", lw=1.2, zorder=2)
    ax.plot([-105, -105, -34, -34], [-110, 18, 18, -110], c=BLUE, ls=":", lw=1.3, zorder=2)
    ax.set(xlim=(-160, 85), ylim=(-110, 125),
           xlabel="Consensus CO₂ ΔE (kJ mol⁻¹)", ylabel="Consensus ΔΔE (kJ mol⁻¹)")
    style_ax(ax)
    ax.legend(loc="upper right", ncol=2, frameon=True, facecolor="#FFFFFF", framealpha=0.92, edgecolor="#CBD5E1")

    # (b) 20-termination x 49-modifier F01 bare-vs-modifier selectivity shift heatmap
    ax = panel_tag(fig.add_subplot(gs[1, :]), "b", "Modifier selectivity shift vs bare F01: ΔΔE_MACE(mod) − ΔΔE_MACE(F01)", pad=22)
    f01 = m1000[m1000.Modifier_ID == "F01_Bare"].set_index("Slab_ID")["ddE_MH1_r2scan_kJ"]
    non_bare = m1000[m1000.Modifier_ID != "F01_Bare"].copy()
    non_bare["ddE_gain_vs_bare"] = non_bare["ddE_MH1_r2scan_kJ"] - non_bare["Slab_ID"].map(f01)

    mods = non_bare[["Modifier_ID", "Mod_Class"]].drop_duplicates()
    groups = {"Hydroxide": "Ctrl.", "Hydrate": "Ctrl.", "Cooperative_Pair": "Paired",
              "Cyclic_Diamine": "Diamine/Poly", "Diamine": "Diamine/Poly", "Polyamine": "Diamine/Poly",
              "Alkanolamine": "Alkanolamine", "Amino_Acid": "Amino acid", "Phosphonate": "Phosphonate"}
    mods["family"] = mods.Mod_Class.map(groups).fillna("Other")
    fams = ["Ctrl.", "Paired", "Diamine/Poly", "Alkanolamine", "Amino acid", "Phosphonate", "Other"]
    mods["family"] = pd.Categorical(mods.family, categories=fams, ordered=True)
    mods = mods.sort_values(["family", "Modifier_ID"])

    mat = non_bare.pivot(index="Slab_ID", columns="Modifier_ID", values="ddE_gain_vs_bare").loc[:, mods.Modifier_ID]
    cmap_hm = DIV_CMAP.copy()
    cmap_hm.set_bad("#F1F5F9")
    im = ax.imshow(mat.to_numpy(), aspect="auto", cmap=cmap_hm, norm=TwoSlopeNorm(vmin=-120, vcenter=0, vmax=120))
    x = -0.5
    for fname, blk in mods.groupby("family", observed=True, sort=True):
        n = len(blk)
        ax.axvline(x, c="white", lw=0.8)
        ax.text(x + n / 2, 1.02, fname, ha="center", va="bottom", transform=ax.get_xaxis_transform(), fontsize=7.5)
        x += n
    ax.set_yticks(range(20), [s.rsplit("_", 1)[0] for s in mat.index], fontsize=7.0)
    ax.set_xticks(range(0, 49, 4), [c.split("_")[0] for c in mat.columns[::4]], fontsize=7.2)
    ax.set(xlabel="Modifier ID (F02–F50, grouped by class)", ylabel="Oxide termination")

    hits = rev50[(rev50.dG_CO2 < 0) & (rev50.ddG_DAC < 0)]
    for sub, mk, fc, lbl in [(rev50, "o", "none", "DFT window (50)"), (hits, "*", "#FACC15", "DAC hits (16)")]:
        sub_f = sub[sub.Modifier_ID.isin(mat.columns)]
        ax.scatter([mat.columns.get_loc(k) for k in sub_f.Modifier_ID],
                   [mat.index.get_loc(k) for k in sub_f.Slab_ID],
                   s=22 if mk == "o" else 48, marker=mk, fc=fc, ec="#111827", lw=0.75, label=lbl, zorder=5)
    cb = fig.colorbar(im, ax=ax, pad=0.015, extend="both")
    cb.set_label("ΔΔE_MACE(mod) − ΔΔE_MACE(bare) (kJ mol⁻¹)\n(<0 = modifier improves CO₂ selectivity)")
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", framealpha=0.9)

    # (c) Coverage intersections
    ax = panel_tag(fig.add_subplot(gs[2, 0]), "c", "Exact coverage-set intersections (n = 1,000)")
    masks = pd.DataFrame({
        "H₂O evaluated": m1000.H2O_Evaluated,
        "4-MLIP scores": m1000.dE_CO2_SuperCons4_kJ.notna(),
        "Readiness": m1000.System_ID.isin(m409.System_ID),
    })
    pat = masks.value_counts()
    ys = np.arange(len(pat))
    lbls = ["All three" if all(k) else (" + ".join(np.array(masks.columns)[list(k)]) or "CO₂ MACE only") for k in pat.index]
    cols_c = [BLUE, TEAL, ORANGE, "#94A3B8", RED]
    ax.barh(ys, pat.to_numpy(), color=cols_c[:len(pat)], height=0.62)
    for y, n in zip(ys, pat):
        ax.text(n + 9, y, str(n), va="center", fontsize=8, fontweight="bold")
    ax.set_yticks(ys, lbls)
    ax.invert_yaxis()
    ax.set(xlim=(0, 560), xlabel="Interfaces", title="")
    panel_tag(ax, "c", "Exact coverage-set intersections (n = 1,000)")
    style_ax(ax, "x")

    # (d) Distribution shift
    ax = panel_tag(fig.add_subplot(gs[2, 1]), "d", "Initial MACE r²SCAN CO₂ binding distribution")
    bins = np.arange(-290, 101, 20)
    ax.hist(m1000.dE_CO2_MH1_r2scan_kJ, bins=bins, weights=np.ones(len(m1000)) * 100 / len(m1000),
            histtype="stepfilled", alpha=0.35, color=PURPLE, label="Full library (1,000)")
    ax.hist(rev50.dE_CO2_MH1_r2scan_kJ, bins=bins, weights=np.ones(len(rev50)) * 100 / len(rev50),
            histtype="step", lw=1.8, color=BLUE, label="DFT window (50)")
    ax.set(xlabel="MACE CO₂ ΔE (kJ mol⁻¹)", ylabel="Within-cohort share (%)")
    style_ax(ax, "y")
    ax.legend(loc="upper left", frameon=True, facecolor="#FFFFFF")

    fig.savefig(OUT / "Fig_1_screening_landscape.png", dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


# ============================================================
# FIGURE 2: MLIP ERRORS, SEPARATED MaxAE, COMPRESSION, R07/R20
# ============================================================
def make_fig_2(rev50, base50, preds, preds3):
    # Use baseline DFT electronic targets for the MLIP benchmark on the 50 DFT-selected triplets
    dft_co2 = base50.dE_CO2_Stage4_kJ.to_numpy()
    dft_h2o = base50.dE_H2O_Stage4_kJ.to_numpy()
    dft_dde = base50.ddE_Selectivity_Stage4_kJ.to_numpy()
    dft = np.column_stack([dft_co2, dft_h2o, dft_dde])

    models = {
        "Selection consensus": np.column_stack([base50.dE_CO2_SuperCons4_kJ, base50.dE_H2O_SuperCons4_kJ, base50.ddE_Selectivity_SuperCons4_kJ]),
        "3-model mean (retrospec.)": np.column_stack([preds3.consensus_CO2_kJ_mol, preds3.consensus_H2O_kJ_mol, preds3.consensus_selectivity_kJ_mol]),
        "MACE r²SCAN": np.column_stack([base50.dE_CO2_MH1_r2scan_kJ, base50.dE_H2O_MH1_r2scan_kJ, base50.ddE_MH1_r2scan_kJ]),
        "SevenNet ODAC23": np.column_stack([base50.dE_CO2_7Net_i12_odac23_kJ, base50.dE_H2O_7Net_i12_odac23_kJ, base50.dE_CO2_7Net_i12_odac23_kJ - base50.dE_H2O_7Net_i12_odac23_kJ]),
        "Orb-v3": np.column_stack([base50.dE_CO2_Orb_v3_D3_kJ, base50.dE_H2O_Orb_v3_noD3_kJ, base50.dE_CO2_Orb_v3_D3_kJ - base50.dE_H2O_Orb_v3_noD3_kJ]),
        "UMA OMat24": np.column_stack([base50.dE_CO2_UMA_omat_kJ, base50.dE_H2O_UMA_omat_kJ, base50.ddE_UMA_omatD3_kJ]),
    }

    fig = plt.figure(figsize=(11.8, 11.6), dpi=300)
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1.05], hspace=0.48, wspace=0.42)

    # (a) Selection-consensus ΔΔE parity
    ax = panel_tag(fig.add_subplot(gs[0, 0]), "a", "Selection consensus ΔΔE parity")
    est = models["Selection consensus"][:, 2]
    ax.plot([-100, 170], [-100, 170], "--", c=GRAY, lw=0.9)
    ax.fill_between([-100, 170], [-115, 155], [-85, 185], color="#DBEAFE", alpha=0.6)
    ax.scatter(dft_dde, est, s=24, c=BLUE, ec="white", lw=0.4, zorder=3)
    for rk, off in [(7, (-32, -12)), (20, (-28, 6)), (37, (-24, -12)), (46, (6, 6))]:
        x, y = dft_dde[rk - 1], est[rk - 1]
        ax.scatter(x, y, s=36, marker="D", c=RED, ec="white", lw=0.5, zorder=4)
        ax.annotate(f"R{rk:02d}", (x, y), xytext=off, textcoords="offset points", fontsize=7.5, fontweight="bold")
    ax.set(xlim=(-100, 170), ylim=(-100, 170), xlabel="DFT ΔΔE (kJ mol⁻¹)", ylabel="Selection consensus ΔΔE (kJ mol⁻¹)")
    style_ax(ax)

    # (b) Separated MaxAE by target (CO2, H2O, ddE)
    ax = panel_tag(fig.add_subplot(gs[0, 1]), "b", "MaxAE by target (R07 peak)")
    mnames = ["Sel. cons.", "3-mod.", "MACE", "SevenNet", "Orb-v3", "UMA"]
    keys = list(models.keys())
    x = np.arange(len(keys))
    w = 0.25
    t_cols = [BLUE, TEAL, RED]
    for j, (tname, c) in enumerate(zip(["CO₂ ΔE", "H₂O ΔE", "ΔΔE (all peak at R07)"], t_cols)):
        maxes = [np.abs(models[k][:, j] - dft[:, j]).max() for k in keys]
        ax.bar(x + (j - 1) * w, maxes, w, color=c, label=tname, alpha=0.9)
    ax.set_xticks(x, mnames, fontsize=7.0, rotation=24, ha="right")
    ax.set(ylabel="MaxAE (kJ mol⁻¹)", ylim=(0, 218))
    ax.legend(loc="upper left", fontsize=6.6, frameon=True, facecolor="#FFFFFF")
    style_ax(ax, "y")

    # (c) CO2 residuals vs DFT showing compression
    ax = panel_tag(fig.add_subplot(gs[0, 2]), "c", "CO₂ residual vs DFT (compression)")
    res_co2 = models["Selection consensus"][:, 0] - dft_co2
    ax.axhline(0, c=GRAY, ls="--", lw=0.9)
    ax.scatter(dft_co2, res_co2, s=24, c=BLUE, ec="white", lw=0.4, zorder=3)
    slope, intercept = np.polyfit(dft_co2, res_co2, 1)
    xs = np.linspace(dft_co2.min(), dft_co2.max(), 50)
    ax.plot(xs, slope * xs + intercept, c=RED, lw=1.2, ls="-", label=f"Slope = {slope:.2f}")
    ax.scatter(dft_co2[46], res_co2[46], s=44, marker="D", c=ORANGE, ec="white", zorder=4)
    ax.annotate("R47 (+53 kJ/mol\nunderprediction)", (dft_co2[46], res_co2[46]),
                xytext=(32, -8), textcoords="offset points", fontsize=7.0, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=ORANGE, lw=0.8))
    ax.set(xlabel="DFT CO₂ ΔE (kJ mol⁻¹)", ylabel="MLIP − DFT CO₂ ΔE (kJ mol⁻¹)")
    ax.legend(loc="lower left", fontsize=7.5, frameon=True, facecolor="#FFFFFF")
    style_ax(ax)

    # (d) Joint MAE across n=50, 47, 46
    ax = panel_tag(fig.add_subplot(gs[1, 0]), "d", "Joint MAE across exclusion subsets")
    idx47 = base50.index[base50.Clean_Hamiltonian].to_numpy() - 1
    idx46 = base50.index[base50.Clean_Hamiltonian & (base50.index != 7)].to_numpy() - 1
    subsets = [("All 50", np.arange(50), BLUE), ("n=47 (clean)", idx47, TEAL), ("n=46 (−R07)", idx46, ORANGE)]
    xx = np.arange(len(keys))
    for s_i, (slbl, sidx, c) in enumerate(subsets):
        jmaes = [np.mean(np.abs(models[k][sidx] - dft[sidx])) for k in keys]
        ax.bar(xx + (s_i - 1) * 0.25, jmaes, 0.24, color=c, label=slbl)
    ax.set_xticks(xx, mnames, fontsize=7.0, rotation=24, ha="right")
    ax.set(ylabel="Joint MAE (kJ mol⁻¹)", ylim=(0, 24.5))
    ax.legend(loc="upper left", ncol=2, fontsize=6.4, frameon=True, facecolor="#FFFFFF")
    style_ax(ax, "y")

    # (e) Enlarged failure-mode structures for R07 and R20 with large readable labels
    gs_e = gs[1, 1:].subgridspec(1, 4, wspace=0.06)
    e_specs = [
        (7, "h2o", "MLIP", "R07 H₂O (MLIP)"),
        (7, "h2o", "DFT", "R07 H₂O (DFT dissoc.)"),
        (20, "host", "MLIP", "R20 Host (MLIP)"),
        (20, "host", "DFT", "R20 Host (DFT H-shift)"),
    ]
    for col_i, (rk, sp, src, ttl) in enumerate(e_specs):
        ax = fig.add_subplot(gs_e[0, col_i])
        sid = base50.loc[rk, "System_ID"]
        if src == "DFT":
            atoms = read_atoms(str(S4 / f"Rank_{rk:02d}_{sid}" / sp / "CONTCAR"))
        else:
            fn = "POSCAR_host" if sp == "host" else f"POSCAR_{sp}_win"
            atoms = read_atoms(str(ROOT / "v6_poscars_top50_cache" / sid / fn))
        syms = atoms.get_chemical_symbols()
        host_atoms = read_atoms(str(S4 / f"Rank_{rk:02d}_{sid}" / "host" / "CONTCAR"))
        h_cnt = Counter(host_atoms.get_chemical_symbols())
        ads = []
        if sp == "h2o":
            for sym, cnt in (("O", 1), ("H", 2)):
                idx = np.where(np.asarray(syms) == sym)[0]
                ads.extend(idx[-cnt:].tolist())
            ctr = ads[0]
        else:
            ctr = 27 if 27 < len(syms) else [i for i, s in enumerate(syms) if s == "H"][-1]
        vecs, _ = unwrap_fragments(atoms, ctr)
        d1 = np.array([0.84, 0.54, 0]); d1 /= np.linalg.norm(d1)
        d2 = np.array([-0.18, 0.28, 0.943]); d2 /= np.linalg.norm(d2)
        d3 = np.cross(d1, d2)
        xyz = vecs @ np.stack([d1, d2, d3], axis=1)
        sel = [i for i, v in enumerate(vecs) if np.linalg.norm(v) < 4.0 or i in ads]
        fg = set(ads) if sp != "host" else {ctr}
        bonds = bonds_for_positions(atoms, vecs, sel)
        render_metallic(ax, xyz, syms, sel, bonds, fg, size=1.45, stick=0.85)
        ax.set(xlim=(-4.1, 4.1), ylim=(-4.0, 4.0), aspect="equal")
        ax.axis("off")
        ax.set_title(ttl, fontsize=7.6, fontweight="bold", pad=2)
        if rk == 20 and sp == "host":
            for ai, pos_txt in [(6, (-3.1, -2.9)), (12, (3.1, -2.5)), (27, (0.0, 3.2))]:
                if ai < len(syms):
                    ax.annotate(f"{syms[ai]}{ai+1}", xyz[ai, :2], xytext=pos_txt, fontsize=8.0, fontweight="bold",
                                ha="center", va="center", zorder=1000,
                                bbox=dict(fc="#FFFFFF", ec="#475569", lw=0.6, pad=1.2),
                                arrowprops=dict(arrowstyle="->", color=INK, lw=0.9))
    fig.text(0.41, 0.625, "(e)  Failure-mode structures: R07 (dissoc. H₂O) & R20 (proton rearrangement)", fontsize=9.0, fontweight="bold", color=INK)

    # (f) CO2 absolute error by oxide family (n=50, note CeO2 contains R20)
    ax = panel_tag(fig.add_subplot(gs[2, :]), "f", "CO₂ MAE across oxide families (n = 50 total; CeO₂ subset includes R20)")
    ox_col = base50["Slab_ID"].apply(lambda s: re.split(r"[-(]", s, maxsplit=1)[0])
    df_ox = pd.DataFrame({"Oxide": ox_col, "err": np.abs(models["Selection consensus"][:, 0] - dft_co2)})
    grp = df_ox.groupby("Oxide").agg(n=("err", "count"), mae=("err", "mean"), std=("err", "std")).sort_values("mae", ascending=False)
    xx = np.arange(len(grp))
    ax.bar(xx, grp["mae"], yerr=grp["std"].fillna(0), capsize=3, color=BLUE, alpha=0.82, width=0.58)
    lbls = [f"{k}\n(n={n}{', *R20' if k=='CeO2' else ''})" for k, n in zip(grp.index, grp["n"])]
    ax.set_xticks(xx, lbls, fontsize=7.6)
    ax.set(ylabel="Selection consensus CO₂ MAE (kJ mol⁻¹)")
    style_ax(ax, "y")

    fig.savefig(OUT / "Fig_2_mlip_errors.png", dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


# ============================================================
# FIGURE 3: BENCHMARK RANKING WITHIN DFT-SELECTED WINDOW + CIs
# ============================================================
def make_fig_3(metrics, base50, preds3):
    boot = metrics["bootstrap_cis"]
    dft_dde = base50.ddE_Selectivity_Stage4_kJ.to_numpy()
    dft_co2 = base50.dE_CO2_Stage4_kJ.to_numpy()
    dft_h2o = base50.dE_H2O_Stage4_kJ.to_numpy()
    dft = np.column_stack([dft_co2, dft_h2o, dft_dde])
    pos = dft_dde < 0  # 25 positive electronic-selectivity cases in the 50-case window

    models = [
        ("Selection consensus", np.column_stack([base50.dE_CO2_SuperCons4_kJ, base50.dE_H2O_SuperCons4_kJ, base50.ddE_Selectivity_SuperCons4_kJ]), BLUE, "-"),
        ("3-model mean (retrospec.)", np.column_stack([preds3.consensus_CO2_kJ_mol, preds3.consensus_H2O_kJ_mol, preds3.consensus_selectivity_kJ_mol]), RED, "--"),
        ("SevenNet ODAC23", np.column_stack([base50.dE_CO2_7Net_i12_odac23_kJ, base50.dE_H2O_7Net_i12_odac23_kJ, base50.dE_CO2_7Net_i12_odac23_kJ - base50.dE_H2O_7Net_i12_odac23_kJ]), TEAL, "-."),
        ("MACE r²SCAN", np.column_stack([base50.dE_CO2_MH1_r2scan_kJ, base50.dE_H2O_MH1_r2scan_kJ, base50.ddE_MH1_r2scan_kJ]), ORANGE, ":"),
        ("Orb-v3", np.column_stack([base50.dE_CO2_Orb_v3_D3_kJ, base50.dE_H2O_Orb_v3_noD3_kJ, base50.dE_CO2_Orb_v3_D3_kJ - base50.dE_H2O_Orb_v3_noD3_kJ]), PURPLE, ":"),
    ]

    fig = plt.figure(figsize=(12.2, 10.0), dpi=300)
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.44, wspace=0.45)

    # (a) Top-N DFT top-10 recovery within the 50-case window
    ax = panel_tag(fig.add_subplot(gs[0, 0]), "a", "Top-10 recovery in window")
    top10_dft = set(np.argsort(dft_dde)[:10])
    budgets = np.arange(1, 26)
    # Hypergeometric expectation + random 5-95% band
    mean_rand = budgets * (10 / 50.0)
    sd_rand = np.sqrt(budgets * (10 / 50.0) * (40 / 50.0) * (50 - budgets) / 49.0)
    ax.fill_between(budgets, np.maximum(0, mean_rand - 1.645 * sd_rand), np.minimum(10, mean_rand + 1.645 * sd_rand),
                    color="#E2E8F0", label="Random 5–95% band")
    ax.plot(budgets, mean_rand, ":", c=GRAY, lw=1.0)
    for mname, arr, col, ls in models:
        order = np.argsort(arr[:, 2])
        rec = [len(set(order[:b]) & top10_dft) for b in budgets]
        ax.plot(budgets, rec, color=col, ls=ls, lw=1.6, label=mname)
    ax.set(xlim=(1, 25), ylim=(0, 10.4), xlabel="Screening budget (top N in window)", ylabel="DFT top-10 hits recovered")
    ax.legend(loc="lower right", fontsize=6.6, frameon=True, facecolor="#FFFFFF")
    style_ax(ax)

    # (b) Precision-Recall curves
    ax = panel_tag(fig.add_subplot(gs[0, 1]), "b", "Precision–recall (ΔΔE < 0)")
    for mname, arr, col, ls in models[:4]:
        order = np.argsort(arr[:, 2])
        tp = np.cumsum(pos[order])
        prec = tp / np.arange(1, 51)
        rec = tp / np.sum(pos)
        ap = float(np.sum(prec * pos[order]) / np.sum(pos))
        ax.step(rec, prec, where="post", color=col, ls=ls, lw=1.6, label=f"{mname} (AP={ap:.3f})")
    ax.axhline(np.mean(pos), ls=":", c=GRAY, lw=1.0, label="Baseline rate (0.50)")
    d_ap = boot["paired_diff_recorded_minus_3model"]["dAP"]
    ax.text(0.04, 0.12, f"ΔAP (3-mod − Sel. cons.):\n{d_ap['mean_diff']:+.3f} (95% CI {d_ap['ci95'][0]:+.3f} to {d_ap['ci95'][1]:+.3f})",
            transform=ax.transAxes, fontsize=7.0, bbox=dict(fc="#F8FAFC", ec="#94A3B8", lw=0.7, pad=3))
    ax.set(xlim=(0, 1.02), ylim=(0.40, 1.03), xlabel="Recall", ylabel="Precision")
    ax.legend(loc="lower left", fontsize=6.4, bbox_to_anchor=(0, 0.25), frameon=True, facecolor="#FFFFFF")
    style_ax(ax)

    # (c) Electronic rank vs rank + DAC hits
    ax = panel_tag(fig.add_subplot(gs[0, 2]), "c", "Consensus vs DFT ΔΔE rank")
    rk_dft = pd.Series(dft_dde, index=base50.index).rank(method="min")
    rk_ml = pd.Series(models[0][1][:, 2], index=base50.index).rank(method="min")
    hits_idx = {int(h["rank_id"][1:]) for h in metrics["revised_dac_hits"]}
    non_hit = [r for r in base50.index if r not in hits_idx]
    ax.plot([1, 50], [1, 50], "--", c=GRAY, lw=0.8)
    ax.scatter(rk_dft.loc[non_hit], rk_ml.loc[non_hit], s=24, c="#94A3B8", label="Non-DAC (34)", zorder=2)
    ax.scatter(rk_dft.loc[list(hits_idx)], rk_ml.loc[list(hits_idx)], s=38, c=TEAL, ec=INK, lw=0.5, label="Revised DAC hits (16)", zorder=3)
    ax.set(xlim=(0, 52), ylim=(0, 52), xlabel="DFT ΔΔE rank (1 = best)", ylabel="Selection consensus ΔΔE rank")
    ax.legend(loc="upper left", fontsize=7.2, frameon=True, facecolor="#FFFFFF")
    style_ax(ax)

    # (d) Spread calibration (60% / 84% coverage, stated uncalibrated)
    ax = panel_tag(fig.add_subplot(gs[1, 0]), "d", "Spread vs absolute CO₂ error (uncalibrated)")
    sig = base50.Spread_4Lab_CO2_kJ.to_numpy()
    err = models[0][1][:, 0] - dft_co2
    xs = np.linspace(0, sig.max() + 5, 50)
    ax.fill_between(xs, -2 * xs, 2 * xs, color="#F1F5F9", label="±2σ guide (84% empirical)")
    ax.fill_between(xs, -xs, xs, color="#DBEAFE", label="±1σ guide (60% empirical)")
    ax.axhline(0, c=GRAY, ls="--", lw=0.8)
    ax.scatter(sig, err, s=22, c=BLUE, ec="white", lw=0.4, zorder=3)
    ax.set(xlabel="Ensemble spread σ(CO₂) (kJ mol⁻¹)", ylabel="MLIP − DFT CO₂ ΔE (kJ mol⁻¹)")
    ax.legend(loc="lower right", fontsize=6.6, frameon=True, facecolor="#FFFFFF")
    style_ax(ax)

    # (e) Paired bootstrap CIs vs Selection consensus
    row2 = gs[1, :].subgridspec(1, 2, width_ratios=[0.95, 1.55], wspace=0.48)
    # Re-assign (d) to row2[0] cleanly: remove earlier g[1,0] axis if we put it in row2[0], wait let's adjust (d) above!
    ax_old = fig.axes[-1]
    ax_old.remove()
    ax = panel_tag(fig.add_subplot(row2[0, 0]), "d", "Spread vs CO₂ error (uncalibrated)")
    ax.fill_between(xs, -2 * xs, 2 * xs, color="#F1F5F9", label="±2σ guide (84% empirical)")
    ax.fill_between(xs, -xs, xs, color="#DBEAFE", label="±1σ guide (60% empirical)")
    ax.axhline(0, c=GRAY, ls="--", lw=0.8)
    ax.scatter(sig, err, s=22, c=BLUE, ec="white", lw=0.4, zorder=3)
    ax.set(xlabel="Ensemble spread σ(CO₂) (kJ mol⁻¹)", ylabel="MLIP − DFT CO₂ ΔE (kJ mol⁻¹)")
    ax.legend(loc="lower right", fontsize=6.6, frameon=True, facecolor="#FFFFFF")
    style_ax(ax)

    ax = panel_tag(fig.add_subplot(row2[0, 1]), "e", "Joint MAE & paired bootstrap 95% CIs (n = 50)")
    comp_df = pd.read_csv(REV / "consensus_development_20261130" / "three_model_paired_comparisons.csv")
    rec_c = boot["recorded_consensus"]
    m3_c = boot["three_model_mean"]
    d_j = boot["paired_diff_recorded_minus_3model"]["dMAE_joint"]
    lbls_e = ["Sel. consensus", "3-model mean", "MACE r²SCAN", "SevenNet ODAC23", "Orb-v3", "UMA OMat24"]
    jmaes_e = [
        rec_c["MAE_joint"],
        m3_c["MAE_joint"],
        np.mean(np.abs(models[3][1] - dft)),
        np.mean(np.abs(models[2][1] - dft)),
        np.mean(np.abs(models[4][1] - dft)),
        np.mean(np.abs(np.column_stack([base50.dE_CO2_UMA_omat_kJ, base50.dE_H2O_UMA_omat_kJ, base50.ddE_UMA_omatD3_kJ]) - dft)),
    ]
    cols_e = [BLUE, RED, ORANGE, TEAL, PURPLE, "#64748B"]
    yy = np.arange(len(lbls_e))
    ax.barh(yy, jmaes_e, color=cols_e, height=0.56, alpha=0.88)
    for yi, jm in zip(yy, jmaes_e):
        ax.text(jm + 0.35, yi, f"{jm:.2f}", va="center", fontsize=8.0, fontweight="bold")
    ax.text(0.49, 0.72,
            f"Paired diff. (Sel. cons. − 3-model, B=10,000):\n"
            f"ΔMAE_joint = +{d_j['mean_diff']:.2f} kJ mol⁻¹ (95% CI {d_j['ci95'][0]:+.2f}..{d_j['ci95'][1]:+.2f})\n"
            f"ΔAP = {boot['paired_diff_recorded_minus_3model']['dAP']['mean_diff']:+.3f} "
            f"(95% CI {boot['paired_diff_recorded_minus_3model']['dAP']['ci95'][0]:+.3f}..{boot['paired_diff_recorded_minus_3model']['dAP']['ci95'][1]:+.3f})",
            transform=ax.transAxes, fontsize=7.0, bbox=dict(fc="#F8FAFC", ec="#94A3B8", lw=0.8, pad=3.5))
    ax.set_yticks(yy, lbls_e)
    ax.invert_yaxis()
    ax.set(xlim=(0, 34), xlabel="Joint MAE across (CO₂, H₂O, ΔΔE) (kJ mol⁻¹)")
    style_ax(ax, "x")

    fig.savefig(OUT / "Fig_3_benchmark_ranking.png", dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


# ============================================================
# FIGURE 4: DFT ENERGETICS, LEGEND FIXES, WATERFALL
# ============================================================
def make_fig_4(metrics, rev50):
    fig = plt.figure(figsize=(11.8, 12.2), dpi=300)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.05, 0.95, 1.1], hspace=0.58, wspace=0.32)

    motif_cols = {
        "carbonate/bicarbonate": BLUE,
        "carbamate": ORANGE,
        "bent/activated": TEAL,
        "physisorbed": PURPLE,
    }
    clean = rev50[rev50.Clean_Hamiltonian].copy()

    # (a) Electronic CO2 vs H2O (legend ABOVE plot so R07 at -56.6, -206.7 is completely visible)
    ax = panel_tag(fig.add_subplot(gs[0, 0]), "a", "Electronic CO₂ vs H₂O (n = 50; AFM Cr₂O₃)", pad=36)
    ax.plot([-220, 30], [-220, 30], "--", c=GRAY, lw=0.9)
    for mcls, col in motif_cols.items():
        sub = clean[clean.co2_class == mcls]
        ax.scatter(sub.dE_CO2_Stage4_kJ, sub.dE_H2O_Stage4_kJ, s=28, c=col, ec="white", lw=0.4, label=f"{mcls} ({len(sub)})", zorder=3)
    flagged = rev50[~rev50.Clean_Hamiltonian]
    ax.scatter(flagged.dE_CO2_Stage4_kJ, flagged.dE_H2O_Stage4_kJ, s=36, marker="D", c=RED, ec="white", lw=0.5, label=f"Flagged ({len(flagged)}: R20, R37)", zorder=4)
    ax.scatter(rev50.loc[7, "dE_CO2_Stage4_kJ"], rev50.loc[7, "dE_H2O_Stage4_kJ"], s=54, fc="none", ec=INK, lw=1.2, zorder=5)
    ax.annotate("R07 (dissoc. H₂O)", (rev50.loc[7, "dE_CO2_Stage4_kJ"], rev50.loc[7, "dE_H2O_Stage4_kJ"]),
                xytext=(-78, 10), textcoords="offset points", fontsize=7.5, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=INK, lw=0.8))
    ax.set(xlim=(-220, 30), ylim=(-225, 30), xlabel="DFT CO₂ ΔE (kJ mol⁻¹)", ylabel="DFT H₂O ΔE (kJ mol⁻¹)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=6.4, frameon=False)
    style_ax(ax)

    # (b) DAC free-energy decision window (16 hits, AFM + escaped R49; legend ABOVE plot so R07 is visible)
    ax = panel_tag(fig.add_subplot(gs[0, 1]), "b", "DAC window (298.15 K, 400 ppm CO₂, 50% RH)", pad=36)
    xs_w = np.linspace(-100, 50, 100)
    ax.fill_between(xs_w, xs_w, 55, where=(xs_w < 0), color="#DCFCE7", alpha=0.65, label="DAC window (ΔG_CO2<0 & ΔΔG<0)")
    ax.plot([-100, 50], [-100, 50], "--", c=GRAY, lw=0.9)
    ax.axvline(0, c=GRAY, ls=":", lw=0.8)
    hits = rev50[(rev50.dG_CO2 < 0) & (rev50.ddG_DAC < 0)]
    non = rev50[~rev50.index.isin(hits.index) & rev50.Clean_Hamiltonian]
    ax.scatter(non.dG_CO2, non.ddG_DAC, s=24, c="#94A3B8", label=f"Non-DAC clean ({len(non)})", zorder=3)
    ax.scatter(hits.dG_CO2, hits.ddG_DAC, s=34, c=TEAL, ec=INK, lw=0.5, label=f"Revised DAC hits ({len(hits)})", zorder=4)
    ax.scatter(flagged.dG_CO2, flagged.ddG_DAC, s=36, marker="D", c=RED, label="Flagged (R20, R37)", zorder=4)
    for rk, off in [(29, (6, -10)), (49, (-30, -14)), (23, (6, 4)), (47, (6, -6)), (7, (-65, -4))]:
        ax.annotate(f"R{rk:02d}", (rev50.loc[rk, "dG_CO2"], rev50.loc[rk, "ddG_DAC"]),
                    xytext=off, textcoords="offset points", fontsize=7.2, fontweight="bold")
    ax.set(xlim=(-95, 45), ylim=(-145, 55), xlabel="DFT CO₂ ΔG (kJ mol⁻¹)", ylabel="DFT H₂O ΔG (kJ mol⁻¹)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=6.4, frameon=False)
    style_ax(ax)

    # (c) Motif selectivity distribution with black median bar explicitly labeled
    ax = panel_tag(fig.add_subplot(gs[1, 0]), "c", "Selectivity ΔΔG by CO₂ motif (black bar = median)")
    order_m = ["carbonate/bicarbonate", "bent/activated", "carbamate", "physisorbed"]
    lbl_m = ["Carbonate/\nbicarb. (19)", "Bent/\nactiv. (4)", "Carbamate\n(23)", "Physisorb.\n(2)"]
    data_m = [clean.loc[clean.co2_class == m, "ddG_DAC"].to_numpy() for m in order_m]
    bp = ax.boxplot(data_m, positions=range(4), widths=0.45, patch_artist=True, showfliers=False,
                    medianprops=dict(color="#000000", linewidth=2.3))
    for patch, m in zip(bp["boxes"], order_m):
        patch.set_facecolor(motif_cols[m]); patch.set_alpha(0.35); patch.set_edgecolor(INK)
    rng = np.random.default_rng(7)
    for i, (vals, m) in enumerate(zip(data_m, order_m)):
        ax.scatter(np.full_like(vals, i, dtype=float) + rng.uniform(-0.12, 0.12, len(vals)), vals,
                   s=18, c=motif_cols[m], alpha=0.85, zorder=3)
    ax.axhline(0, c=GRAY, ls="--", lw=0.8)
    ax.plot([], [], color="#000000", lw=2.3, label="Black bar = group median")
    ax.legend(loc="upper left", fontsize=7.2, frameon=True, facecolor="#FFFFFF")
    ax.set_xticks(range(4), lbl_m, fontsize=7.4)
    ax.set(ylabel="Thermochemical ΔΔG (kJ mol⁻¹)")
    style_ax(ax, "y")

    # (d) Modifier class stratification (clean protocol n=48)
    ax = panel_tag(fig.add_subplot(gs[1, 1]), "d", "Selectivity across oxide & modifier classes (n = 48)")
    mc_grp = clean.groupby("Mod_Class").agg(n=("ddG_DAC", "count"), med=("ddG_DAC", "median")).sort_values("med")
    yy = np.arange(len(mc_grp))
    ax.barh(yy, mc_grp["med"], color=[TEAL if v < 0 else ORANGE for v in mc_grp["med"]], height=0.6, alpha=0.85)
    for yi, (k, row) in enumerate(mc_grp.iterrows()):
        ax.text(row["med"] + (1.0 if row["med"] >= 0 else -1.0), yi, f"{row['med']:.1f} (n={int(row['n'])})",
                va="center", ha="left" if row["med"] >= 0 else "right", fontsize=7.0)
    ax.axvline(0, c=INK, lw=0.8)
    ax.set_yticks(yy, [k.replace("_", " ") for k in mc_grp.index], fontsize=7.2)
    ax.invert_yaxis()
    ax.set(xlim=(-32, 42), xlabel="Median ΔΔG (kJ mol⁻¹)")
    style_ax(ax, "x")

    # (f) Signed waterfall decomposition across all 16 DAC hits
    ax = panel_tag(fig.add_subplot(gs[2, :]), "e", "Signed thermodynamic waterfall for all 16 revised DAC hits (ΔE → +ΔZPE/H_th → −TΔS = ΔG)", pad=26)
    hits_s = hits.sort_values("ddG_DAC")
    xx = np.arange(len(hits_s))
    dE = hits_s.dE_CO2_Stage4_kJ.to_numpy()
    dH_minus_dE = hits_s.dH_CO2.to_numpy() - dE
    mTS = hits_s.dG_CO2.to_numpy() - hits_s.dH_CO2.to_numpy()
    dG = hits_s.dG_CO2.to_numpy()

    ax.bar(xx - 0.18, dE, 0.34, color=BLUE, label="ΔE_elec(CO₂)")
    # Stack ΔH_th on top of dE (typically slightly positive +3 to +5 kJ/mol) and −TΔS+conc upward from dE+dH_th
    ax.bar(xx - 0.18, dH_minus_dE, 0.34, bottom=dE, color=TEAL, label="+Δ(ZPE + H_th)")
    ax.bar(xx - 0.18, mTS, 0.34, bottom=dE + dH_minus_dE, color=ORANGE, alpha=0.88, label="+T(−ΔS + gas μ_corr)")
    ax.scatter(xx - 0.18, dG, s=36, marker="_", color=INK, lw=2.2, zorder=5, label="Net ΔG(CO₂)")
    ax.bar(xx + 0.18, hits_s.dG_H2O.to_numpy(), 0.34, color="#94A3B8", label="Net ΔG(H₂O)")
    ax.axhline(0, c=INK, lw=0.8)
    ax.set_xticks(xx, [f"R{r:02d}" for r in hits_s.index], fontsize=7.8, fontweight="bold")
    ax.set(ylim=(-150, 14), ylabel="Free-energy contribution (kJ mol⁻¹)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=5, fontsize=7.0, frameon=False)
    style_ax(ax, "y")

    fig.savefig(OUT / "Fig_4_dft_energetics.png", dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


# ============================================================
# FIGURE 5: NEW TOP-5 LEADS (R29, R49, R23, R50, R12) — 5x2 UNWRAPPED GRID
# ============================================================
def make_fig_5(metrics, rev50):
    top5 = [29, 49, 23, 50, 12]
    top_cols = {29: BLUE, 49: ORANGE, 23: TEAL, 50: PURPLE, 12: RED}
    short_names = {29: "R29 ZnO/DBN", 49: "R49 ZrO₂/MEA", 23: "R23 ZnO/Pip", 50: "R50 ZrO₂/DETA", 12: "R12 ZrO₂/EDA"}
    nm_info = metrics["table3_and_descriptors"]["nm_distances"]

    fig = plt.figure(figsize=(11.5, 13.8), dpi=300)
    gs = fig.add_gridspec(3, 2, height_ratios=[2.35, 0.95, 0.95], hspace=0.38, wspace=0.30)

    # (a) 5 x 2 unwrapped structural grid (row = Top-5 candidate, col 0 = CO2, col 1 = H2O)
    sg = gs[0, :].subgridspec(5, 2, wspace=0.06, hspace=0.22)
    fig.text(0.06, 0.91, "(a)  Relaxed CO₂- and H₂O-bound active sites (5 × 2 unwrapped grid with N–M distances)",
             fontsize=9.6, fontweight="bold", color=INK)

    for row_i, rk in enumerate(top5):
        sid = rev50.loc[rk, "System_ID"]
        host_atoms = read_atoms(str(S4 / f"Rank_{rk:02d}_{sid}" / "host" / "CONTCAR"))
        h_cnt = Counter(host_atoms.get_chemical_symbols())
        for col_i, sp in enumerate(("co2", "h2o")):
            ax = fig.add_subplot(sg[row_i, col_i])
            if rk == 49 and sp == "co2":
                atoms = read_atoms(str(CRIT / "r49_co2_escape_relax" / "CONTCAR"))
            else:
                atoms = read_atoms(str(S4 / f"Rank_{rk:02d}_{sid}" / sp / "CONTCAR"))
            syms = atoms.get_chemical_symbols()
            ads = []
            for sym, cnt in ({"C": 1, "O": 2}.items() if sp == "co2" else {"O": 1, "H": 2}.items()):
                idx = np.where(np.asarray(syms) == sym)[0]
                ads.extend(idx[-cnt:].tolist())
            # Center unwrapping on surface anchor metal (M nearest to modifier N/O) so modifier & H2O stay on one continuous slab patch
            n_or_o = [i for i, s in enumerate(syms) if (s == "N") or (rk == 49 and s == "O" and i >= len(host_atoms) - 10)]
            m_idxs = [i for i, s in enumerate(syms) if s in ("Zn", "Zr")]
            if n_or_o and m_idxs:
                ctr = min((atoms.get_distance(ni, mi, mic=True), mi) for ni in n_or_o for mi in m_idxs)[1]
            else:
                ctr = ads[0]
            vecs, frags = unwrap_fragments(atoms, ctr)
            # Keep ALL modifier + adsorbate fragment atoms plus slab atoms within 4.2 A of any mod/ads atom
            fg_frags = set(ads) | {ctr}
            for comp in frags:
                if any(syms[i] in ("C", "N") for i in comp) or any(i in ads for i in comp):
                    fg_frags.update(comp)
            fg_vecs = vecs[list(fg_frags)]
            sel_set = set(fg_frags)
            for i, v in enumerate(vecs):
                if np.min(np.linalg.norm(fg_vecs - v, axis=1)) < 4.2:
                    sel_set.add(i)
            sel = sorted(sel_set)
            d1 = np.array([0.84, 0.54, 0]); d1 /= np.linalg.norm(d1)
            d2 = np.array([-0.18, 0.28, 0.943]); d2 /= np.linalg.norm(d2)
            d3 = np.cross(d1, d2)
            xyz = vecs @ np.stack([d1, d2, d3], axis=1)
            bonds = bonds_for_positions(atoms, vecs, sel)
            render_metallic(ax, xyz, syms, sel, bonds, set(ads), size=1.12, stick=0.75)
            disp = xyz[list(fg_frags), :2]
            cx, cy = disp.mean(axis=0)
            half = 6.0
            ax.set(xlim=(cx - half * 1.45, cx + half * 1.45), ylim=(cy - half * 0.78, cy + half * 0.78), aspect="equal")
            ax.axis("off")
            nm_d = nm_info[f"R{rk}"][sp]["min_dist_A"]
            nm_lbl = f"N–M = {nm_d:.2f} Å" if rk != 49 else f"O-anc; N–Zr = {nm_d:.2f} Å"
            sp_lbl = "CO₂" if sp == "co2" else "H₂O"
            ax.set_title(f"{short_names[rk]} ({sp_lbl})  |  {nm_lbl}", fontsize=8.0, fontweight="bold", pad=2)

    # (b) Separate free-energy levels (NO pathway lines connecting CO2 and H2O!)
    ax = panel_tag(fig.add_subplot(gs[1, 0]), "b", "Separate CO₂ and H₂O adsorption free energies (298.15 K)")
    xx = np.arange(len(top5))
    dg_co2 = [rev50.loc[r, "dG_CO2"] for r in top5]
    dg_h2o = [rev50.loc[r, "dG_H2O"] for r in top5]
    ax.bar(xx - 0.18, dg_co2, 0.34, color=BLUE, label="ΔG(CO₂) [400 ppm]")
    ax.bar(xx + 0.18, dg_h2o, 0.34, color=ORANGE, label="ΔG(H₂O) [50% RH]")
    for xi, cval, hval, rk in zip(xx, dg_co2, dg_h2o, top5):
        ax.text(xi - 0.18, cval - 1.5, f"{cval:.1f}", ha="center", va="top", fontsize=7.0, fontweight="bold", color=BLUE)
        ax.text(xi + 0.18, hval - 1.5, f"{hval:.1f}", ha="center", va="top", fontsize=7.0, fontweight="bold", color=ORANGE)
    ax.axhline(0, c=INK, lw=0.8)
    ax.set_xticks(xx, [f"R{r}" for r in top5], fontweight="bold")
    ax.set(ylim=(-52, 6), ylabel="Adsorption ΔG (kJ mol⁻¹)")
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF")
    style_ax(ax, "y")

    # (c) T-RH CO2 free energy curve at 400 ppm
    ax = panel_tag(fig.add_subplot(gs[1, 1]), "c", "CO₂ ΔG vs temperature at 400 ppm (site-matched RRHO)")
    T_grid = np.linspace(273.15, 500, 46)
    gas_co2_pos = parse_poscar(S4 / "Gas_CO2" / "CONTCAR")
    gas_co2_freqs = parse_vib_outcar(S5_DECKS / "Gas_CO2_vib" / "OUTCAR")["real_cm1"]
    _, _, _, = None, None, None
    txt_gc = (S4 / "Gas_CO2" / "OUTCAR").read_text(errors="ignore")
    e_gc = float(re.findall(r"free\s+energy\s+TOTEN\s*=\s*([-\d.E+]+)", txt_gc)[-1])

    def tot_e(p: Path):
        t = p.read_text(errors="ignore")
        return float(re.findall(r"free\s+energy\s+TOTEN\s*=\s*([-\d.E+]+)", t)[-1])

    for rk in top5:
        sid = rev50.loc[rk, "System_ID"]
        e_h = tot_e(S4 / f"Rank_{rk:02d}_{sid}" / "host" / "OUTCAR")
        f_h = parse_vib_outcar(S5_DECKS / f"Rank_{rk:02d}_{sid}" / "host_vib" / "OUTCAR")["real_cm1"]
        if rk == 49:
            e_c = tot_e(CRIT / "r49_co2_escape_relax" / "OUTCAR")
            f_c = parse_vib_outcar(CRIT / "r49_co2_escape_vib" / "OUTCAR")["real_cm1"]
        else:
            e_c = tot_e(S4 / f"Rank_{rk:02d}_{sid}" / "co2" / "OUTCAR")
            f_c = parse_vib_outcar(S5_DECKS / f"Rank_{rk:02d}_{sid}" / "co2_vib" / "OUTCAR")["real_cm1"]
        vals = [compute_dac_free_energy(e_c, e_h, e_gc, f_c, f_h,
                ideal_gas_thermo(gas_co2_pos, gas_co2_freqs, "linear", 2, T=float(T), p_bar=0.0004), T=float(T))["dG_ads_kJ"]
                for T in T_grid]
        ax.plot(T_grid, vals, color=top_cols[rk], lw=1.7, label=f"R{rk}")
    ax.axhline(0, c=GRAY, ls="--", lw=0.9)
    ax.set(xlim=(273, 500), xlabel="Temperature (K)", ylabel="CO₂ ΔG(400 ppm) (kJ mol⁻¹)")
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", ncol=2)
    style_ax(ax)

    # (d) Bare vs functionalized support electronic selectivity
    ax = panel_tag(fig.add_subplot(gs[2, :]), "d", "Bare support vs functionalized selectivity (electronic ΔΔE): support vs modifier contribution")
    sr = json.loads((REV / "scientific_review.json").read_text())["triplets"]
    pairs_d = [
        ("ZnO(10-10) bare vs R29 (DBN)", sr["bare_zno"]["ddE_kJ_mol"], float(rev50.loc[29, "ddE_Selectivity_Stage4_kJ"])),
        ("ZnO(10-10) bare vs R23 (Pip.)", sr["bare_zno"]["ddE_kJ_mol"], float(rev50.loc[23, "ddE_Selectivity_Stage4_kJ"])),
        ("t-ZrO₂(101) bare vs R49 (MEA, esc.)", sr["bare_zro2"]["ddE_kJ_mol"], float(rev50.loc[49, "ddE_Selectivity_Stage4_kJ"])),
        ("t-ZrO₂(101) bare vs R50 (DETA)", sr["bare_zro2"]["ddE_kJ_mol"], float(rev50.loc[50, "ddE_Selectivity_Stage4_kJ"])),
        ("t-ZrO₂(101) bare vs R12 (EDA)", sr["bare_zro2"]["ddE_kJ_mol"], float(rev50.loc[12, "ddE_Selectivity_Stage4_kJ"])),
        ("α-Cr₂O₃ AFM bare vs R47 AFM (EDA)", sr["bare_cr2o3_afm"]["ddE_kJ_mol"], float(rev50.loc[47, "ddE_Selectivity_Stage4_kJ"])),
    ]
    yy = np.arange(len(pairs_d))
    bare_vals = [p[1] for p in pairs_d]
    mod_vals = [p[2] for p in pairs_d]
    ax.barh(yy - 0.17, bare_vals, 0.32, color="#94A3B8", label="Bare support terrace")
    ax.barh(yy + 0.17, mod_vals, 0.32, color=BLUE, label="Functionalized interface")
    for yi, (lbl, bv, mv) in enumerate(pairs_d):
        ax.text(mv - 1.2, yi + 0.17, f"{mv:.1f} (Δ={mv-bv:+.1f})", va="center", ha="right", fontsize=7.2, color="white", fontweight="bold")
    ax.set_yticks(yy, [p[0] for p in pairs_d], fontsize=7.8)
    ax.invert_yaxis()
    ax.set(xlim=(-70, 5), xlabel="Electronic CO₂/H₂O selectivity ΔΔE (kJ mol⁻¹)")
    ax.legend(loc="lower left", frameon=True, facecolor="#FFFFFF")
    style_ax(ax, "x")

    fig.savefig(OUT / "Fig_5_top5_leads.png", dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


# ============================================================
# FIGURE 6: QUANTITATIVE LOBSTER COOP/ICOHP WITH GAS CO2 & H2O
# ============================================================
def make_fig_6(metrics):
    lob = metrics["lobster_suite"]
    top5 = ["R29", "R49", "R23", "R50", "R12"]

    fig = plt.figure(figsize=(11.5, 9.8), dpi=300)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.1, 1.0], hspace=0.45, wspace=0.34, top=0.87)

    co2_dirs = {
        "R29": LOB_OLD / "lobster_6.0.0_compact" / "lobster_6.0.0" / "rank_29_co2_static",
        "R49": CRIT / "r49_co2_escaped_lobster",
        "R23": LOB_OLD / "lobster_6.0.0_compact" / "lobster_6.0.0" / "rank_23_co2_static",
        "R50": LOB_OLD / "cohp_band_repair" / "cohp_band_repair" / "rank_50_co2_static",
        "R12": CRIT / "r12_co2_lobster",
    }

    def read_coop_curve(d: Path, pair_str: str):
        # Match pair string like "O48–C60" in COOPCAR.lobster
        a, b = pair_str.split("–")
        lines = (d / "COOPCAR.lobster").read_text(errors="ignore").splitlines()
        nb, ns, ne = map(int, lines[1].split()[:3])
        v = np.loadtxt(lines[2 + nb: 2 + nb + ne])
        e = v[:, 0]
        spin = v[:, 1::2].reshape(ne, ns, nb)
        col_j = None
        for j, ln in enumerate(lines[3: nb + 2], 1):
            m = re.fullmatch(r"No\.\d+:([A-z]+\d+)->([A-z]+\d+)\(([^)]+)\)", ln.strip())
            if m and {m.group(1), m.group(2)} == {a, b}:
                col_j = j
                break
        return e, spin[:, :, col_j].sum(axis=1) if col_j is not None else np.zeros_like(e)

    # Top row (a1-a3, b1-b2? Better: 5 CO2 COOP subplots across top + gas CO2 C-O curve overlay!)
    sg_top = gs[0, :].subgridspec(1, 5, wspace=0.28)
    e_gas, y_gas = read_coop_curve(CRIT / "gas_co2_lobster", "C1–O2")
    for i, rk in enumerate(top5):
        ax = fig.add_subplot(sg_top[0, i])
        d = co2_dirs[rk]
        rec = lob["co2_bound"][rk]
        e, y_surf = read_coop_curve(d, rec["C_Osurf"]["pair"])
        _, y_co1 = read_coop_curve(d, rec["C_Oads_1"]["pair"])
        _, y_mo1 = read_coop_curve(d, rec["M_Oads"][0]["pair"])
        ax.plot(y_gas, e_gas, c="#94A3B8", ls=":", lw=1.1, label="Gas CO₂ (C–O)" if i == 0 else None)
        ax.plot(y_surf, e, c=BLUE, lw=1.35, label="C–O_surf" if i == 0 else None)
        ax.plot(y_co1, e, c=RED, lw=1.25, label="C–O_ads 1" if i == 0 else None)
        ax.plot(y_mo1, e, c=TEAL, ls="--", lw=1.25, label="M–O_ads 1" if i == 0 else None)
        if len(rec["M_Oads"]) > 1:
            _, y_mo2 = read_coop_curve(d, rec["M_Oads"][1]["pair"])
            ax.plot(y_mo2, e, c=ORANGE, ls="--", lw=1.15, label="M–O_ads 2" if i == 0 else None)
        ax.axvline(0, c=GRAY, lw=0.6)
        ax.axhline(0, c=INK, ls="--", lw=0.7)
        ax.set(xlim=(-0.65, 0.75), ylim=(-9, 3), xlabel="COOP", title=f"{rk} CO₂\n(spill {rec['spilling_pct']:.2f}%)")
        if i == 0:
            ax.set_ylabel("E − E_F (eV)")
            ax.legend(loc="lower left", fontsize=6.0, frameon=True, facecolor="#FFFFFF")
        style_ax(ax)
    fig.text(0.06, 0.945, "(a)  Energy-resolved CO₂-bound COOP vs gas-phase CO₂ reference (top-5 leads; zero imaginary modes)",
             fontsize=9.4, fontweight="bold", color=INK)

    # Bottom-left (b): C-O weakening vs Gas CO2 ICOHP reference
    ax = panel_tag(fig.add_subplot(gs[1, :2]), "b", "Intramolecular C–O bond weakening relative to gas-phase CO₂ (−ICOHP)")
    xx = np.arange(len(top5))
    gas_icohp = np.mean([abs(b["ICOHP_eV"]) for b in lob["gas_co2"]["bonds"]])
    ax.axhline(gas_icohp, c=INK, ls="--", lw=1.4, label=f"Gas-phase CO₂ mean |ICOHP| = {gas_icohp:.2f} eV (1.177 Å)")
    co1 = [abs(lob["co2_bound"][rk]["C_Oads_1"]["ICOHP"]) for rk in top5]
    co2 = [abs(lob["co2_bound"][rk]["C_Oads_2"]["ICOHP"]) for rk in top5]
    csurf = [abs(lob["co2_bound"][rk]["C_Osurf"]["ICOHP"]) for rk in top5]
    ax.bar(xx - 0.24, co1, 0.22, color=RED, label="C–O_ads 1 (activated)")
    ax.bar(xx, co2, 0.22, color=ORANGE, label="C–O_ads 2 (terminal on ZrO₂)")
    ax.bar(xx + 0.24, csurf, 0.22, color=BLUE, label="Formed C_ads–O_surf bond")
    ax.set_xticks(xx, [f"{rk}" for rk in top5], fontweight="bold")
    ax.set(ylim=(0, 21), ylabel="−ICOHP(E_F) (eV)")
    ax.legend(loc="upper right", fontsize=7.0, ncol=2, frameon=True, facecolor="#FFFFFF")
    style_ax(ax, "y")

    # Bottom-right (c): CO2 vs H2O Metal-O and H-bond ICOHP selectivity mechanism
    ax = panel_tag(fig.add_subplot(gs[1, 2]), "c", "H₂O vs CO₂ surface-channel |ICOHP|")
    co2_mo = [sum(abs(x["ICOHP"]) for x in lob["co2_bound"][rk]["M_Oads"]) for rk in top5]
    h2o_mo = [sum(abs(x["ICOHP"]) for x in lob["h2o_bound"][rk]["M_Oh2o_lobster"]) for rk in top5]
    h2o_hb = [sum(abs(x["ICOHP"]) for x in lob["h2o_bound"][rk]["H_bonds"]) for rk in top5]
    ax.bar(xx - 0.25, csurf, 0.23, color=BLUE, label="CO₂: C–O_surf")
    ax.bar(xx, co2_mo, 0.23, color=TEAL, label="CO₂: Σ M–O_ads")
    ax.bar(xx + 0.25, np.array(h2o_mo) + np.array(h2o_hb), 0.23, color="#94A3B8", label="H₂O: M–O + O_surf···H")
    ax.set_xticks(xx, top5, fontweight="bold")
    ax.set(ylim=(0, 14.5), ylabel="Summed −ICOHP(E_F) (eV)")
    ax.legend(loc="upper center", fontsize=6.6, ncol=1, frameon=True, facecolor="#FFFFFF")
    style_ax(ax, "y")

    fig.savefig(OUT / "Fig_6_lobster_coop.png", dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


# ============================================================
# FIGURE 7: SENSITIVITY (FLOOR + RANK-VS-k), Cr2O3 AFM, PARETO
# ============================================================
def make_fig_7(metrics, rev50):
    fig = plt.figure(figsize=(11.5, 11.4), dpi=300)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.1, 0.95, 1.0], hspace=0.45, wspace=0.35)

    # (a) Frequency-floor rank heatmap for revised 16 DAC hits (showing AFM R36/R46/R47/R48 fixed across floor=50)
    ax = panel_tag(fig.add_subplot(gs[0, 0]), "a", "Selectivity ranks across frequency floors (revised 16 hits)")
    floors = pd.read_csv(ANALYSIS / "frequency_floor_by_candidate.csv")
    hits = rev50[(rev50.dG_CO2 < 0) & (rev50.ddG_DAC < 0)].sort_values("ddG_DAC")
    mat_a = np.zeros((len(hits), 4), dtype=int)
    for fi, fl in enumerate((25, 50, 75, 100)):
        ddg_col = []
        for rk in hits.index:
            if rk in (36, 46, 47, 48):
                # Cr2O3 AFM entries use their converged AFM 50 cm^-1 thermochemistry
                ddg_col.append(float(hits.loc[rk, "ddG_DAC"]))
            else:
                sub = floors[(floors.Rank == rk) & (floors.floor_cm1 == fl)]
                ddg_col.append(float(sub["ddG"].iloc[0]) + (float(hits.loc[rk, "ddG_DAC"]) - float(floors[(floors.Rank == rk) & (floors.floor_cm1 == 50)]["ddG"].iloc[0])))
        ranks_f = pd.Series(ddg_col).rank(method="min").astype(int).to_numpy()
        mat_a[:, fi] = ranks_f
    im = ax.imshow(mat_a, aspect="auto", cmap=LinearSegmentedColormap.from_list("rk", ["#0F766E", "#CCFBF1", "#FEF3C7"]))
    for (r, c), val in np.ndenumerate(mat_a):
        ax.text(c, r, str(val), ha="center", va="center", fontsize=7.2, fontweight="bold", color="white" if val <= 5 else INK)
    ax.set_xticks(range(4), ["25", "50", "75", "100"])
    ax.set_yticks(range(len(hits)), [f"R{r:02d}{'*' if r in (36,46,47,48) else ''}" for r in hits.index], fontsize=7.0)
    ax.set(xlabel="Real-mode frequency floor (cm⁻¹)", ylabel="Revised DAC hit (* = AFM Cr₂O₃ baseline)")

    # (b) Rank-vs-k panel for the 12 non-Cr2O3 DAC hits
    ax = panel_tag(fig.add_subplot(gs[0, 1]), "b", "Rank stability across host Hessian size k (12 non-Cr₂O₃ hits)")
    kr = metrics["rank_vs_k_non_cr2o3_hits"]
    ks_x = [1, 2, 3]
    top5_set = {"R29", "R49", "R23", "R50", "R12"}
    for row in kr:
        ys_r = [row["k1_rank"], row["k2_rank"], row["k3cap_rank"]]
        is5 = row["rank_id"] in top5_set
        ax.plot(ks_x, ys_r, marker="o", ms=5 if is5 else 3.5, lw=1.8 if is5 else 0.9,
                color=BLUE if is5 else "#94A3B8", zorder=4 if is5 else 2)
        ax.text(3.08, ys_r[-1], f"{row['rank_id']} ({row['span_kJ']:.1f})", va="center",
                fontsize=6.8 if is5 else 6.0, fontweight="bold" if is5 else "normal", color=BLUE if is5 else GRAY)
    ax.invert_yaxis()
    ax.set_xticks([1, 2, 3], ["k = 1", "k = 2", "k ≤ 3 (R03 k=2)"])
    ax.set(xlim=(0.85, 3.65), ylim=(12.6, 0.4), ylabel="Within-cohort selectivity rank (1 = best)")
    ax.text(0.03, 0.05, "43/50 hosts include X–H (R29/R23);\npre-escape R49 shown (esc. R49 = #2)",
            transform=ax.transAxes, fontsize=6.5, bbox=dict(fc="#F8FAFC", ec="#94A3B8", lw=0.6, pad=2.5))
    style_ax(ax)

    # (c) & (d) R47 Cr d PDOS (FM vs AFM) and local Cr moments
    def vasp_dos_cr(folder: Path):
        p = folder / "CONTCAR"
        if not p.exists() or p.stat().st_size == 0: p = folder / "POSCAR"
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

    def cr_mags(oc: Path):
        txt = oc.read_text(errors="ignore").rsplit("magnetization (x)", 1)[-1]
        out = []
        for l in txt.splitlines()[3:18]:
            ps = l.split()
            if len(ps) == 5 and ps[0].isdigit():
                out.append(float(ps[-1]))
        return out[:12]

    fm_pdos_dir = S4.parent / "v6_top50_stage5b_pdos_bader_results" / f"Rank_47_{rev50.loc[47, 'System_ID']}" / "co2_pdos"
    afm_pdos_dir = REV / "results" / "r47_afm_pdos_co2"
    ax = panel_tag(fig.add_subplot(gs[1, 0]), "c", "R47 Cr 3d PDOS (FM vs AFM; 4-Cr-layer slab)")
    e_fm, y_fm = vasp_dos_cr(fm_pdos_dir)
    e_afm, y_afm = vasp_dos_cr(afm_pdos_dir)
    ax.plot(e_fm, y_fm[:, 0], c=RED, lw=1.2, label="FM baseline")
    ax.plot(e_fm, -y_fm[:, 1], c=RED, lw=1.0, ls="--")
    ax.plot(e_afm, y_afm[:, 0], c=BLUE, lw=1.3, label="AFM (host DOS(E_F)=13.6 eV⁻¹)")
    ax.plot(e_afm, -y_afm[:, 1], c=BLUE, lw=1.0, ls="--")
    ax.axvline(0, c=INK, ls=":", lw=0.9)
    ax.axhline(0, c=GRAY, lw=0.6)
    ax.set(xlim=(-7, 3), xlabel="E − E_F (eV)", ylabel="Cr 3d PDOS (states eV⁻¹)")
    ax.legend(loc="upper left", fontsize=6.6, frameon=True, facecolor="#FFFFFF")
    style_ax(ax, "x")

    ax = panel_tag(fig.add_subplot(gs[1, 1]), "d", "R47 local Cr moments (6-up / 6-down AFM)", pad=22)
    m_fm = cr_mags(fm_pdos_dir / "OUTCAR")
    m_afm = cr_mags(afm_pdos_dir / "OUTCAR")
    xc = np.arange(1, 13)
    ax.bar(xc - 0.17, m_fm, 0.32, color=RED, alpha=0.85, label="FM baseline")
    ax.bar(xc + 0.17, m_afm, 0.32, color=BLUE, alpha=0.85, label="AFM (E_AFM − E_FM = +0.42–0.70 eV)")
    ax.axhline(0, c=INK, lw=0.7)
    ax.set_xticks(xc)
    ax.set(ylim=(-3.8, 4.0), xlabel="Cr atom index", ylabel="Local moment (μ_B)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=6.4, frameon=False)
    style_ax(ax, "y")

    # (e) Revised 16-hit AFM Pareto front
    ax = panel_tag(fig.add_subplot(gs[2, :]), "e", "Revised 16-hit AFM selectivity–enthalpy trade-off (binding-strength vs selectivity)")
    x_h = hits.dH_CO2.abs().to_numpy()
    y_ddg = hits.ddG_DAC.to_numpy()
    ndom = [not np.any((x_h <= xi) & (y_ddg <= yi) & ((x_h < xi) | (y_ddg < yi))) for xi, yi in zip(x_h, y_ddg)]
    hits = hits.copy(); hits["ndom"] = ndom
    dom = hits[~hits.ndom]; par = hits[hits.ndom].sort_values("dH_CO2", key=lambda s: s.abs())
    ax.plot(par.dH_CO2.abs(), par.ddG_DAC, "--", c=TEAL, lw=1.2, zorder=2)
    ax.scatter(dom.dH_CO2.abs(), dom.ddG_DAC, s=34, c="#94A3B8", label="Dominated hit", zorder=3)
    ax.scatter(par.dH_CO2.abs(), par.ddG_DAC, s=54, c=TEAL, ec=INK, lw=0.7, label="Nondominated front", zorder=4)
    offsets_e = {49: (-24, -10), 23: (6, -8), 50: (-26, -12), 12: (6, 6), 47: (-24, 6), 3: (-24, 7), 9: (7, -9)}
    for rk, row in hits.iterrows():
        off = offsets_e.get(rk, (5, 4))
        ax.annotate(f"R{rk:02d}", (abs(row.dH_CO2), row.ddG_DAC), xytext=off, textcoords="offset points",
                    fontsize=7.2, fontweight="bold" if rk in (29, 49, 23, 50, 12) else "normal")
    ax.set(xlabel="|ΔH(CO₂)| (kJ mol⁻¹)  [regeneration-enthalpy proxy]", ylabel="Selectivity ΔΔG (kJ mol⁻¹)")
    ax.legend(loc="lower left", frameon=True, facecolor="#FFFFFF")
    style_ax(ax)

    fig.savefig(OUT / "Fig_7_sensitivity_afm_pareto.png", dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


# ============================================================
# FIGURES S1 & S2: VIBRATIONAL DIAGNOSTICS + NULL DESCRIPTORS
# ============================================================
def make_fig_s1(metrics, rev50, base50):
    fig = plt.figure(figsize=(11.5, 9.5), dpi=300)
    gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.45)

    # (a) Raw vs site-matched selectivity
    ax = panel_tag(fig.add_subplot(gs[0, 0]), "a", "Raw unmatched vs site-matched selectivity")
    s5_json = json.loads((ROOT / "v6_stage5_vib_dac_free_energies.json").read_text())
    # Reconstruct raw vs matched from existing CSV/JSON
    raw_df = pd.DataFrame(s5_json.get("results", s5_json.get("systems", [])))
    if "raw_ddG_kJ" in raw_df.columns:
        ax.scatter(raw_df.raw_ddG_kJ, raw_df.ddG_DAC_kJ, s=22, c=BLUE)
    else:
        ax.scatter(base50.dG_CO2 - base50.dG_H2O, rev50.ddG_DAC, s=22, c=BLUE)
    ax.axhline(0, c=GRAY, ls="--", lw=0.7); ax.axvline(0, c=GRAY, ls="--", lw=0.7)
    ax.set(xlabel="Baseline / unmatched ΔΔG (kJ mol⁻¹)", ylabel="Revised site-matched ΔΔG (kJ mol⁻¹)")
    style_ax(ax)

    # (b) Floor sensitivity shift relative to 50 cm^-1 (wide wspace avoids y-label collision!)
    ax = panel_tag(fig.add_subplot(gs[0, 1]), "b", "Frequency-floor ΔΔG shift relative to 50 cm⁻¹")
    floors = pd.read_csv(ANALYSIS / "frequency_floor_by_candidate.csv")
    f50 = floors[floors.floor_cm1 == 50].set_index("Rank").ddG
    fl_vals = [25, 75, 100]
    deltas = [(floors[floors.floor_cm1 == fl].set_index("Rank").ddG - f50).to_numpy() for fl in fl_vals]
    ax.boxplot(deltas, positions=[1, 2, 3], widths=0.45)
    ax.axhline(0, c=GRAY, ls="--", lw=0.8)
    ax.set_xticks([1, 2, 3], ["25 vs 50", "75 vs 50", "100 vs 50"])
    ax.set(xlabel="Floor comparison (cm⁻¹)", ylabel="Shift in ΔΔG (kJ mol⁻¹)")
    style_ax(ax, "y")

    # (c) Projected imaginary-mode counts
    ax = panel_tag(fig.add_subplot(gs[1, 0]), "c", "Projected Hessian imaginary-mode audit (17 / 50 triplets)")
    cats = ["Clean minima (0 imag)", "DAC hits resolved (R49, R03+)", "DAC escapes <50i (R14, R13)", "Non-hits w/ imag (13)"]
    cnts = [33, 2, 2, 13]
    ax.barh(range(4), cnts, color=[TEAL, BLUE, ORANGE, "#94A3B8"], height=0.55)
    for i, c in enumerate(cnts):
        ax.text(c + 0.6, i, str(c), va="center", fontweight="bold")
    ax.set_yticks(range(4), cats)
    ax.invert_yaxis()
    ax.set(xlim=(0, 38), xlabel="Candidate triplet count")
    style_ax(ax, "x")

    # (d) R29 T-RH selectivity contour using Buck (1996)
    ax = panel_tag(fig.add_subplot(gs[1, 1]), "d", "R29 ΔΔG vs T and RH (Buck 1996 p_H2O, shared shift)")
    T_vals = np.linspace(273.15, 360, 40)
    RH_vals = np.linspace(10, 90, 40)
    TT, RR = np.meshgrid(T_vals, RH_vals)
    sid29 = rev50.loc[29, "System_ID"]
    def te(p: Path): return float(re.findall(r"free\s+energy\s+TOTEN\s*=\s*([-\d.E+]+)", p.read_text(errors="ignore"))[-1])
    e_h29 = te(S4 / f"Rank_29_{sid29}" / "host" / "OUTCAR")
    e_c29 = te(S4 / f"Rank_29_{sid29}" / "co2" / "OUTCAR")
    e_w29 = te(S4 / f"Rank_29_{sid29}" / "h2o" / "OUTCAR")
    f_h29 = parse_vib_outcar(S5_DECKS / f"Rank_29_{sid29}" / "host_vib" / "OUTCAR")["real_cm1"]
    f_c29 = parse_vib_outcar(S5_DECKS / f"Rank_29_{sid29}" / "co2_vib" / "OUTCAR")["real_cm1"]
    f_w29 = parse_vib_outcar(S5_DECKS / f"Rank_29_{sid29}" / "h2o_vib" / "OUTCAR")["real_cm1"]
    g_c_p = parse_poscar(S4 / "Gas_CO2" / "CONTCAR"); g_c_f = parse_vib_outcar(S5_DECKS / "Gas_CO2_vib" / "OUTCAR")["real_cm1"]
    g_w_p = parse_poscar(S4 / "Gas_H2O" / "CONTCAR"); g_w_f = parse_vib_outcar(S5_DECKS / "Gas_H2O_vib" / "OUTCAR")["real_cm1"]
    e_gc = te(S4 / "Gas_CO2" / "OUTCAR"); e_gw = te(S4 / "Gas_H2O" / "OUTCAR")
    Z = np.zeros_like(TT)
    for ti, T in enumerate(T_vals):
        th_c = ideal_gas_thermo(g_c_p, g_c_f, "linear", 2, T=float(T), p_bar=0.0004)
        dg_c = compute_dac_free_energy(e_c29, e_h29, e_gc, f_c29, f_h29, th_c, T=float(T))["dG_ads_kJ"]
        for ri, rh in enumerate(RH_vals):
            p_w = float(buck_p_h2o_bar(np.array([T]), float(rh))[0])
            th_w = ideal_gas_thermo(g_w_p, g_w_f, "nonlinear", 2, T=float(T), p_bar=p_w)
            dg_w = compute_dac_free_energy(e_w29, e_h29, e_gw, f_w29, f_h29, th_w, T=float(T))["dG_ads_kJ"]
            Z[ri, ti] = dg_c - dg_w
    im = ax.contourf(TT, RR, Z, levels=16, cmap=DIV_CMAP, norm=TwoSlopeNorm(vmin=-45, vcenter=-30, vmax=-15))
    ax.scatter([298.15], [50], s=60, marker="*", c="#FACC15", ec=INK, zorder=5, label="298.15 K, 50% RH (−32.5)")
    fig.colorbar(im, ax=ax, pad=0.02).set_label("R29 ΔΔG (kJ mol⁻¹)")
    ax.set(xlabel="Temperature (K)", ylabel="Relative humidity (%)")
    ax.legend(loc="upper right", fontsize=7.0, frameon=True, facecolor="#FFFFFF")

    fig.savefig(OUT / "Fig_S1_vib_diagnostics.png", dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def make_fig_s2(metrics, rev50):
    fig = plt.figure(figsize=(11.5, 9.6), dpi=300)
    gs = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.35)
    motif_cols = {"carbonate/bicarbonate": BLUE, "carbamate": ORANGE, "bent/activated": TEAL, "physisorbed": PURPLE}

    # (a) Bader charge vs CO2 dE (legend ABOVE plot so NO points are covered!)
    ax = panel_tag(fig.add_subplot(gs[0, 0]), "a", "Bader charge q(CO₂) vs CO₂ ΔE (n = 50)", pad=36)
    clean = rev50[rev50.Clean_Hamiltonian]
    for m, col in motif_cols.items():
        sub = clean[clean.co2_class == m]
        ax.scatter(sub.dE_CO2_Stage4_kJ, sub.q_CO2_e, s=26, c=col, ec="white", lw=0.4, label=f"{m} ({len(sub)})")
    flg = rev50[~rev50.Clean_Hamiltonian]
    ax.scatter(flg.dE_CO2_Stage4_kJ, flg.q_CO2_e, s=34, marker="D", c=RED, label=f"Flagged ({len(flg)})")
    ax.set(xlabel="DFT CO₂ ΔE (kJ mol⁻¹)", ylabel="Net Bader charge q(CO₂) (e)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=6.4, frameon=False)
    style_ax(ax)

    # (b) O-C-O angle vs C-O elongation
    ax = panel_tag(fig.add_subplot(gs[0, 1]), "b", "Adsorbed O–C–O angle vs C–O elongation")
    for m, col in motif_cols.items():
        sub = clean[clean.co2_class == m]
        ax.scatter(sub.delta_dCO_A, sub.angle_OCO_deg, s=26, c=col, ec="white", lw=0.4)
    ax.scatter(flg.delta_dCO_A, flg.angle_OCO_deg, s=34, marker="D", c=RED)
    ax.set(xlabel="Mean C–O elongation Δd(C–O) (Å)", ylabel="O–C–O angle (°)")
    style_ax(ax)

    # (c) Descriptor-vs-ddG null result visualization
    ax = panel_tag(fig.add_subplot(gs[1, 0]), "c", "Null electronic correlation with selectivity (|ρ| ≤ 0.28, n = 48)")
    sp_data = metrics["table3_and_descriptors"]["descriptor_spearman_n47"]
    names_s = list(sp_data.keys())
    rho_g = [sp_data[k]["vs_dG_CO2"]["rho"] for k in names_s]
    rho_ddg = [sp_data[k]["vs_ddG"]["rho"] for k in names_s]
    xx = np.arange(len(names_s))
    ax.bar(xx - 0.17, rho_g, 0.32, color=BLUE, label="Spearman ρ vs ΔG(CO₂)")
    ax.bar(xx + 0.17, rho_ddg, 0.32, color=ORANGE, label="Spearman ρ vs ΔΔG")
    crit_rho = 0.285  # p ~ 0.05 two-sided critical |rho| at n=48
    ax.axhspan(-crit_rho, crit_rho, color="#F1F5F9", zorder=0, label=f"Non-significant band (|ρ|<{crit_rho:.2f})")
    ax.axhline(0, c=INK, lw=0.7)
    ax.set_xticks(xx, names_s, fontsize=7.6)
    ax.set(ylim=(-0.5, 0.45), ylabel="Spearman rank correlation ρ")
    ax.legend(loc="lower right", fontsize=6.6, frameon=True, facecolor="#FFFFFF")
    style_ax(ax, "y")

    # (d) Full correlation heatmap (n=48 clean protocol)
    ax = panel_tag(fig.add_subplot(gs[1, 1]), "d", "Spearman rank correlation matrix (n = 48 clean AFM protocol)")
    cols_h = {
        "dE_CO2_Stage4_kJ": "CO₂ ΔE", "dG_CO2": "CO₂ ΔG", "ddG_DAC": "DAC ΔΔG",
        "q_CO2_e": "q(CO₂)", "angle_OCO_deg": "∠OCO", "delta_dCO_A": "Δd(C–O)",
        "occupied_adsorbate_p_centroid_eV": "ε_p", "CO2_minus_host_Fermi_shift_eV": "ΔE_F",
    }
    corr = clean[list(cols_h)].rename(columns=cols_h).corr(method="spearman")
    im = ax.imshow(corr, cmap=CORR_CMAP, vmin=-1, vmax=1)
    lbls_c = list(corr.columns)
    ax.set_xticks(range(len(lbls_c)), lbls_c, rotation=32, ha="right", fontsize=7.0)
    ax.set_yticks(range(len(lbls_c)), lbls_c, fontsize=7.0)
    for (r, c), v in np.ndenumerate(corr.to_numpy()):
        ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=6.2, color="white" if abs(v) > 0.55 else INK)
    fig.colorbar(im, ax=ax, pad=0.02).set_label("Spearman ρ")

    fig.savefig(OUT / "Fig_S2_electronic_descriptors.png", dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def main():
    metrics, m1000, m409, rev50, base50, preds, preds3 = load_all()
    make_scheme_1(metrics)
    make_fig_1(m1000, m409, rev50)
    make_fig_2(rev50, base50, preds, preds3)
    make_fig_3(metrics, base50, preds3)
    make_fig_4(metrics, rev50)
    make_fig_5(metrics, rev50)
    make_fig_6(metrics)
    make_fig_7(metrics, rev50)
    make_fig_s1(metrics, rev50, base50)
    make_fig_s2(metrics, rev50)
    print("Generated all 10 revised figures in", OUT)


if __name__ == "__main__":
    main()
