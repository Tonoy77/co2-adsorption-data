"""Build complete Digital Discovery v9 Word manuscript (Title, Abstract, Introduction, Methodology, Results, Conclusions, References, List of Tables [1-8, S1-S5], List of Figures [Scheme 1, Fig. 1-7, S1-S4])."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(r"e:\research\CO2_adsorption")
FIG_DIR = ROOT / "figures" / "dd_v9_20261207"
METRICS = json.loads((ROOT / "afm_revision_metrics_20261206.json").read_text(encoding="utf-8"))
HARD = json.loads((ROOT / "dd_hardening_metrics_20261207.json").read_text(encoding="utf-8"))
REV50 = pd.read_csv(ROOT / "revised_50_afm_and_escaped_r49.csv").set_index("Rank").sort_index()
BASE50 = pd.read_csv(ROOT / "v6_dd_revision_dft" / "manuscript_revision" / "story_revision_20261130" / "baseline_geometry_and_thermochemistry.csv").set_index("Rank").sort_index()

OUT_DL = Path(r"C:\Users\tamji\Downloads\CO2_Adsorption_Manuscript_DD_v9.docx")
OUT_REPO = ROOT / "CO2_Adsorption_Manuscript_DD_v9.docx"

FONT_BODY = "Times New Roman"


def set_cell_margins(cell, top=50, bottom=50, left=75, right=75):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_booktabs_borders(table):
    """Academic booktabs table borders: thick top/bottom, thin header rule, zero vertical lines."""
    tblPr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "bottom", "left", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        if edge in ("top", "bottom"):
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), "12")
            el.set(qn("w:color"), "000000")
        else:
            el.set(qn("w:val"), "none")
        borders.append(el)
    tblPr.append(borders)

    # Add crisp 6-eighth-pt rule below header row
    for cell in table.rows[0].cells:
        tcPr = cell._tc.get_or_add_tcPr()
        tcB = OxmlElement("w:tcBorders")
        b = OxmlElement("w:bottom")
        b.set(qn("w:val"), "single")
        b.set(qn("w:sz"), "6")
        b.set(qn("w:color"), "000000")
        tcB.append(b)
        tcPr.append(tcB)


def add_heading(doc, text, level=1, page_break_before=False):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12 if level == 1 else 8)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.page_break_before = page_break_before
    r = p.add_run(text)
    r.font.name = FONT_BODY
    r.font.size = Pt(12)
    r.font.bold = True
    r.font.color.rgb = RGBColor(0x00, 0x00, 0x00)
    return p


def add_rich_para(doc, text, space_after=6, line_spacing=1.5, size=12, align=WD_ALIGN_PARAGRAPH.JUSTIFY, italic=False):
    """Add paragraph supporting superscript citation markup like ^{1,2} or ^{18–21}."""
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = line_spacing
    tokens = re.split(r"(\^\{[^}]+\})", text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("^{") and tok.endswith("}"):
            r = p.add_run(tok[2:-1])
            r.font.superscript = True
        else:
            r = p.add_run(tok)
        r.font.name = FONT_BODY
        r.font.size = Pt(size)
        r.font.italic = italic
    return p


def add_equation(doc, eq_text, num):
    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    c0, c1 = tbl.rows[0].cells
    c0.width = Inches(5.6)
    c1.width = Inches(0.7)
    p0 = c0.paragraphs[0]
    p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p0.paragraph_format.space_before = Pt(3)
    p0.paragraph_format.space_after = Pt(3)
    r0 = p0.add_run(eq_text)
    r0.font.name = FONT_BODY
    r0.font.size = Pt(11.5)
    r0.font.italic = True
    p1 = c1.paragraphs[0]
    p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p1.paragraph_format.space_before = Pt(3)
    p1.paragraph_format.space_after = Pt(3)
    r1 = p1.add_run(f"({num})")
    r1.font.name = FONT_BODY
    r1.font.size = Pt(11.5)
    # Remove borders
    tblPr = tbl._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "bottom", "left", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "none")
        borders.append(el)
    tblPr.append(borders)


def add_booktabs_table(doc, caption, headers, rows, note=None, font_size=9.0):
    cp = doc.add_paragraph()
    cp.paragraph_format.space_before = Pt(10)
    cp.paragraph_format.space_after = Pt(4)
    cp.paragraph_format.keep_with_next = True
    rc = cp.add_run(caption)
    rc.font.name = FONT_BODY
    rc.font.size = Pt(10.5)
    rc.font.bold = True

    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    # Repeat header row on page splits and prevent splitting individual rows
    hdr_trPr = tbl.rows[0]._tr.get_or_add_trPr()
    hdr_trPr.append(OxmlElement("w:tblHeader"))
    hdr_trPr.append(OxmlElement("w:cantSplit"))
    for j, h in enumerate(headers):
        cell = tbl.rows[0].cells[j]
        set_cell_margins(cell, 55, 55, 65, 65)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h)
        r.font.name = FONT_BODY
        r.font.size = Pt(font_size)
        r.font.bold = True
    for i, row in enumerate(rows):
        tbl.rows[i + 1]._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for j, val in enumerate(row):
            cell = tbl.rows[i + 1].cells[j]
            set_cell_margins(cell, 40, 40, 65, 65)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j <= 1 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(str(val))
            r.font.name = FONT_BODY
            r.font.size = Pt(font_size)
    set_booktabs_borders(tbl)
    if note:
        np_p = doc.add_paragraph()
        np_p.paragraph_format.space_before = Pt(3)
        np_p.paragraph_format.space_after = Pt(8)
        rn = np_p.add_run(note)
        rn.font.name = FONT_BODY
        rn.font.size = Pt(9.0)
        rn.font.italic = True


def add_figure_page(
    doc,
    img_path: Path,
    fig_label: str,
    caption_text: str,
    max_width_in: float = 6.15,
    start_new_page: bool = True,
    first_on_heading_page: bool = False,
    layout_log: list | None = None,
):
    """Auto-fit image + full caption onto a single A4 page with zero overflow or trailing blank page."""
    w_px, h_px = Image.open(img_path).size
    aspect = h_px / w_px
    n_lines = math.ceil((len(fig_label) + 1 + len(caption_text)) / 82) + 1
    cap_h_in = n_lines * 0.175 + 0.25
    page_cap = 8.90 if first_on_heading_page else 9.60
    avail_h_in = max(2.2, page_cap - cap_h_in)
    use_w = min(max_width_in, avail_h_in / aspect)
    img_h_in = use_w * aspect
    if layout_log is not None:
        layout_log.append((fig_label.rstrip("."), round(use_w, 2), round(img_h_in, 2), round(cap_h_in, 2), round(img_h_in + cap_h_in, 2)))

    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(2)
    p_img.paragraph_format.space_after = Pt(4)
    p_img.paragraph_format.keep_with_next = True
    p_img.paragraph_format.page_break_before = start_new_page
    p_img.add_run().add_picture(str(img_path), width=Inches(use_w))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_cap.paragraph_format.space_after = Pt(4)
    p_cap.paragraph_format.line_spacing = 1.22
    r1 = p_cap.add_run(f"{fig_label} ")
    r1.font.name = FONT_BODY
    r1.font.size = Pt(9.8)
    r1.font.bold = True
    r2 = p_cap.add_run(caption_text)
    r2.font.name = FONT_BODY
    r2.font.size = Pt(9.8)


def short_slab(sys_id: str) -> str:
    return sys_id.split("__")[0].rsplit("_", 1)[0]


def build_doc():
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Inches(8.27)
    sec.page_height = Inches(11.69)
    sec.left_margin = Inches(0.95)
    sec.right_margin = Inches(0.95)
    sec.top_margin = Inches(0.85)
    sec.bottom_margin = Inches(0.85)

    r49 = METRICS["r49_escaped_and_r03_control"]["r49"]
    r03 = METRICS["r49_escaped_and_r03_control"]["r03_h2o_plus015_control"]
    r13 = METRICS["r49_escaped_and_r03_control"]["r13_co2_escape_control"]
    r14 = METRICS["r49_escaped_and_r03_control"]["r14_co2_escape_control"]
    boot = METRICS["bootstrap_cis"]
    hits = METRICS["revised_dac_hits"]
    lob = METRICS["lobster_suite"]
    nb = lob["net_icohp_balance"]
    bare = METRICS["bare_oxide_thermochemistry"]
    ct = METRICS["top5_contacts_and_tcross"]
    cr_mag = METRICS["cr2o3_magnetic_audit"]
    motifs = {m["motif"]: m for m in METRICS["table3_and_descriptors"]["motifs"]}
    carb_r07 = METRICS["table3_and_descriptors"]["carbamate_r07_effect"]
    nm = METRICS["table3_and_descriptors"]["nm_distances"]
    sl = boot["co2_residual_slopes"]
    pd_ci = boot["paired_diff_selection_minus_3model"]
    mods_bench = boot["models"]
    anch = HARD["modifier_anchoring_top5"]
    slabs20 = HARD["slab_geometries_20"]
    clf50 = HARD["classification_metrics"]["n50"]
    clf48 = HARD["classification_metrics"]["n48_clean"]
    clf_ci = HARD["classification_metrics"]
    excl = HARD["exclusion_breakdown_941"]
    site_elec = HARD["same_site_and_electrostatics"]
    desc_mc = HARD["descriptors_n48_and_mc"]
    lob_occ = HARD["lobster_occ_coop_bonding_antibonding"]
    mag_hosts = HARD["afm_host_tot_mag_muB"]
    im18 = HARD["imag_18_by_state"]
    uneval9 = HARD["unevaluated_eligible_9"]

    # Exact dynamic summary stats for SI prose descriptions
    slabs_list = slabs20["slabs"]
    slab_lat_min = min(min(s["a_A"], s["b_A"]) for s in slabs_list)
    slab_lat_max = max(max(s["a_A"], s["b_A"]) for s in slabs_list)
    slab_at_min = min(s["n_slab_atoms"] for s in slabs_list)
    slab_at_max = max(s["n_slab_atoms"] for s in slabs_list)
    slab_fix_min = min(s["n_fixed_atoms"] for s in slabs_list)
    slab_fix_max = max(s["n_fixed_atoms"] for s in slabs_list)
    slab_vac_min = min(s["vacuum_A"] for s in slabs_list)
    slab_vac_max = max(s["vacuum_A"] for s in slabs_list)

    ctrl_df = REV50[REV50["Clean_Hamiltonian"]]
    q_carb = ctrl_df[ctrl_df["co2_class"] == "carbonate/bicarbonate"]["q_CO2_e"]
    q_caba = ctrl_df[ctrl_df["co2_class"] == "carbamate"]["q_CO2_e"]
    angle_dco_rho = float(ctrl_df["angle_OCO_deg"].corr(ctrl_df["delta_dCO_A"], method="spearman"))

    hits_df = REV50[REV50["meets_DAC_criteria"]]
    hx, hy, hrk = hits_df["dG_CO2"].to_numpy(), hits_df["ddG_DAC"].to_numpy(), hits_df.index.to_numpy()
    pareto_rks = sorted(
        [
            int(hrk[i])
            for i in range(len(hits_df))
            if not any((hx[j] >= hx[i] and hy[j] <= hy[i] and (hx[j] > hx[i] or hy[j] < hy[i])) for j in range(len(hits_df)))
        ],
        key=lambda r: float(hits_df.loc[r, "ddG_DAC"]),
    )
    n_pareto = len(pareto_rks)
    n_dom = len(hits_df) - n_pareto
    pareto_str = ", ".join(f"R{r:02d}" for r in pareto_rks)

    # ==========================================================
    # TITLE, ABSTRACT, AND 1. INTRODUCTION
    # ==========================================================
    add_heading(
        doc,
        "Multi-Fidelity uMLIP-to-DFT Screening of Functionalized Metal Oxides for Selective CO₂ Capture from Humid Air",
        level=1,
    )

    add_heading(doc, "Abstract", level=2)
    add_rich_para(
        doc,
        f"Selective direct air capture (DAC) requires sorbents that bind CO₂ at 400 ppm in the presence of excess moisture (50% relative humidity [RH], 298.15 K) while remaining thermally regenerable. "
        f"Here we combine a 1,000-interface combinatorial library (20 low-index metal-oxide slabs × 50 bare and modifier-grafted states) with four universal machine-learning interatomic potentials (uMLIPs: MACE-MH-1 r²SCAN, SevenNet-Omni ODAC23, Orb-v3, and UMA-S-1.2.1 OMat24), 50 periodic PBE-D3(BJ)+U triplets (150 slabs + 2 gas references), site-matched harmonic thermochemistry, bare-oxide controls, and LOBSTER 6.0.0 bonding projections. "
        f"Across the uniform antiferromagnetic (AFM) DFT cohort (n = 50), the prospective four-model selection consensus (Joint MAE = {mods_bench['Selection consensus']['MAE_joint_n50']:.2f} kJ mol⁻¹, AP = {mods_bench['Selection consensus']['AP']:.3f}) does not improve point-wise error over MACE r²SCAN alone ({mods_bench['MACE r2SCAN']['MAE_joint_n50']:.2f} kJ mol⁻¹, AP = {mods_bench['MACE r2SCAN']['AP']:.3f}), and a retrospective three-model mean excluding UMA reduces Joint MAE to {mods_bench['3-model mean']['MAE_joint_n50']:.2f} kJ mol⁻¹ (paired bootstrap ΔJoint MAE = {pd_ci['dMAE_joint']['mean_diff']:+.2f} kJ mol⁻¹, 95% CI [{pd_ci['dMAE_joint']['ci95'][0]:+.2f}, {pd_ci['dMAE_joint']['ci95'][1]:+.2f}]). "
        f"At the ΔΔE_ML < 0 screening cutoff, selection consensus yields FNR = {clf50['Selection consensus']['fnr']:.3f} and FPR = {clf50['Selection consensus']['fpr']:.3f} (23/3/22/2, 16/16 selective sorbents)—identical in binary counts to SevenNet alone (ΔFNR = 0.000 [−0.111, +0.115]) and within sampling noise of MACE alone (ΔFNR = −0.120 [−0.294, +0.043])—while inter-model spread σ fails to flag DFT-only rearrangements (R07 H₂O dissociation, 154 kJ mol⁻¹; R20 proton transfer, −127 kJ mol⁻¹). "
        f"Sixteen candidates satisfy ΔG(CO₂) < 0 and ΔΔG < 0 under ambient DAC conditions, led by five non-magnetic, zero-imaginary-mode oxide-carbonate interfaces on ZnO(10−10) (R29/DBN −32.53, R23/piperazine −26.63 kJ mol⁻¹) and t-ZrO₂(101) (R49/MEA −29.58, R50/DETA −25.55, R12/EDA −22.90 kJ mol⁻¹), completely independent of thin-slab AFM Cr₂O₃ spin-state ambiguity. "
        f"Matched bare-oxide controls reveal nearly invariant ΔG(H₂O) upon grafting (ZrO₂: −2.79 vs −2.56 to −3.94 kJ mol⁻¹; ZnO: −10.44 vs −10.90 to −12.56 kJ mol⁻¹), showing that modifier promotion acts by stabilizing same-site surface-carbonate CO₂ binding rather than blocking water sites. "
        f"LOBSTER 6.0.0 projections show positive net CO₂ covalent balances (+2.70 to +5.50 eV after 9.19–9.67 eV internal C–O weakening), whereas scalar descriptors correlate only weakly and largely non-significantly with thermochemistry (|ρ| ≤ 0.284 vs ΔΔG at n = 48)."
    )

    add_heading(doc, "1. Introduction", level=1)
    add_rich_para(
        doc,
        "Capturing CO₂ directly from ambient air (400 ppm) under humid conditions (e.g., 50% RH at 298.15 K, ~15,845 ppm H₂O) imposes stringent equilibrium requirements: sorbents must exhibit exergonic CO₂ uptake (ΔG(CO₂) < 0) while favoring CO₂ over excess water vapor (ΔΔG = ΔG(CO₂) − ΔG(H₂O) < 0) without incurring prohibitive thermal regeneration penalties.^{1} "
        "Amine-functionalized metal oxides offer cooperative acid–base and electrostatic microenvironments spanning surface carbonates, bicarbonates, and covalent carbamates, but exploring realistic oxide facets crossed with diverse organic modifiers spans thousands of configurations beyond routine periodic density functional theory (DFT) and harmonic free-energy budgets."
    )
    add_rich_para(
        doc,
        "Recent universal machine-learning interatomic potentials (uMLIPs)—including MACE-MH-1,^{2–5} SevenNet-Omni ODAC23,^{6–8} Orb-v3,^{9} and UMA^{10,11}—dramatically accelerate structural relaxation and preliminary adsorption scoring. "
        "However, their systematic potential-energy-surface softening,^{12} dispersion-treatment sensitivity, uncertainty calibration, and selectivity classification reliability on functionalized oxides under humid competition remain incompletely benchmarked against converged PBE-D3(BJ)+U free energies. "
        "Here we evaluate a 1,000-interface oxide–modifier library alongside a protocol-controlled 50-triplet DFT dataset incorporating site-matched local Hessians, targeted saddle-escape relaxations, bare-oxide controls, uniform antiferromagnetic α-Cr₂O₃(0001) verification, and LOBSTER 6.0.0 chemical bonding analysis."
    )

    # ==========================================================
    # 2. METHODOLOGY
    # ==========================================================
    add_heading(doc, "2. Methodology", 1)

    add_heading(doc, "2.1. Combinatorial Library and Multi-uMLIP Screening", 2)
    add_rich_para(
        doc,
        "Table 1 and Scheme 1 summarize the six-stage multi-fidelity screening, DFT, thermochemistry, and bonding workflow. "
        "First, a combinatorial library of 1,000 oxide–modifier interfaces was assembled from 20 low-index oxide slab terminations "
        "(spanning Al₂O₃, CeO₂, α-Cr₂O₃, α-Fe₂O₃, MgO, NiO, SiO₂, SnO₂, TiO₂, ZnO, and t-ZrO₂, including hydroxylated and oxygen-vacancy surfaces) "
        "crossed with 50 surface states: bare reference surfaces (F01) and 49 amine, alkanolamine, amino acid, phosphonate, heterocycle, catechol, and cooperative-pair modifiers (F02–F50). "
        "Structure generation and geometry manipulation used the Atomic Simulation Environment (ASE).^{13} "
        "Before gas docking, each oxide slab underwent four-seed rattle conditioning and each grafted modifier underwent three-angle conformer settling (0°, 42°, 74°) with MACE-MH-1^{2–5} (matpes_r2scan head; hereafter MACE r²SCAN). "
        "CO₂ binding across all 1,000 interfaces was sampled across three initial channels—an explicit covalent carbamate/bicarbonate basin pre-settled with the molecular omol head, an intact modifier–oxide interfacial pocket, and a distal terrace site—while H₂O coadsorption was evaluated symmetrically across two basins (interfacial pocket vs distal terrace) for the 884 interfaces passing initial placement and energy checks, advancing the lowest-energy intact structures (116/1,000 omitted prior to H₂O scoring; 591/1,000 not advanced to four-model cross-scoring). "
        "To quantify inter-potential dispersion and spread across architectures, 409 interfaces were cross-scored with four uMLIPs (exact checkpoints in Table S1): "
        "MACE-MH-1 (matpes_r2scan),^{3–5} SevenNet-Omni-i12 (ODAC23 modal),^{6–8} Orb-v3 (orb_v3_conservative_inf_omat with D3(BJ) on CO₂ only; bare on H₂O),^{9} "
        "and UMA-S-1.2.1 (OMat24, with D3(BJ) applied on the ΔΔE selectivity head).^{10,11} "
        "Applying structural readiness filters (253 intact interfaces) and bounded consensus energy and spread windows yielded 47 strict candidates, widened to 59 eligible interfaces (CO₂ ΔE ∈ [−108, −32] kJ mol⁻¹, ΔΔE ≤ +22 kJ mol⁻¹, four-model CO₂ spread σ ≤ 35 kJ mol⁻¹). "
        "From these 59 eligible candidates, 50 interfaces (R01–R50) entered periodic DFT using diversity caps (4 per family in pass 1, 6 in pass 2; t-ZrO₂ reached the 6/6 cap, leaving 9 eligible t-ZrO₂ interfaces unevaluated by DFT; Scheme 1)."
    )

    add_heading(doc, "2.2. Periodic DFT and Uniform Spin Protocol", 2)
    add_rich_para(
        doc,
        "Periodic spin-polarized DFT calculations were executed in VASP 6.4.2^{14} using projector augmented-wave (PAW) potentials,^{15} the Perdew–Burke–Ernzerhof (PBE) functional,^{16} "
        "and Grimme D3(BJ) dispersion.^{17,18} "
        "All 150 slab relaxations (host, CO₂-bound, and H₂O-bound for R01–R50) and two isolated gas molecules (15 Å cubic boxes) used a 500 eV plane-wave cutoff, Gaussian smearing (σ = 0.05 eV), dipole correction along the surface normal (IDIPOL = 3),^{19} "
        f"Γ-centered 1×2×1 to 3×3×1 k-point meshes scaled to the lateral slab dimensions (Table S2 compiles all 20 surface geometries: lateral cells {slab_lat_min:.2f}–{slab_lat_max:.2f} Å, {slab_at_min}–{slab_at_max} slab atoms with bottom {slab_fix_min}–{slab_fix_max} atoms constrained, vacuum gaps {slab_vac_min:.2f}–{slab_vac_max:.2f} Å, and 19/20 slabs represented in the 50-case DFT set while Al₂O₃-a(0001)-OH had 0 candidates promoted), and a movable-atom force tolerance of 0.030 eV Å⁻¹. "
        "Electronic adsorption energies and competitive selectivity were defined as:"
    )
    add_equation(doc, "ΔE(X) = E(slab + X) − E(slab) − E(X_gas),   ΔΔE = ΔE(CO₂) − ΔE(H₂O)", 1)
    add_rich_para(
        doc,
        "Rotationally invariant Dudarev Hubbard U_eff corrections^{20,21} were applied to localized d/f manifolds: 4.50 eV (Ce 4f), 3.50 eV (Cr 3d), 4.00 eV (reduced Ti 3d and Fe 3d), and 6.20 eV (Ni 3d). "
        "All four α-Cr₂O₃(0001) interfaces (R36, R46, R47, and R48) were evaluated under uniform antiferromagnetic (AFM, 6-up/6-down layer-alternating) spin initialization^{22} at U_eff(Cr) = 3.50 eV on the 30-atom Cr-terminated four-Cr-layer slab (Cr₁₂O₁₈, Cr z-span 3.46–3.60 Å). "
        "Two systems in the 50-case cohort violated uniform reference criteria and were excluded from protocol-controlled statistics (n = 48): R20 (CeO₂(111)–OH/M–OH), which underwent spontaneous host proton rearrangement during DFT relaxation, and R37 (NiO(100)/2×MeNH₂), which was evaluated at U_eff(Ni) = 0 eV. "
        "Matched bare-oxide controls (host, CO₂, H₂O relaxations and Hessians) were computed with identical VASP settings for bare ZnO(10−10) and bare t-ZrO₂(101), alongside isolated gas-phase modifier relaxations (15 Å cubic boxes, 500 eV PBE-D3(BJ)) for the five leading modifiers to evaluate anchoring energies E_bind(mod) = E(slab + mod) − E(bare slab) − E(mod_gas)."
    )

    add_heading(doc, "2.3. Site-Matched Thermochemistry and Saddle-Escape Controls", 2)
    add_rich_para(
        doc,
        "Harmonic vibrational frequencies were computed by central finite differences (IBRION = 5, NFREE = 2, 0.015–0.020 Å displacements). "
        "Adsorption Gibbs free energies under representative DAC conditions (T = 298.15 K, p(CO₂) = 4.0 × 10⁻⁴ bar [400 ppm], p(H₂O) = 0.015845 bar [50% RH])^{1} were evaluated via the rigid-rotor harmonic oscillator (RRHO) approximation using site-matched local partial Hessians projecting host and adsorbate states onto the same k shared host atoms plus the three adsorbate atoms. "
        "Imaginary modes are omitted from the harmonic vibrational partition function (not inverted to real values), while low real frequencies are floored at ν_min = 50 cm⁻¹ (following standard low-frequency regularization^{23,24} and tested across 25–100 cm⁻¹ and k = 1–3):"
    )
    add_equation(doc, "ΔG(X, T, p) = ΔE(X) + ΔZPE + ΔH_vib(T) − TΔS_vib(T) − Δμ_gas(T, p_X)", 2)
    add_equation(doc, "ΔΔG = ΔG(CO₂) − ΔG(H₂O)", 3)
    add_rich_para(
        doc,
        "Temperature–humidity sweeps evaluated water saturation vapor pressure using the Buck vapor-pressure correlation (1981 formulation with 1996 coefficients):^{25,26}"
    )
    add_equation(doc, "p_sat(T_C) = 6.1121 × 10⁻³ exp[(18.678 − T_C/234.5)(T_C / (257.14 + T_C))]  bar", 4)
    add_rich_para(
        doc,
        "Equilibrium DAC screening requires both ΔG(CO₂) < 0 and ΔΔG < 0. "
        "Across the initial 50 vibrational triplets (Figure S1c), 32 were zero-imaginary-mode minima and 18 exhibited imaginary modes (5 among the CO₂-selective sorbents: R23 H₂O [278.48i cm⁻¹], R49 CO₂ [44.05i cm⁻¹], R03 H₂O/CO₂/host, R13 CO₂, and R14 CO₂/H₂O/host; plus 13 non-selective interfaces). "
        "All five selective sorbents with imaginary modes underwent eigenspace displacement (±0.15 Å along the imaginary eigenvector), conjugate-gradient relaxation, and fresh IBRION = 5 Hessian verification; the 13 non-selective interfaces were not re-relaxed because they fail thermodynamic thresholds (though 8 carry CO₂-state imaginary modes, all exhibit ΔΔG ≥ +4.51 kJ mol⁻¹ and nearest-threshold R31 at ΔΔG = +7.27 kJ mol⁻¹ has zero imaginary modes)."
    )

    add_heading(doc, "2.4. Statistical Benchmarking and LOBSTER Chemical Bonding", 2)
    add_rich_para(
        doc,
        "All uMLIP models were benchmarked on the uniform AFM DFT cohort (n = 50, n = 48 clean excluding R20/R37, and n = 47 excluding R20/R37/R07) using MAE, MaxAE, binary confusion metrics at ΔΔE_ML < 0, and Precision–Recall Average Precision (AP, positive class ΔΔE_DFT < 0, 25/50 systems) implemented with scikit-learn^{27} and SciPy.^{28} "
        "Uncertainty intervals used paired nonparametric bootstrapping (10,000 resamples across n = 50),^{29} reporting paired differences uniformly as Selection consensus minus comparator for ΔMAE, ΔAP, ΔFNR, and ΔFPR. "
        "Net atomic charges were partitioned via grid-based Henkelman Bader analysis,^{30,31} and occupied adsorbate p-band centroids (ε_p, −10 to 0 eV vs E_F) and Fermi-level shifts (ΔE_F) were extracted from static PBE+U wavefunctions. "
        "Crystal orbital overlap and Hamilton populations (pCOOP/pCOHP) were computed with LOBSTER 6.0.0^{32–34} using recommended PAW basis sets (C/N/O 2s2p, H 1s, Zn 3d4s, Zr 4s4p4d5s; NBANDS ≥ local basis orbitals). "
        "We report spin-summed per-bond ICOHP(E_F) alongside valence-occupied (−10 to 0 eV) integrated bonding and antibonding ICOOP across gas CO₂ (spilling 1.74%), all five CO₂-bound Top-5 interfaces (0.98%–1.05%), and all five H₂O-bound Top-5 interfaces (0.98%–1.05%). "
        "Because gas-phase H₂O and isolated carbonate were not projected in LOBSTER, CO₂ net Δ|ICOHP| is strictly compared against gross H₂O surface-channel |ICOHP| sums."
    )

    # ==========================================================
    # 3. RESULTS AND DISCUSSION
    # ==========================================================
    add_heading(doc, "3. Results and discussion", 1)

    add_heading(doc, "3.1. Screening Landscape and Uniform-AFM uMLIP Benchmarking", 2)
    add_rich_para(
        doc,
        "Figure 1 summarizes the multi-fidelity screening flow from the 1,000-interface library to the 50-interface DFT cohort and 16 CO₂-selective sorbents under ambient DAC conditions. "
        "Initial MACE r²SCAN CO₂ (Figure 1a; 1,000 interfaces) and H₂O (Figure 1b; 884 evaluated interfaces) binding distributions span physisorbed to overbound chemisorbed states, while the 50 DFT-promoted interfaces cluster within the moderate-to-strong binding window. "
        "The four-stage alluvial flow (Figure 1c) traces all 1,000 interfaces from the five equal-size oxide family blocks (200 each) through initial MACE r²SCAN binding channels (337 terrace carbonate, 262 covalent carbamate, 385 physisorbed, 16 other), four-model cross-scoring (409 scored vs 591 not cross-scored), and uniform-AFM DFT outcomes (16 selective sorbents, 34 non-selective DFT systems, 950 MLIP-only). "
        "Comparing each modifier against its bare F01 slab in MACE r²SCAN (Figure 1d) shows strongly support-dependent selectivity shifts across hydroxylated TiO₂, CeO₂, ZnO, and t-ZrO₂; blank columns (notably F19 N-methylpiperazine [19/20], F47 TBD [17/20], and F42 imidazole [14/20]) mark interfaces omitted prior to H₂O scoring (116/1,000 CO₂-only systems). "
        f"Within the 409 four-model scored interfaces (Figure 1e), strict criteria selected 47 candidates and widening added 12 (59 eligible total, of which 50 entered periodic DFT while 9 eligible t-ZrO₂ interfaces [consensus ΔΔE down to −31.40 kJ mol⁻¹ on F46 DBN] remained unevaluated due to the 6/6 family cap). "
        f"Because DFT verification was restricted to this 50-interface bounded subset (yielding 16/50 = 32% selective sorbents), our uMLIP benchmark constitutes a strictly conditional validation inside the funnel window; recall and error behavior among the {excl['excluded_total']} excluded interfaces ({excl['bare_refs']} bare references, {excl['omitted_before_h2o']} omitted before H₂O scoring, {excl['weak_co2_gt_m32']} weak CO₂ [> −32 kJ mol⁻¹], {excl['overbound_co2_lt_m108']} overbound [< −108 kJ mol⁻¹], {excl['strongly_h2o_selective_gt_p22']} strongly H₂O-selective [ΔΔE > +22 kJ mol⁻¹], and {excl['remaining_readiness_or_4mlip_window']} excluded by readiness or four-model window/spread filters) were not sampled by DFT."
    )
    add_rich_para(
        doc,
        f"Evaluating all six uMLIP estimators against the uniform AFM DFT targets (Table 2, Figure 2, and Figure 3) reveals both strengths and limits of multi-potential ensembling. "
        f"On point-wise error and ranking, the prospective four-model selection consensus (Joint MAE = {mods_bench['Selection consensus']['MAE_joint_n50']:.2f} kJ mol⁻¹, AP = {mods_bench['Selection consensus']['AP']:.3f} at n = 50) provides no improvement over MACE r²SCAN alone ({mods_bench['MACE r2SCAN']['MAE_joint_n50']:.2f} kJ mol⁻¹, AP = {mods_bench['MACE r2SCAN']['AP']:.3f}; Figure 3a,b). "
        f"A retrospective three-model mean excluding UMA lowers Joint MAE to {mods_bench['3-model mean']['MAE_joint_n50']:.2f} kJ mol⁻¹ (AP = {mods_bench['3-model mean']['AP']:.3f}; paired bootstrap Selection minus 3-model mean: ΔJoint MAE = {pd_ci['dMAE_joint']['mean_diff']:+.2f} kJ mol⁻¹, 95% CI [{pd_ci['dMAE_joint']['ci95'][0]:+.2f}, {pd_ci['dMAE_joint']['ci95'][1]:+.2f}]; ΔAP = {pd_ci['dAP']['mean_diff']:+.3f} [{pd_ci['dAP']['ci95'][0]:+.3f}, {pd_ci['dAP']['ci95'][1]:+.3f}]; Figure 3c). "
        f"Note also that dispersion treatment modulates individual rankings: applying D3(BJ) on the UMA selectivity head yields AP = {clf_ci['uma_ap_omatD3']:.3f} versus {clf_ci['uma_ap_raw_noD3']:.3f} for bare UMA OMat24, while Orb-v3's asymmetric D3(BJ) treatment (applied to CO₂ but omitted on H₂O) likely contributes to its elevated false-positive rate (FPR = {clf50['Orb-v3']['fpr']:.3f}). "
        f"At the binary selectivity cutoff (ΔΔE_ML < 0 vs ΔΔE_DFT < 0, 25/50 positives; Table 2 and Table S3), selection consensus records precision = {clf50['Selection consensus']['precision']:.3f}, recall = {clf50['Selection consensus']['recall']:.3f}, FPR = {clf50['Selection consensus']['fpr']:.3f}, and FNR = {clf50['Selection consensus']['fnr']:.3f} (TP = 23, FP = 3, TN = 22, FN = 2; 16/16 selective sorbents)—identical in binary counts to SevenNet ODAC23 alone (23/3/22/2, 46/50 case-level agreement, ΔFNR = {clf_ci['dFNR_Sel_minus_7Net']['mean_diff']:+.3f} [{clf_ci['dFNR_Sel_minus_7Net']['ci95'][0]:+.3f}, {clf_ci['dFNR_Sel_minus_7Net']['ci95'][1]:+.3f}]). "
        f"Relative to MACE r²SCAN alone (FNR = {clf50['MACE r2SCAN']['fnr']:.3f}, 14/16 selective sorbents), the 3-positive FNR reduction yields a paired bootstrap difference ΔFNR = {clf_ci['dFNR_Sel_minus_MACE']['mean_diff']:+.3f} (95% CI [{clf_ci['dFNR_Sel_minus_MACE']['ci95'][0]:+.3f}, {clf_ci['dFNR_Sel_minus_MACE']['ci95'][1]:+.3f}]), which spans zero and mirrors SevenNet's standalone classification behavior rather than a strict emergent consensus gain."
    )
    add_rich_para(
        doc,
        f"Physical error analysis shows that inter-model spread σ is uncalibrated for detecting DFT-only rearrangements across both ΔΔE and CO₂ targets (Figure 3d): "
        f"dissociative H₂O chemisorption on Fe₂O₃ in R07 (|ΔΔE error| = 154 kJ mol⁻¹, MaxAE across all estimators; Figure 2a,b,e) and host proton transfer on CeO₂ in R20 (|CO₂ error| = 127 kJ mol⁻¹ while |ΔΔE error| cancels to 6 kJ mol⁻¹; Figure 2c,e) occur at moderate σ ({BASE50.loc[7, 'Spread_4Lab_CO2_kJ']:.1f} and {BASE50.loc[20, 'Spread_4Lab_CO2_kJ']:.1f} kJ mol⁻¹). "
        f"Excluding R20 and R37 (n = 48 clean cohort) lowers selection-consensus Joint MAE from {mods_bench['Selection consensus']['MAE_joint_n50']:.2f} to {mods_bench['Selection consensus']['MAE_joint_n48']:.2f} kJ mol⁻¹, and further excluding R07 (n = 47) reaches {mods_bench['Selection consensus']['MAE_joint_n47']:.2f} kJ mol⁻¹ (Figure 2d). "
        f"CO₂ residuals exhibit a negative slope against DFT ΔE (all-50 OLS slope = {sl['ols_all50']:.2f}; Figure 2c), dropping to {sl['ols_excl_R20']:.2f} without R20 (Theil–Sen {sl['theil_sen_all50']:.2f}). "
        f"Although universal MLIPs exhibit genuine PES softening,^{{12}} a zero-softening Monte Carlo simulation matching the 409-interface dispersion (N = {desc_mc['window_truncation_mc']['N']:,}, true SD = {desc_mc['window_truncation_mc']['sd_true_kJ']:.1f} kJ mol⁻¹, unbiased Gaussian error σ = {desc_mc['window_truncation_mc']['sigma_err_kJ']:.1f} kJ mol⁻¹) shows that simply conditioning on ML ∈ [−108, −32] kJ mol⁻¹ produces a spurious residual slope of {desc_mc['window_truncation_mc']['slope_in_window']:+.2f}, confirming substantial regression-to-the-mean amplification from window selection. "
        f"Under the uniform AFM protocol, the R47 CO₂ residual is +{sl['r47_afm_res_kJ']:.1f} kJ mol⁻¹ (DFT −132.42 vs ML −106.52 kJ mol⁻¹), smaller than R06 (+{sl['r06_res_kJ']:.1f}) and R48 (+{sl['r48_afm_res_kJ']:.1f} kJ mol⁻¹); across oxide families (Figure 2f), errors peak on redox-active Cr₂O₃ and CeO₂ and are smallest on closed-shell MgO, SiO₂, SnO₂, and Al₂O₃."
    )

    add_heading(doc, "3.2. Single-Site DAC Thermochemistry and Binding Motifs", 2)
    add_rich_para(
        doc,
        f"Across the clean protocol-controlled cohort (n = 48; Table 3 and Figure 4c), CO₂ binding motif strongly governs selectivity: "
        f"oxide-bound carbonate/bicarbonate states (n = 19) are the only class with negative mean and median selectivity (mean {motifs['carbonate/bicarbonate']['mean_ddG']:+.2f}, median {motifs['carbonate/bicarbonate']['median_ddG']:+.2f} kJ mol⁻¹), "
        f"whereas direct amine carbamates (n = 23) are strongly H₂O-selective (mean {motifs['carbamate']['mean_ddG']:+.2f}, median {motifs['carbamate']['median_ddG']:+.2f} kJ mol⁻¹; excluding dissociative R07 shifts carbamate mean to {carb_r07['carbamate_mean_without_R07']:+.2f} and median to {carb_r07['carbamate_median_without_R07']:+.2f} kJ mol⁻¹), consistent with moisture competition limits of chemisorbents in humid air.^{{1}} "
        f"Bent/activated CO₂ (n = 4; median {motifs['bent/activated']['median_ddG']:+.2f}) and physisorbed CO₂ (n = 2; mean {motifs['physisorbed']['mean_ddG']:+.2f} kJ mol⁻¹) rarely overcome water competition. "
        f"Grouped by modifier class (Figure 4d), only multi-member classes (n ≥ 3) with negative medians are diamines (n = 4), alkanolamines (n = 3), and amino acids (n = 3); single-member classes (n = 1) are plotted strictly as individual points. "
        f"Applying ambient DAC criteria (ΔG(CO₂) < 0 and ΔΔG < 0 at 298.15 K, 400 ppm CO₂, and 50% RH) across all 50 interfaces (Table 4 and Figure 4a,b; full 50-interface dataset in Table S4) yields 16 CO₂-selective sorbents. "
        f"As illustrated by the R29 thermodynamic waterfall (Figure 4e), gas-phase entropy penalties (−TΔS = +68.9 kJ mol⁻¹ for CO₂ vs +52.4 kJ mol⁻¹ for H₂O; difference +16.5 kJ mol⁻¹) together with ZPE and thermal enthalpy terms produce a net ΔG_corr(CO₂) − ΔG_corr(H₂O) selectivity offset of +14.94 kJ mol⁻¹ in R29 (median +{desc_mc['clean_n48_dGcorr_diff_kJ']['median']:.2f} kJ mol⁻¹, range +{desc_mc['clean_n48_dGcorr_diff_kJ']['min']:.2f} to +{desc_mc['clean_n48_dGcorr_diff_kJ']['max']:.2f} kJ mol⁻¹ across n = 48), so electronic CO₂ binding must exceed H₂O by ~13–15 kJ mol⁻¹ on average (15 kJ mol⁻¹ in R29) to break even. "
        f"Across n = 48 (Figure S2), Bader charge separates carbamates (q(CO₂) = {q_caba.min():.2f} to {q_caba.max():.2f} e) from carbonates/bicarbonates ({q_carb.min():.2f} to {q_carb.max():.2f} e; Figure S2a), and ∠OCO tightens inversely with Δd(C–O) (ρ = {angle_dco_rho:.2f}; Figure S2b). "
        f"However, scalar correlations against thermochemistry are weak and largely non-significant across the eight tested pairs (Figure S2c,d): none correlate with ΔΔG (all |ρ| ≤ 0.284, unadjusted p ≥ 0.050), and only q(CO₂) versus ΔG(CO₂) (ρ = {desc_mc['n48_spearman_8tests']['q_CO2_e']['vs_dG_CO2']['rho']:.2f}, unadjusted p = {desc_mc['n48_spearman_8tests']['q_CO2_e']['vs_dG_CO2']['p']:.3f}) reaches nominal p < 0.05 before multiple-testing correction (Bonferroni p_Bonf = {desc_mc['n48_spearman_8tests']['q_CO2_e']['vs_dG_CO2']['p_bonf8']:.2f}). "
        f"Evaluating the two-objective trade-off between easier thermal regeneration (less negative CO₂ ΔG) and higher humidity selectivity (more negative ΔΔG) across the 16 selective sorbents (Figure S3a) identifies {n_pareto} regeneration–selectivity Pareto-optimal candidates ({pareto_str}) versus {n_dom} dominated systems."
    )

    add_heading(doc, "3.3. Leading Interfaces, Bare-Oxide Controls, and LOBSTER Bonding", 2)
    add_rich_para(
        doc,
        f"All five leading CO₂-selective sorbents are non-magnetic, zero-imaginary-mode minima forming oxide-surface carbonates or monodentate-like carbonates (Table 5, Figure 5): "
        f"R29 (ZnO(10−10)/DBN, ΔG(CO₂) = −43.43, ΔΔG = −32.53 kJ mol⁻¹), R49 (t-ZrO₂(101)/MEA, −32.14, −29.58 kJ mol⁻¹), R23 (ZnO(10−10)/piperazine, −39.19, −26.63 kJ mol⁻¹), "
        f"R50 (t-ZrO₂(101)/DETA, −28.21, −25.55 kJ mol⁻¹), and R12 (t-ZrO₂(101)/EDA, −26.84, −22.90 kJ mol⁻¹). "
        f"These five leads span only two supports—ZnO(10−10) and t-ZrO₂(101)—and their branched competitive free-energy diagram (Figure 5b) alongside bare-oxide ΔG controls (Figure 5d, Table 5) directly falsifies any water-site-blocking explanation. "
        f"On both supports, grafting leaves ΔG(H₂O) nearly invariant at the exact same exposed cation site: on bare ZnO(10−10), H₂O binds at Zn24 (O_w–Zn = {site_elec['Bare_ZnO']['O_w_M_A']:.2f} Å, ΔG(H₂O) = {bare['bare_zno']['dG_H2O_kJ']:.2f} kJ mol⁻¹) versus {site_elec['R29']['O_w_M_A']:.2f}–{site_elec['R23']['O_w_M_A']:.2f} Å and −10.90 to −12.56 kJ mol⁻¹ in R29/R23; on bare t-ZrO₂(101), H₂O binds at Zr44/Zr45 ({site_elec['Bare_ZrO2']['O_w_M_A']:.2f} Å, ΔG(H₂O) = {bare['bare_zro2']['dG_H2O_kJ']:.2f} kJ mol⁻¹) versus {site_elec['R49']['O_w_M_A']:.2f}–{site_elec['R12']['O_w_M_A']:.2f} Å and −2.56 to −3.94 kJ mol⁻¹ in R49/R50/R12. "
        f"Instead, the entire selectivity gain originates from selective CO₂* stabilization at the identical lattice oxygen site (O48 on ZnO: C–O_surf = {site_elec['Bare_ZnO']['C_Osurf_A']:.3f} vs {site_elec['R23']['C_Osurf_A']:.3f}–{site_elec['R29']['C_Osurf_A']:.3f} Å, ΔG(CO₂) deepening from {bare['bare_zno']['dG_CO2_kJ']:.2f} to −39.19/−43.43 kJ mol⁻¹; "
        f"O24 on t-ZrO₂: C–O_surf = {site_elec['Bare_ZrO2']['C_Osurf_A']:.3f} vs {site_elec['R50']['C_Osurf_A']:.3f}–{site_elec['R49']['C_Osurf_A']:.3f} Å, ΔG(CO₂) plunging from {bare['bare_zro2']['dG_CO2_kJ']:.2f} to −26.84/−32.14 kJ mol⁻¹). "
        f"Bare ZnO(10−10) is already selective (ΔΔG = {bare['bare_zno']['ddG_kJ']:.2f} kJ mol⁻¹), whereas bare t-ZrO₂(101) is slightly H₂O-selective ({bare['bare_zro2']['ddG_kJ']:+.2f} kJ mol⁻¹). "
        f"Direct CO₂···H–modifier contacts exist on ZnO (2.72 and 2.35 Å; Figure 5a), whereas CO₂ sits 3.85–4.36 Å from the modifier on t-ZrO₂(101). "
        f"Inspecting clean-host electrostatic shifts in the converged OUTCARs shows that grafting reverses the normal surface dipole (Δp_z = {site_elec['R49']['ddip_z_vs_bare_eA']:+.2f} to {site_elec['R50']['ddip_z_vs_bare_eA']:+.2f} e·Å on ZrO₂; {site_elec['R23']['ddip_z_vs_bare_eA']:+.2f} and {site_elec['R29']['ddip_z_vs_bare_eA']:+.2f} e·Å on ZnO) and upshifts E_F ({site_elec['R49']['dE_F_vs_bare_eV']:+.2f} to {site_elec['R50']['dE_F_vs_bare_eV']:+.2f} eV on ZrO₂; +{site_elec['R23']['dE_F_vs_bare_eV']:.2f} and +{site_elec['R29']['dE_F_vs_bare_eV']:.2f} eV on ZnO), which qualitatively favors polar anionic carbonate formation (bare CO₂* dipole Δp_z = +0.62 e·Å on ZrO₂); however, separating through-space electrostatics from finite-cell image or local relaxation effects requires expanded supercells and plane-averaged electrostatic/Δρ tests, so the exact long-range promotion mechanism on t-ZrO₂ remains unresolved. "
        f"Converged modifier anchoring energies (Table 5) span −74.86 kJ mol⁻¹ (O-anchored MEA in R49, most susceptible to leaching) to −159.70 kJ mol⁻¹ (DBN in R29), with Buck (1996) 400 ppm ΔG = 0 crossings at 418–487 K (Figure 5c). "
        f"Four empirical DFT scope boundaries remain for follow-up: (i) alternative dissociated/hydroxylated H₂O basins on bare and Top-5 surfaces beyond the two sampled MLIP basins, (ii) the 9 unevaluated eligible t-ZrO₂ interfaces and R37 at U_eff(Ni) = 6.20 eV, (iii) higher cutoff and denser k-mesh checks on a t-ZrO₂(101) (1×2×1) lead, and (iv) mixed CO₂ + H₂O coadsorption."
    )
    add_rich_para(
        doc,
        f"Atom-projected densities of states (PDOS), Bader electron redistribution, and LOBSTER 6.0.0 COOP/ICOHP projections (Table 6, Figure 6, and Figure S4) elucidate the covalent carbonate bonding motif. "
        f"Upon CO₂ attachment to O_surf, the occupied (−10 to 0 eV) O_surf 2p 10–90% weight window and median downshift substantially—from −1.86 to −4.76 eV in R29 (Figure 6a) and −1.53 to −2.80 eV in R49 (Figure 6b), with net Bader charge transfer onto CO₂ (q(CO₂) = −0.21 and −0.25 e), mirrored identically in R23 (−1.82 → −4.81 eV, −0.20 e; Figure S4a) and R50 (−1.56 → −3.14 eV, −0.24 e; Figure S4b). "
        f"Relative to gas CO₂ (C–O = 1.177 Å; ICOHP = −18.49 and −18.23 eV, sum 36.72 eV; ICOOP = 0.623/0.628), carbonate formation creates a covalent C–O_surf bond (−10.27 to −10.43 eV; ICOOP 0.286–0.323) alongside one or two M–O_ads bonds. "
        f"Integrating the valence (−10 to 0 eV) pCOOP curves separately into bonding (> 0) and antibonding (< 0) channels shows that while C–O_surf sustains small occupied antibonding populations (ICOOP_anti = {lob_occ['R49']['C_Osurf_ICOOP_anti']:.2f} to {lob_occ['R23']['C_Osurf_ICOOP_anti']:.2f} vs bonding +{lob_occ['R49']['C_Osurf_ICOOP_bond']:.2f} to +{lob_occ['R29']['C_Osurf_ICOOP_bond']:.2f}; Figures 6a,b and S4), M–O_ads remains predominantly bonding (ICOOP_anti = −0.051 to −0.024 vs +0.130 to +0.150). "
        f"Accounting for 9.19–9.67 eV internal C–O weakening (Figure 6c) leaves a positive net CO₂ covalent balance (Δ|ICOHP| = +{nb['R29']['co2_net_balance_eV']:.2f} to +{nb['R50']['co2_net_balance_eV']:.2f} eV; Figure 6d), compared with gross H₂O surface-channel sums of {nb['R29']['h2o_surface_eV']:.2f}–{nb['R49']['h2o_surface_eV']:.2f} eV. "
        f"We explicitly caution that CO₂ net vs H₂O gross ICOHP comparisons exclude gas-phase H₂O LOBSTER projections and electrostatic terms, and that R49 PDOS/Bader derives from the isoenergetic (+0.08 kJ mol⁻¹, 0.020 Å MIC-RMSD) baseline wavefunction while R49 COOP uses the escaped 0-imaginary-mode geometry."
    )

    add_heading(doc, "3.4. Hessian Stability, Cr₂O₃ Spin-State Artifact Audit, and Convergence", 2)
    add_rich_para(
        doc,
        f"Targeted controls quantify dynamical, magnetic, and numerical uncertainties (Table 7, Figure 7, Figure S1, and Table S5). "
        f"Initial-baseline versus final site-matched ΔΔG parity (Figure S1a) highlights the four interfaces shifted by saddle escapes (R23, R49) or uniform AFM Cr₂O₃ updates (R47, R46), while varying ν_min across 25–100 cm⁻¹ induces median shifts near 0 kJ mol⁻¹ (≤3.5 kJ mol⁻¹ at 100 cm⁻¹; Figure S1b). "
        f"Escaping R23 H₂O (278.48i → 0 imag) stabilized H-bonded water by −20.44 kJ mol⁻¹ (ΔΔG −49.48 → −26.63 kJ mol⁻¹), and escaping R49 CO₂ (44.05i → 0 imag) tightened ΔΔG from −26.39 to −29.58 kJ mol⁻¹ (rank #2). "
        f"R14 and R13 CO₂ escapes remained isoenergetic ({r14['dE_esc_minus_orig_kJ']:+.2f} and {r13['dE_esc_minus_orig_kJ']:+.2f} kJ mol⁻¹) and softened modes below 50 cm⁻¹ ({r14['esc_imag_cm1'][0]:.2f}i and {r13['esc_imag_cm1'][0]:.2f}i cm⁻¹), whereas R03 H₂O (+0.15 Å) converged +{r03['dE_esc_minus_orig_kJ']:.2f} kJ mol⁻¹ higher so R03 retains its lower baseline (where its 70.19i mode is omitted from RRHO, leaving the qualitative selectivity unchanged). "
        f"All 18 baseline triplets with imaginary modes are cataloged by state in Table S5 (Figure S1c): 8 of the 13 non-selective interfaces carry CO₂-state imaginary modes, though all 8 have positive ΔΔG (+4.51 to +28.13 kJ mol⁻¹) and near-threshold R31 (CeO₂/glycolate, ΔΔG = +7.27 kJ mol⁻¹) has zero imaginary modes. "
        f"Frequency-floor sweeps (25–100 cm⁻¹, Figure 7a), R29 Buck (1996) T–RH contours (273–360 K, 10–90% RH; Figure S1d), shared-subspace size k = 1–3 (Figure 7b; R29 #1, R49 #2, R12 #5 invariant; R23/R50 swap 3/4 at k = 1 by 0.01 kJ mol⁻¹), and R29 cutoff/k-mesh/LREAL/vacuum checks (≤2.38 kJ mol⁻¹; with ZrO₂ k-mesh check left for future work) confirm Top-5 robustness."
    )
    add_rich_para(
        doc,
        f"Spin-state verification on α-Cr₂O₃(0001) exposes a thin polar-slab artifact rather than an unambiguous bulk-like magnetic ground state (Table 8, Figures 7c,d and S3b). "
        f"Under uniform AFM initialization (U_eff = 3.50 eV), all four Cr₂O₃ interfaces remain selective but drop outside the Top-5: R36 (−19.46, 6th), R48 (−18.99, 7th), R47 (−14.98, 9th, vs −42.36 kJ mol⁻¹ FM), and R46 (−12.01 kJ mol⁻¹, 12th). "
        f"However, converged AFM total energies sit +0.42 to +0.70 eV above FM on this asymmetric 4-Cr-layer Cr₁₂O₁₈ slab; furthermore, whereas R36 and R48 AFM hosts converge to exact zero total magnetization ({mag_hosts['R36']:+.3f} and {mag_hosts['R48']:+.3f} μ_B), the R47 AFM host converges to a distinct ferrimagnetic/canted SCF solution (M_tot = {mag_hosts['R47']:+.3f} μ_B with Cr4 = −2.00 μ_B), explaining its smaller host offset (+0.420 vs +0.671/+0.674 eV). "
        f"Layer-resolved Cr 3d PDOS analysis (Figure S3b) reveals that clean AFM metallicity (DOS_up(E_F) = {cr_mag['r47_afm_dos_at_ef']['host']['DOS_up_at_EF']:.2f} eV⁻¹)^{{22}} resides on the fixed, undercoordinated bottom Cr layer (15/30 slab atoms fixed; z = 8.50 Å, DOS_d(E_F) = 1.43–3.04 eV⁻¹), whereas top amine-coordinated Cr ions (z = 11.93–11.94 Å) already open a 1.70–1.72 eV local gap; top-side CO₂ adsorption then collapses DOS_d(E_F) to 0.000 eV⁻¹ across every layer including the bottom fixed layer (0.51–1.46 eV gaps; Figure 7c). "
        f"Because this behavior signals polar-slab charge compensation across an unrelaxed bottom termination, neither thin-slab magnetic branch (E_AFM − E_FM) represents bulk-converged Cr₂O₃ thermochemistry—symmetric thicker slabs are needed if Cr₂O₃ is ever targeted. "
        f"Crucially, none of our main findings or Top-5 leads rely on Cr₂O₃: all five top candidates are closed-shell, non-magnetic ZnO and t-ZrO₂ interfaces."
    )

    # ==========================================================
    # 4. CONCLUSIONS
    # ==========================================================
    add_heading(doc, "4. Conclusions", 1)
    add_rich_para(
        doc,
        f"Combining 1,000 functionalized oxide interfaces across four uMLIPs with 50 PBE-D3(BJ)+U DFT triplets, site-matched harmonic thermochemistry, bare-oxide controls, saddle escapes, and LOBSTER 6.0.0 analysis yields four findings:\n"
        f"1. Realistic uMLIP ensemble value (conditional on the DFT window): Within the 50-case uniform AFM benchmark, four-model selection consensus (Joint MAE = {mods_bench['Selection consensus']['MAE_joint_n50']:.2f} kJ mol⁻¹, AP = {mods_bench['Selection consensus']['AP']:.3f}) does not beat MACE r²SCAN alone ({mods_bench['MACE r2SCAN']['MAE_joint_n50']:.2f} kJ mol⁻¹, AP = {mods_bench['MACE r2SCAN']['AP']:.3f}), and the three-model mean ({mods_bench['3-model mean']['MAE_joint_n50']:.2f} kJ mol⁻¹) wins only retrospectively. At ΔΔE_ML < 0, selection consensus matches SevenNet ODAC23 identically (23/3/22/2, FNR = 0.080, ΔFNR = 0.000 [−0.111, +0.115]), while its ΔFNR difference against MACE (−0.120 [−0.294, +0.043]) spans zero. Inter-model spread σ does not flag DFT-only rearrangements (R07 H₂O dissociation, R20 proton transfer), and zero-softening Monte Carlo modeling (slope −0.255) confirms substantial window-truncation amplification of negative residual slopes.\n"
        f"2. Non-magnetic, zero-imaginary-mode Top-5 shortlist: Sixteen interfaces satisfy single-site DAC criteria (400 ppm CO₂, 50% RH, 298.15 K), led by five 0-imaginary-mode non-magnetic oxide carbonates on ZnO(10−10) (R29 −32.53, R23 −26.63 kJ mol⁻¹) and t-ZrO₂(101) (R49 −29.58, R50 −25.55, R12 −22.90 kJ mol⁻¹; 418–487 K crossings), completely decoupled from thin polar-slab Cr₂O₃ spin-state artifacts.\n"
        f"3. CO₂-stabilization mechanism vs unresolved long-range electrostatics: Bare-oxide controls prove ΔG(H₂O) stays invariant upon grafting while same-site CO₂* binding deepens by 16–30 kJ mol⁻¹, tracking host surface-dipole reversal and E_F upshifts without direct Zr–H₂O site blockage; scalar descriptors remain weak/non-significant after Bonferroni correction (all |ρ| ≤ 0.284 vs ΔΔG).\n"
        f"4. Bonding consistency and required follow-up calculations: LOBSTER 6.0.0 shows net covalent gains (+2.70 to +5.50 eV) and predominantly bonding M–O_ads channels alongside minor valence C–O_surf antibonding (ICOOP_anti = −0.140 to −0.095). Future validation should evaluate dissociated H₂O basins on bare/Top-5 surfaces, the 9 unevaluated eligible t-ZrO₂ interfaces and R37 (U = 6.2 eV), t-ZrO₂ (1×2×1) cutoff/k-mesh convergence, and gas H₂O LOBSTER / escaped-R49 PDOS."
    )

    # ==========================================================
    # DATA AVAILABILITY STATEMENT
    # ==========================================================
    add_heading(doc, "Data availability", 1)
    add_rich_para(
        doc,
        "All screening tables, relaxed DFT structures, vibrational Hessians, PDOS/Bader outputs, gas-phase modifier anchoring runs, LOBSTER 6.0.0 bonding files, and standalone analysis, verification, and figure-generation scripts are publicly available at https://github.com/Tonoy77/co2-adsorption-data (Releases v1.0.0, v2.0.1, and v2.0.2; code under MIT License, data under CC-BY-4.0). "
        "Exact uMLIP checkpoints are pinned in Table S1 and the repository README."
    )

    # ==========================================================
    # REFERENCES (34 sequentially cited verified references, strictly monotonic 1..34)
    # ==========================================================
    add_heading(doc, "References", 1)
    refs = [
        "(1) Sanz-Pérez, E. S.; Murdock, C. R.; Didas, S. A.; Jones, C. W. Direct Capture of CO₂ from Ambient Air. Chem. Rev. 2016, 116, 11840–11876. DOI: 10.1021/acs.chemrev.6b00173.",
        "(2) Batatia, I.; Kovács, D. P.; Simm, G. N. C.; Ortner, C.; Csányi, G. MACE: Higher Order Equivariant Message Passing Neural Networks for Fast and Accurate Force Fields. Adv. Neural Inf. Process. Syst. 2022, 35, 11423–11436. DOI: 10.48550/arXiv.2206.07697.",
        "(3) Batatia, I.; Lin, C.; Hart, J.; Kasoar, E.; Elena, A. M.; Norwood, S. W.; et al. Cross Learning between Electronic Structure Theories for Unifying Molecular, Surface, and Inorganic Crystal Foundation Force Fields. arXiv 2025, 2510.25380. DOI: 10.48550/arXiv.2510.25380.",
        "(4) Kaplan, A. D.; Liu, R.; Qi, J.; Ko, T. W.; Deng, B.; Riebesell, J.; et al. A Foundational Potential Energy Surface Dataset for Materials. arXiv 2025, 2503.04070. DOI: 10.48550/arXiv.2503.04070.",
        "(5) Furness, J. W.; Kaplan, A. D.; Ning, J.; Perdew, J. P.; Sun, J. Accurate and Numerically Efficient r²SCAN Meta-Generalized Gradient Approximation. J. Phys. Chem. Lett. 2020, 11, 8208–8215. DOI: 10.1021/acs.jpclett.0c02405.",
        "(6) Park, Y.; Kim, J.; Hwang, S.; Han, S. Scalable Parallel Algorithm for Graph Neural Network Interatomic Potentials in Molecular Dynamics Simulations. J. Chem. Theory Comput. 2024, 20, 4857–4868. DOI: 10.1021/acs.jctc.4c00190.",
        "(7) Kim, J.; You, J.; Park, Y.; Lim, Y.; Kang, Y.; Kim, J.; et al. Optimizing Cross-Domain Transfer for Universal Machine Learning Interatomic Potentials. Nat. Commun. 2026, 17, 3432. DOI: 10.1038/s41467-026-70195-8.",
        "(8) Sriram, A.; Choi, S.; Yu, X.; Brabson, L. M.; Das, A.; Ulissi, Z.; et al. The Open DAC 2023 Dataset and Challenges for Sorbent Discovery in Direct Air Capture. ACS Cent. Sci. 2024, 10, 923–941. DOI: 10.1021/acscentsci.3c01629.",
        "(9) Rhodes, B.; Vandenhaute, S.; Šimkus, V.; Gin, J.; Godwin, J.; Duignan, T.; et al. Orb-v3: Atomistic Simulation at Scale. arXiv 2025, 2504.06231. DOI: 10.48550/arXiv.2504.06231.",
        "(10) Barroso-Luque, L.; Shuaibi, M.; Fu, X.; Wood, B. M.; Dzamba, M.; Gao, M.; et al. Open Materials 2024 (OMat24) Inorganic Materials Dataset and Models. arXiv 2024, 2410.12771. DOI: 10.48550/arXiv.2410.12771.",
        "(11) Wood, B. M.; Dzamba, M.; Fu, X.; Gao, M.; Shuaibi, M.; Barroso-Luque, L.; et al. UMA: A Family of Universal Models for Atoms. arXiv 2025, 2506.23971. DOI: 10.48550/arXiv.2506.23971.",
        "(12) Deng, B.; Choi, Y.; Zhong, P.; Riebesell, J.; Anand, S.; Li, Z.; Jun, K.; Persson, K. A.; Ceder, G. Systematic Softening in Universal Machine Learning Interatomic Potentials. npj Comput. Mater. 2025, 11, 9. DOI: 10.1038/s41524-024-01500-6.",
        "(13) Hjorth Larsen, A.; Jørgen Mortensen, J.; Blomqvist, J.; Castelli, I. E.; Christensen, R.; Dułak, M.; Friis, J.; Groves, M. N.; Hammer, B.; Hargus, C.; et al. The Atomic Simulation Environment—A Python Library for Working with Atoms. J. Phys.: Condens. Matter 2017, 29, 273002. DOI: 10.1088/1361-648X/aa680e.",
        "(14) Kresse, G.; Furthmüller, J. Efficient Iterative Schemes for Ab Initio Total-Energy Calculations Using a Plane-Wave Basis Set. Phys. Rev. B 1996, 54, 11169–11186. DOI: 10.1103/PhysRevB.54.11169.",
        "(15) Blöchl, P. E. Projector Augmented-Wave Method. Phys. Rev. B 1994, 50, 17953–17979. DOI: 10.1103/PhysRevB.50.17953; Kresse, G.; Joubert, D. From Ultrasoft Pseudopotentials to the Projector Augmented-Wave Method. Phys. Rev. B 1999, 59, 1758–1775. DOI: 10.1103/PhysRevB.59.1758.",
        "(16) Perdew, J. P.; Burke, K.; Ernzerhof, M. Generalized Gradient Approximation Made Simple. Phys. Rev. Lett. 1996, 77, 3865–3868. DOI: 10.1103/PhysRevLett.77.3865.",
        "(17) Grimme, S.; Antony, J.; Ehrlich, S.; Krieg, H. A Consistent and Accurate Ab Initio Parametrization of Density Functional Dispersion Correction (DFT-D) for the 94 Elements H–Pu. J. Chem. Phys. 2010, 132, 154104. DOI: 10.1063/1.3382344.",
        "(18) Grimme, S.; Ehrlich, S.; Goerigk, L. Effect of the Damping Function in Dispersion Corrected Density Functional Theory. J. Comput. Chem. 2011, 32, 1456–1465. DOI: 10.1002/jcc.21759.",
        "(19) Neugebauer, J.; Scheffler, M. Adsorbate-Substrate and Adsorbate-Adsorbate Interactions of Na and K Adlayers on Al(111). Phys. Rev. B 1992, 46, 16067–16080. DOI: 10.1103/PhysRevB.46.16067.",
        "(20) Dudarev, S. L.; Botton, G. A.; Savrasov, S. Y.; Humphreys, C. J.; Sutton, A. P. Electron-Energy-Loss Spectra and the Structural Stability of Nickel Oxide: An LSDA+U Study. Phys. Rev. B 1998, 57, 1505–1509. DOI: 10.1103/PhysRevB.57.1505.",
        "(21) Wang, L.; Maxisch, T.; Ceder, G. Oxidation Energies of Transition Metal Oxides within the GGA+U Framework. Phys. Rev. B 2006, 73, 195107. DOI: 10.1103/PhysRevB.73.195107.",
        "(22) Rohrbach, A.; Hafner, J.; Kresse, G. Ab Initio Study of the (0001) Surfaces of Hematite and Chromia: Influence of Strong Electronic Correlations. Phys. Rev. B 2004, 70, 125426. DOI: 10.1103/PhysRevB.70.125426.",
        "(23) Ribeiro, R. F.; Marenich, A. V.; Cramer, C. J.; Truhlar, D. G. Use of Solution-Phase Vibrational Frequencies in Continuum Models for the Free Energy of Solvation. J. Phys. Chem. B 2011, 115, 14556–14562. DOI: 10.1021/jp205508z.",
        "(24) Grimme, S. Supramolecular Binding Thermodynamics by Dispersion-Corrected Density Functional Theory. Chem. Eur. J. 2012, 18, 9955–9964. DOI: 10.1002/chem.201200497.",
        "(25) Buck, A. L. New Equations for Computing Vapor Pressure and Enhancement Factor. J. Appl. Meteorol. 1981, 20, 1527–1532. DOI: 10.1175/1520-0450(1981)020<1527:NEFCVP>2.0.CO;2.",
        "(26) Buck Research Instruments L.L.C. Model CR-1A Hygrometer Operating Manual, Appendix 1 (1996 Updated Vapor-Pressure Equations); Boulder, CO, 1996.",
        "(27) Pedregosa, F.; Varoquaux, G.; Gramfort, A.; Michel, V.; Thirion, B.; Grisel, O.; et al. Scikit-Learn: Machine Learning in Python. J. Mach. Learn. Res. 2011, 12, 2825–2830.",
        "(28) Virtanen, P.; Gommers, R.; Oliphant, T. E.; Haberland, M.; Reddy, T.; Cournapeau, D.; et al. SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python. Nat. Methods 2020, 17, 261–272. DOI: 10.1038/s41592-019-0686-2.",
        "(29) Efron, B.; Tibshirani, R. J. An Introduction to the Bootstrap; Chapman & Hall/CRC: Boca Raton, FL, 1993.",
        "(30) Henkelman, G.; Arnaldsson, A.; Jónsson, H. A Fast and Robust Algorithm for Bader Decomposition of Charge Density. Comput. Mater. Sci. 2006, 36, 354–360. DOI: 10.1016/j.commatsci.2005.04.010.",
        "(31) Tang, W.; Sanville, E.; Henkelman, G. A Grid-Based Bader Analysis Algorithm without Lattice Bias. J. Phys.: Condens. Matter 2009, 21, 084204. DOI: 10.1088/0953-8984/21/8/084204.",
        "(32) Dronskowski, R.; Blöchl, P. E. Crystal Orbital Hamilton Populations (COHP): Energy-Resolved Visualization of Chemical Bonding in Solids Based on Density-Functional Calculations. J. Phys. Chem. 1993, 97, 8617–8624. DOI: 10.1021/j100135a014.",
        "(33) Maintz, S.; Deringer, V. L.; Tchougréeff, A. L.; Dronskowski, R. Analytic Projection from Plane-Wave and PAW Wavefunctions and Application to Chemical-Bonding Analysis in Solids. J. Comput. Chem. 2013, 34, 2557–2567. DOI: 10.1002/jcc.23424.",
        "(34) Maintz, S.; Deringer, V. L.; Tchougréeff, A. L.; Dronskowski, R. LOBSTER: A Tool to Extract Chemical Bonding from Plane-Wave Based DFT. J. Comput. Chem. 2016, 37, 1030–1035. DOI: 10.1002/jcc.24300; Nelson, R.; Ertural, C.; George, J.; Deringer, V. L.; Hautier, G.; Dronskowski, R. LOBSTER: Local Orbital Projections, Atomic Charges, and Chemical-Bonding Analysis from Projector-Augmented-Wave Wavefunctions. J. Comput. Chem. 2020, 41, 1931–1940. DOI: 10.1002/jcc.26353.",
    ]
    for rtxt in refs:
        add_rich_para(doc, rtxt, space_after=3, line_spacing=1.2, size=10.0)

    # ==========================================================
    # LIST OF TABLES (Main Tables 1–8 followed directly by Table S1–S5)
    # ==========================================================
    add_heading(doc, "List of Tables", 1, page_break_before=True)

    add_booktabs_table(
        doc,
        "Table 1. Six-stage multi-fidelity screening, DFT, thermochemistry, spin, and bonding workflow (aligned with Scheme 1)",
        ["Stage", "Method / Protocol", "Output Scope"],
        [
            ["1. Library", "20 oxide slabs × 50 surface states (F01 bare + 49 modifiers)", "1,000 interfaces (MACE r²SCAN)"],
            ["2. uMLIP screen", "MACE-MH-1 (r²SCAN), SevenNet-Omni-i12, Orb-v3, UMA-S-1.2.1", "884 H₂O; 409 4-MLIP; 59 eligible (253 ready)"],
            ["3. DFT (n=50)", "VASP 6.4.2 PBE-D3(BJ)+U, 500 eV, IDIPOL = 3; family cap 4/6", "50 triplets (150 slabs + 2 gas); 9 ZrO₂ uneval."],
            ["4. RRHO vib.", "Site-matched local Hessians (ν_min = 50 cm⁻¹; imag omitted); 5 escapes", "32 clean + 2 escaped 0-imag (R23, R49)"],
            ["5. Spin & controls", "Uniform AFM α-Cr₂O₃ (U=3.5), bare ZnO/ZrO₂ ΔG, Mod. E_bind, LOBSTER 6.0.0", "AFM Cr₂O₃ audit; Top-5 CO₂/H₂O + gas CO₂"],
            ["6. Shortlist", "Ambient DAC equilibrium criteria (298.15 K, 400 ppm CO₂, 50% RH)", "16 selective sorbents; Top-5 non-mag. (0 imag)"],
        ],
    )

    add_booktabs_table(
        doc,
        "Table 2. uMLIP benchmark against uniform AFM PBE-D3(BJ)+U DFT targets (kJ mol⁻¹; 10,000-resample paired CIs)",
        ["Model / Comparison", "CO₂ MAE", "H₂O MAE", "ΔΔE MAE", "Joint (n=50)", "Joint (n=48)", "Joint (n=47)", "AP", "FPR", "FNR"],
        [
            [
                lbl,
                f"{mods_bench[key]['MAE_CO2']:.2f}", f"{mods_bench[key]['MAE_H2O']:.2f}", f"{mods_bench[key]['MAE_ddE']:.2f}",
                f"{mods_bench[key]['MAE_joint_n50']:.2f}", f"{mods_bench[key]['MAE_joint_n48']:.2f}", f"{mods_bench[key]['MAE_joint_n47']:.2f}",
                f"{mods_bench[key]['AP']:.3f}",
                f"{clf50[key]['fpr']:.3f}",
                f"{clf50[key]['fnr']:.3f}",
            ]
            for lbl, key in [
                ("Selection consensus (4-MLIP)", "Selection consensus"),
                ("3-model mean (retrospective)", "3-model mean"),
                ("MACE-MH-1 r²SCAN", "MACE r2SCAN"),
                ("SevenNet-Omni-i12 ODAC23", "SevenNet ODAC23"),
                ("Orb-v3 conservative + D3", "Orb-v3"),
                ("UMA-S-1.2.1 OMat24", "UMA OMat24"),
            ]
        ] + [[
            "Paired Δ (Sel. − 3-mod.) [95% CI]",
            f"{pd_ci['dMAE_CO2']['mean_diff']:+.2f} [{pd_ci['dMAE_CO2']['ci95'][0]:+.2f},{pd_ci['dMAE_CO2']['ci95'][1]:+.2f}]",
            f"{pd_ci['dMAE_H2O']['mean_diff']:+.2f} [{pd_ci['dMAE_H2O']['ci95'][0]:+.2f},{pd_ci['dMAE_H2O']['ci95'][1]:+.2f}]",
            f"{pd_ci['dMAE_ddE']['mean_diff']:+.2f} [{pd_ci['dMAE_ddE']['ci95'][0]:+.2f},{pd_ci['dMAE_ddE']['ci95'][1]:+.2f}]",
            f"{pd_ci['dMAE_joint']['mean_diff']:+.2f} [{pd_ci['dMAE_joint']['ci95'][0]:+.2f},{pd_ci['dMAE_joint']['ci95'][1]:+.2f}]",
            "—", "—",
            f"{pd_ci['dAP']['mean_diff']:+.3f} [{pd_ci['dAP']['ci95'][0]:+.3f},{pd_ci['dAP']['ci95'][1]:+.3f}]",
            "—", "—",
        ]],
        note=f"Clean subset n = 48 excludes R20 and R37; n = 47 further excludes R07. Positive AP class: ΔΔE_DFT < 0 (25/50). Binary FPR/FNR use ΔΔE_ML < 0 (Table S3): Selection consensus matches SevenNet identically (23/3/22/2, ΔFNR = 0.000 [−0.111, +0.115]); ΔFNR(Sel − MACE) = −0.120 [−0.294, +0.043]. UMA +D3(BJ) gives AP = {clf_ci['uma_ap_omatD3']:.3f} vs {clf_ci['uma_ap_raw_noD3']:.3f} without D3; Orb-v3 applies D3(BJ) on CO₂ only.",
        font_size=7.6,
    )

    add_booktabs_table(
        doc,
        "Table 3. CO₂ binding-motif thermochemistry across the clean protocol cohort (n = 48; excluding R20 and R37)",
        ["CO₂ Motif", "n", "Mean ∠OCO (°)", "Mean ΔE(CO₂)", "Mean ΔΔG", "Median ΔΔG [IQR]", "Mean q(CO₂) (e)"],
        [
            [
                mname, str(motifs[mname]["n"]), f"{motifs[mname]['mean_angle']:.1f}",
                f"{motifs[mname]['mean_dE_CO2']:.2f}", f"{motifs[mname]['mean_ddG']:+.2f}",
                f"{motifs[mname]['median_ddG']:+.2f} [{motifs[mname]['iqr_ddG'][0]:+.1f}, {motifs[mname]['iqr_ddG'][1]:+.1f}]",
                f"{motifs[mname]['mean_q']:.3f}",
            ]
            for mname in ("carbonate/bicarbonate", "bent/activated", "carbamate", "physisorbed")
        ],
        note=f"Energies in kJ mol⁻¹ at 298.15 K, 400 ppm CO₂, 50% RH. Excluding R07 shifts carbamate (n = 22) mean ΔΔG from +28.88 to {carb_r07['carbamate_mean_without_R07']:+.2f} and median from +25.23 to {carb_r07['carbamate_median_without_R07']:+.2f} kJ mol⁻¹.",
        font_size=8.6,
    )

    add_booktabs_table(
        doc,
        "Table 4. Sixteen CO₂-selective sorbent candidates at 298.15 K, 400 ppm CO₂, and 50% RH (uniform AFM Cr₂O₃)",
        ["Pos", "ID", "Support / Modifier", "CO₂ ΔG", "H₂O ΔG", "ΔΔG", "Hessian Status"],
        [
            [
                str(h["pos"]), h["rank_id"], f"{short_slab(h['System_ID'])} / {h['System_ID'].split('__')[1].split('_', 1)[1]}",
                f"{h['dG_CO2_kJ']:.2f}", f"{h['dG_H2O_kJ']:.2f}", f"{h['ddG_kJ']:.2f}",
                ("0 imag (escaped CO₂)" if h["rank_id"] == "R49" else
                 "0 imag (escaped H₂O)" if h["rank_id"] == "R23" else
                 "0 imag (AFM)" if h["rank_id"] in ("R36", "R48", "R47", "R46") else
                 f"{r14['esc_imag_cm1'][0]:.1f}i CO₂ (<50 cm⁻¹)" if h["rank_id"] == "R14" else
                 f"{r13['esc_imag_cm1'][0]:.1f}i CO₂ (<50 cm⁻¹)" if h["rank_id"] == "R13" else
                 "+0.15Å +61 kJ mol⁻¹" if h["rank_id"] == "R03" else "0 imag")
            ]
            for h in hits
        ],
        note="Energies in kJ mol⁻¹. Top-5 leads (positions 1–5) are all non-magnetic zero-imaginary-mode minima.",
        font_size=8.4,
    )

    top5_ids = [29, 49, 23, 50, 12]
    add_booktabs_table(
        doc,
        "Table 5. Thermodynamic, geometric, contact, modifier anchoring, and bare-oxide comparison for the five leading interfaces",
        ["System", "CO₂ ΔE", "CO₂ ΔG", "H₂O ΔG", "ΔΔG", "Mod. E_bind", "CO₂···mod (Å)", "N–M (Å)", "T_cross (K)"],
        [
            [
                f"R{rk} ({short_slab(REV50.loc[rk, 'System_ID']).split('(')[0]}/{REV50.loc[rk, 'System_ID'].split('__')[1].split('_',1)[1]})",
                f"{REV50.loc[rk, 'dE_CO2_Stage4_kJ']:.2f}", f"{REV50.loc[rk, 'dG_CO2']:.2f}",
                f"{REV50.loc[rk, 'dG_H2O']:.2f}", f"{REV50.loc[rk, 'ddG_DAC']:.2f}",
                f"{anch[f'R{rk}']['E_bind_mod_kJ']:.2f}",
                f"{ct[f'R{rk}']['min_co2_mod_dist_A']:.2f}",
                f"{nm[f'R{rk}']['co2']['min_dist_A']:.2f}" + (" (O-anc)" if rk == 49 else ""),
                f"{ct[f'R{rk}']['T_cross_400ppm_K']:.0f}",
            ]
            for rk in top5_ids
        ] + [
            ["Bare ZnO(10−10)", f"{bare['bare_zno']['dE_CO2_kJ']:.2f}", f"{bare['bare_zno']['dE_CO2_kJ']*0 + bare['bare_zno']['dG_CO2_kJ']:.2f}",
             f"{bare['bare_zno']['dG_H2O_kJ']:.2f}", f"{bare['bare_zno']['ddG_kJ']:.2f}", "—", "—", "—", "—"],
            ["Bare t-ZrO₂(101)", f"{bare['bare_zro2']['dE_CO2_kJ']:.2f}", f"{bare['bare_zro2']['dG_CO2_kJ']:.2f}",
             f"{bare['bare_zro2']['dG_H2O_kJ']:.2f}", f"{bare['bare_zro2']['ddG_kJ']:+.2f}", "—", "—", "—", "—"],
        ],
        note="Energies in kJ mol⁻¹ at 298.15 K, 400 ppm CO₂, 50% RH. Mod. E_bind = E(slab + mod) − E(bare slab) − E(mod_gas) computed at identical 500 eV PBE-D3(BJ) settings. T_cross denotes the calculated ΔG(CO₂) = 0 crossing at 400 ppm CO₂.",
        font_size=7.9,
    )

    gas_co2 = lob["gas_co2"]["bonds"]
    add_booktabs_table(
        doc,
        "Table 6. LOBSTER 6.0.0 spin-summed per-bond ICOHP(E_F) (eV), valence (−10 to 0 eV) ICOOP(bond/anti), and net |ICOHP| balance",
        ["System", "Spill (%)", "C–O_surf (bond/anti)", "C–O_ads 1 / 2", "Σ M–O_ads", "CO₂ Net Δ|ICOHP|", "H₂O Gross Surf."],
        [
            ["Gas CO₂", f"{lob['gas_co2']['spilling_pct']:.2f}", "—",
             f"{gas_co2[0]['ICOHP_eV']:.2f} / {gas_co2[1]['ICOHP_eV']:.2f}", "—", "0.00 (ref.)", "—"],
        ] + [
            [
                rk,
                f"{lob['co2_bound'][rk]['spilling_pct']:.2f} / {lob['h2o_bound'][rk]['spilling_pct']:.2f}",
                f"{lob['co2_bound'][rk]['C_Osurf']['ICOHP']:.2f} ({lob_occ[rk]['C_Osurf_ICOOP_bond']:+.2f}/{lob_occ[rk]['C_Osurf_ICOOP_anti']:.2f})",
                f"{lob['co2_bound'][rk]['C_Oads_1']['ICOHP']:.2f} / {lob['co2_bound'][rk]['C_Oads_2']['ICOHP']:.2f}",
                f"{sum(m['ICOHP'] for m in lob['co2_bound'][rk]['M_Oads']):.2f}",
                f"+{nb[rk]['co2_net_balance_eV']:.2f}",
                f"{nb[rk]['h2o_surface_eV']:.2f}",
            ]
            for rk in ["R29", "R49", "R23", "R50", "R12"]
        ],
        note="Basis: useRecommendedBasisFunctions (spilling 0.98%–1.74%). Parentheses list occupied [−10, 0] eV C–O_surf ICOOP (bonding > 0 / antibonding < 0). CO₂ Net Δ|ICOHP| = (|C–O_surf| + Σ|M–O_ads|) − (36.72 − |C–O_ads1| − |C–O_ads2|). H₂O Gross Surf. = |M–O_H2O| + |O_surf···H| (gas-phase H₂O not projected).",
        font_size=7.9,
    )

    r47_mag = cr_mag["afm_vs_fm"]["R47"]["states"]
    r36_mag = cr_mag["afm_vs_fm"]["R36"]["states"]
    r48_mag = cr_mag["afm_vs_fm"]["R48"]["states"]
    add_booktabs_table(
        doc,
        "Table 7. Targeted dynamical, magnetic, and numerical convergence controls",
        ["Control", "Target", "Verified Result"],
        [
            ["R23 H₂O saddle escape", "278.48i → 0 imag (18 real)", "H₂O stabilized −20.44; ΔΔG −49.48 → −26.63 kJ mol⁻¹"],
            ["R49 CO₂ saddle escape", "44.05i → 0 imag (min +63.58 cm⁻¹)", "ΔG(CO₂) −28.95 → −32.14; ΔΔG −26.39 → −29.58 kJ mol⁻¹"],
            ["R03 H₂O +0.15 Å escape", "70.19i → 0 imag (min +50.34 cm⁻¹)", "+61.12 kJ mol⁻¹ higher secondary basin; lower baseline kept"],
            ["R14 & R13 CO₂ escapes", "Softened below 50 cm⁻¹ floor", f"R14: {r14['dE_esc_minus_orig_kJ']:+.2f} kJ mol⁻¹ ({r14['esc_imag_cm1'][0]:.2f}i); R13: {r13['dE_esc_minus_orig_kJ']:+.2f} kJ mol⁻¹ ({r13['esc_imag_cm1'][0]:.2f}i)"],
            ["Cr₂O₃ AFM vs FM E_tot", "Identical 500 eV, U=3.5, D3(BJ)", f"E_AFM − E_FM = +{r47_mag['host']['E_AFM_minus_FM_eV']:.2f} to +{r47_mag['co2']['E_AFM_minus_FM_eV']:.2f} eV (+41 to +68 kJ mol⁻¹)"],
            ["Cr₂O₃ AFM layer PDOS", "4-Cr-layer Cr₁₂O₁₈ slab", "Host bottom Cr metallic (1.4–3.0 eV⁻¹); CO₂-bound gapped (0.00 eV⁻¹)"],
            ["Vacuum (+6 Å) & LREAL", "Max ΔΔE shift", "2.38 kJ mol⁻¹ (vacuum) | 0.18 kJ mol⁻¹ (LREAL = False)"],
            ["R29 cutoff & k-mesh", "600 eV & denser k-mesh ΔΔE", "+0.15 kJ mol⁻¹ (600 eV) | +0.20 kJ mol⁻¹ (k-mesh)"],
        ],
        font_size=8.6,
    )

    add_booktabs_table(
        doc,
        "Table 8. Uniform AFM-initialized thermochemistry (U_eff = 3.50 eV) and AFM–FM offsets for all four α-Cr₂O₃(0001) interfaces (identical to Table 4)",
        ["ID", "Modifier", "CO₂ ΔG (AFM)", "H₂O ΔG (AFM)", "ΔΔG AFM (FM)", "E_AFM − E_FM (host/CO₂, eV)", "Pos."],
        [
            ["R36", "Sarcosine", f"{REV50.loc[36, 'dG_CO2']:.2f}", f"{REV50.loc[36, 'dG_H2O']:.2f}",
             f"{REV50.loc[36, 'ddG_DAC']:.2f} (−23.22)",
             f"+{r36_mag['host']['E_AFM_minus_FM_eV']:.3f} / +{r36_mag['co2']['E_AFM_minus_FM_eV']:.3f}", "6th"],
            ["R48", "Dopamine", f"{REV50.loc[48, 'dG_CO2']:.2f}", f"{REV50.loc[48, 'dG_H2O']:.2f}",
             f"{REV50.loc[48, 'ddG_DAC']:.2f} (−25.13)",
             f"+{r48_mag['host']['E_AFM_minus_FM_eV']:.3f} / +{r48_mag['co2']['E_AFM_minus_FM_eV']:.3f}", "7th"],
            ["R47", "EDA", f"{REV50.loc[47, 'dG_CO2']:.2f}", f"{REV50.loc[47, 'dG_H2O']:.2f}",
             f"{REV50.loc[47, 'ddG_DAC']:.2f} (−42.36)",
             f"+{r47_mag['host']['E_AFM_minus_FM_eV']:.3f} / +{r47_mag['co2']['E_AFM_minus_FM_eV']:.3f}", "9th"],
            ["R46", "MDEA", f"{REV50.loc[46, 'dG_CO2']:.2f}", f"{REV50.loc[46, 'dG_H2O']:.2f}",
             f"{REV50.loc[46, 'ddG_DAC']:.2f} (+8.99*)", "U = 3.5 vs U = 0*", "12th"],
        ],
        note=f"*R46 initial baseline used U = 0 eV and FM (+8.99 kJ mol⁻¹). R47 AFM host converges to M_tot = {mag_hosts['R47']:+.3f} μ_B (Cr4 = −2.00 μ_B) vs {mag_hosts['R36']:+.3f}/{mag_hosts['R48']:+.3f} μ_B in R36/R48; bottom 15/30 slab atoms fixed. All four Cr₂O₃ entries lie outside the Top-5.",
        font_size=8.4,
    )

    add_booktabs_table(
        doc,
        "Table S1. Pinned uMLIP software packages, model checkpoints, and task heads",
        ["Model Family", "Package / Interface", "Exact Checkpoint / Head Identifier", "Dispersion Treatment"],
        [
            ["MACE-MH-1", "mace-torch", "MACE-MH-1 (matpes_r2scan head; omat/omol checked)", "Native r²SCAN (no extra D3)"],
            ["SevenNet", "sevenn (SevenNetCalculator)", "7net-omni-i12 (modal = 'odac23')", "Native ODAC23-trained"],
            ["Orb-v3", "orb_models (ORBCalculator)", "orb_v3_conservative_inf_omat (float32-highest)", "+D3(BJ) on CO₂; bare on H₂O"],
            ["UMA", "fairchem.core (FAIRChemCalculator)", "uma-s-1p2p1 (task_name = 'omat' / 'omol')", "+D3(BJ) on ΔΔE head"],
        ],
        font_size=8.4,
    )

    add_booktabs_table(
        doc,
        "Table S2. Periodic slab dimensions, fixed bottom atoms, vacuum gaps, and DFT k-point meshes across all 20 oxide surfaces",
        ["Slab Surface", "n (DFT)", "Cell a × b × c (Å)", "Slab Atoms", "Fixed", "Vacuum (Å)", "DFT k-mesh"],
        [
            [
                s["short_name"],
                str(s["n_in_top50"]),
                f"{s['a_A']:.2f} × {s['b_A']:.2f} × {s['c_A']:.2f}",
                str(s["n_slab_atoms"]),
                str(s["n_fixed_atoms"]),
                f"{s['vacuum_A']:.2f}",
                s["kpts"],
            ]
            for s in slabs20["slabs"]
        ],
        note="Vacuum gap equals c minus the mean non-modifier slab z-span across each slab family; 19/20 slabs enter the 50-case DFT cohort (Al₂O₃-a(0001)-OH had 0 candidates promoted to DFT). Bottom layers listed under Fixed were constrained via Selective dynamics.",
        font_size=7.7,
    )

    clf_order = [
        ("Selection consensus", "Selection consensus"),
        ("3-model mean", "3-model mean"),
        ("MACE r2SCAN", "MACE-MH-1 r²SCAN"),
        ("SevenNet ODAC23", "SevenNet-Omni-i12"),
        ("Orb-v3", "Orb-v3 + D3(BJ)"),
        ("UMA OMat24", "UMA-S-1.2.1 OMat24"),
    ]
    clf_rows = []
    for subset_lbl, cdict in [("n = 50 (all)", clf50), ("n = 48 (clean)", clf48)]:
        for key, lbl in clf_order:
            r = cdict[key]
            clf_rows.append([
                subset_lbl, lbl, str(r["TP"]), str(r["FP"]), str(r["TN"]), str(r["FN"]),
                f"{r['precision']:.3f}", f"{r['recall']:.3f}", f"{r['fpr']:.3f}", f"{r['fnr']:.3f}",
                f"{r['dac_hits_recovered']}/16",
            ])
    add_booktabs_table(
        doc,
        "Table S3. Binary selectivity classification metrics (ΔΔE_ML < 0 vs ΔΔE_DFT < 0) across uniform-AFM DFT cohorts",
        ["Cohort", "Model", "TP", "FP", "TN", "FN", "Prec.", "Rec.", "FPR", "FNR", "Sorbents"],
        clf_rows,
        note="Positive DFT class: ΔΔE_DFT < 0 (25/50 in all; 23/48 in clean subset excluding R20 and R37). Sorbents column lists how many of the 16 equilibrium CO₂-selective sorbents have ΔΔE_ML < 0.",
        font_size=7.4,
    )

    s4_rows = []
    for rk, row in REV50.iterrows():
        tag = "*" if rk in (36, 46, 47, 48) else ("†" if rk == 49 else ("‡" if rk == 23 else ""))
        s4_rows.append([
            f"R{rk:02d}{tag}", short_slab(row["System_ID"]),
            row["System_ID"].split("__")[1].split("_", 1)[1],
            row["co2_class"].replace("carbonate/bicarbonate", "carb./bicarb."),
            f"{row['dE_CO2_Stage4_kJ']:.1f}", f"{row['dG_CO2']:.1f}", f"{row['ddG_DAC']:+.1f}",
        ])
    add_booktabs_table(
        doc,
        "Table S4. Complete 50-interface DFT cohort (R01–R50; * AFM Cr₂O₃, † escaped R49 CO₂, ‡ escaped R23 H₂O)",
        ["ID", "Oxide", "Modifier", "Motif", "CO₂ ΔE", "CO₂ ΔG", "ΔΔG"],
        s4_rows,
        note="Energies in kJ mol⁻¹ at 298.15 K, 400 ppm CO₂, 50% RH, ν_min = 50 cm⁻¹.",
        font_size=7.4,
    )

    def fmt_im(arr):
        return "—" if not arr else ", ".join(f"{v:.1f}i" for v in arr)
    s5_rows = [
        [
            r["Rank"], short_slab(r["System_ID"]),
            f"{r['dG_CO2_kJ']:+.1f} / {r['ddG_kJ']:+.1f}",
            fmt_im(r["host_imag_cm1"]), fmt_im(r["co2_imag_cm1"]), fmt_im(r["h2o_imag_cm1"]),
            r["status"],
        ]
        for r in im18
    ]
    add_booktabs_table(
        doc,
        "Table S5. State-resolved inventory of all 18 baseline DFT triplets carrying imaginary vibrational modes (cm⁻¹)",
        ["ID", "Oxide", "CO₂ ΔG / ΔΔG", "Host imag", "CO₂ imag", "H₂O imag", "Resolution Status"],
        s5_rows,
        note="Imaginary modes are omitted from RRHO partition functions. Among the 13 non-selective interfaces, 8 carry CO₂-state imaginary modes (all with ΔΔG ≥ +4.51 kJ mol⁻¹). Near-threshold R31 (ΔΔG = +7.27 kJ mol⁻¹) has zero imaginary modes.",
        font_size=7.1,
    )

    # ==========================================================
    # LIST OF FIGURES (Scheme 1, Figures 1–7, and Figures S1–S3)
    # ==========================================================
    add_heading(doc, "List of Figures", 1, page_break_before=True)
    fig_layout_log = []

    add_figure_page(
        doc, FIG_DIR / "Scheme_1_workflow.png", "Scheme 1.",
        "Six-stage multi-fidelity uMLIP-to-DFT screening and validation workflow. Stage 1 screens 1,000 oxide–modifier interfaces across 20 slabs and 50 surface states with MACE r²SCAN; Stage 2 filters 884 H₂O-evaluated and 409 four-model cross-scored candidates (MACE-MH-1, SevenNet-Omni-i12, Orb-v3, UMA-S-1.2.1) to 47 strict and 59 widened eligible interfaces; Stage 3 advances 50 diversity-capped interfaces (t-ZrO₂ right-censored at the 6/6 cap) to PBE-D3(BJ)+U periodic DFT (500 eV, 150 slab and 2 gas calculations); Stage 4 evaluates site-matched local partial Hessians (ν_min = 50 cm⁻¹) and resolves imaginary modes for Top-5 leads R23 and R49; Stage 5 performs uniform AFM α-Cr₂O₃(0001) checks, bare ZnO/ZrO₂ and modifier-anchoring controls (E_bind), and LOBSTER 6.0.0 COOP/ICOHP projections (spilling ≤ 1.74%); Stage 6 identifies 16 equilibrium CO₂-selective sorbents at 298.15 K, 400 ppm CO₂, and 50% RH, led by five non-magnetic zero-imaginary-mode minima (R29, R49, R23, R50, R12).",
        max_width_in=6.25, start_new_page=False, first_on_heading_page=True, layout_log=fig_layout_log,
    )
    add_figure_page(
        doc, FIG_DIR / "Fig_1_screening_landscape.png", "Figure 1.",
        "Combinatorial screening landscape, modifier selectivity shifts, and consensus selection window across 1,000 interfaces. (a) Stage-1 MACE r²SCAN CO₂ electronic binding energy (ΔE) distribution for the full library (1,000 interfaces, shaded purple) overlaid with the 50 DFT-promoted candidates (blue outline). (b) Stage-1 MACE r²SCAN H₂O ΔE distribution across the 884 interfaces passing initial placement/integrity checks (shaded teal) compared with the 50 DFT-promoted candidates (orange outline). (c) Four-stage alluvial flow tracing all 1,000 interfaces from the five 200-interface oxide families through initial MACE binding channels (337 terrace carbonate, 262 covalent carbamate, 385 physisorbed, 16 other), four-model cross-scoring (409 scored vs 591 not cross-scored), and uniform-AFM DFT outcomes (16 CO₂-selective sorbents, 34 non-selective DFT systems, 950 MLIP-only). (d) MACE r²SCAN modifier-induced selectivity shift ΔΔE(mod) − ΔΔE(F01) across 20 oxide slabs and 49 modifiers (F02–F50); negative blue cells indicate improved CO₂ selectivity relative to the bare F01 slab, blank columns (such as F19, F42, and F47) indicate interfaces omitted prior to H₂O scoring, and yellow stars denote the 16 DFT-verified selective sorbents. (e) Four-model consensus CO₂ ΔE versus ΔΔE across the 409 cross-scored interfaces, showing excluded points (gray, 350), strict selection bounds (blue dots and dotted box, 47), and widened bounds (orange diamonds and dashed box, +12); 50 of these 59 eligible candidates were evaluated by periodic DFT (listed in Table S4).",
        max_width_in=6.15, start_new_page=True, layout_log=fig_layout_log,
    )
    add_figure_page(
        doc, FIG_DIR / "Fig_2_mlip_errors.png", "Figure 2.",
        "uMLIP error structure and DFT structural-rearrangement outliers against uniform-AFM PBE-D3(BJ)+U targets (n = 50). (a) Selection-consensus versus DFT ΔΔE parity with ±15 kJ mol⁻¹ shaded band; red diamonds mark DFT-rearrangement/spin outliers R07 (dissociative H₂O on Fe₂O₃), R20 (host proton rearrangement on CeO₂(111)–OH), and R37 (U = 0 NiO). (b) Separated maximum absolute errors (MaxAE) across CO₂ ΔE, H₂O ΔE, and ΔΔE for all six estimators, all peaking on R07. (c) Selection-consensus CO₂ residual (ML − DFT) versus DFT CO₂ ΔE showing the all-50 OLS slope (−0.50, solid red) and the attenuated slope excluding R20 (−0.29, dashed teal; Theil–Sen −0.28), alongside R20 (−127 kJ mol⁻¹) and AFM R47 (+26 kJ mol⁻¹). (d) Joint MAE progression across all 50 systems, the clean protocol subset (n = 48 excluding R20/R37), and n = 47 (further excluding dissociative R07). (e) Metallic 3D ball-and-stick comparisons between MLIP-relaxed inputs and VASP-relaxed products for R07 H₂O (O–H dissociation onto Fe₂O₃) and R20 host (proton H28 hopping from O7 to O13). (f) Per-system CO₂ absolute errors grouped by oxide family (individual blue points), showing family means (red horizontal bars) and non-negative 2,000-resample bootstrap 95% confidence intervals (red vertical bars plotted when n ≥ 3).",
        max_width_in=6.05, start_new_page=True, layout_log=fig_layout_log,
    )
    add_figure_page(
        doc, FIG_DIR / "Fig_3_benchmark_ranking.png", "Figure 3.",
        "Uniform-AFM uMLIP benchmarking, classification ranking, and uncertainty calibration (n = 50). (a) Target-resolved MAEs (CO₂ ΔE, H₂O ΔE, ΔΔE) across all six estimators with 10,000-resample bootstrap 95% confidence intervals. (b) Precision–Recall step curves and Average Precision (AP) for identifying ΔΔE_DFT < 0 (positive class prevalence 25/50 = 0.500, horizontal dotted line; UMA +D3(BJ) gives AP = 0.873 vs 0.739 without D3). (c) Paired 10,000-resample bootstrap 95% confidence intervals for Selection consensus minus retrospective 3-model mean with separated units: ΔMAE (kJ mol⁻¹, top) and dimensionless ΔAP (bottom), where positive ΔMAE and negative ΔAP favor the 3-model mean. (d) Both |CO₂ error| (top, showing R20 = 127 kJ mol⁻¹) and |ΔΔE error| (bottom, showing R07 = 154 kJ mol⁻¹ and R20 = 6 kJ mol⁻¹) versus four-model CO₂ spread σ, confirming uncalibrated failure detection.",
        max_width_in=6.15, start_new_page=True, layout_log=fig_layout_log,
    )
    add_figure_page(
        doc, FIG_DIR / "Fig_4_dft_energetics.png", "Figure 4.",
        "DFT direct air capture thermochemistry at 298.15 K, 400 ppm CO₂, and 50% RH (site-matched partial Hessians, ν_min = 50 cm⁻¹). (a) CO₂ ΔG versus H₂O ΔG across all 50 interfaces; the shaded upper-left wedge marks equilibrium CO₂ selectivity (ΔG(CO₂) < 0 and ΔΔG = ΔG(CO₂) − ΔG(H₂O) < 0), containing 16 selective sorbents (blue dots; Top-5 leads starred gold) and 34 non-selective systems (gray). (b) Ranked ΔΔG for all 16 selective sorbents (blue Top-5, red AFM Cr₂O₃*, teal remaining selective sorbents). (c) ΔΔG box-and-strip distributions across the clean protocol cohort (n = 48) grouped by CO₂ binding motif, showing median, interquartile range, whiskers, and all individual interfaces (orange dots). (d) Individual ΔΔG values resolved by chemical modifier class (n = 48); black vertical bars indicate medians only for classes with n ≥ 3 (* marks single-member classes). (e) Signed thermodynamic energy decomposition (ΔE_elec, ΔZPE, ΔH_therm, −TΔS, and total ΔG_ads) for lead R29 (ZnO/DBN), highlighting how gas-phase entropy loss offsets ~60% of electronic binding.",
        max_width_in=6.15, start_new_page=True, layout_log=fig_layout_log,
    )
    add_figure_page(
        doc, FIG_DIR / "Fig_5_top5_structures_thermo.png", "Figure 5.",
        "Atomic geometries, branched competitive adsorption free-energy levels, equilibrium temperature sweeps, and bare-oxide ΔG controls for the five non-magnetic zero-imaginary-mode leading sorbents. (a) Uncropped metallic 3D ball-and-stick views of CO₂-bound R29 (ZnO/DBN), R49 (t-ZrO₂/MEA), R23 (ZnO/piperazine), R50 (t-ZrO₂/DETA), and R12 (t-ZrO₂/EDA) with the shared atomic color key, showing surface carbonate/monodentate-like CO₂ binding and shortest CO₂···modifier distances (dashed orange lines, 2.35–4.36 Å). (b) Branched competitive adsorption free-energy levels comparing equilibrium H₂O* (left) and CO₂* (right) states relative to the shared * + gases reference (center, 0 kJ mol⁻¹) at 298.15 K, 400 ppm CO₂, and 50% RH (legend values report ΔΔG = ΔG(CO₂) − ΔG(H₂O) in kJ mol⁻¹). (c) Equilibrium CO₂ ΔG temperature profiles at 400 ppm CO₂, yielding ΔG = 0 crossing temperatures of 418–487 K (vertical dotted line at 298.15 K). (d) Separate CO₂ ΔG (blue) and H₂O ΔG (orange) bars comparing bare ZnO(10−10) and bare t-ZrO₂(101) against the grafted leads, demonstrating that H₂O ΔG stays nearly invariant on both supports (−10.44 → −10.90/−12.56 kJ mol⁻¹ on ZnO; −2.79 → −2.56/−3.94 kJ mol⁻¹ on t-ZrO₂) while CO₂ ΔG deepens selectively by 16–30 kJ mol⁻¹.",
        max_width_in=6.00, start_new_page=True, layout_log=fig_layout_log,
    )
    add_figure_page(
        doc, FIG_DIR / "Fig_6_lobster_coop.png", "Figure 6.",
        "Electronic structure, Henkelman Bader charge redistribution, and LOBSTER 6.0.0 chemical bonding analysis of the top two distinct oxide chemistries and full Top-5 ICOHP comparison (spilling 0.98%–1.74%, spin-summed per bond). (a) R29 (ZnO(10−10)/DBN) and (b) R49 (t-ZrO₂(101)/MEA), each showing left-to-right: closed-shell (non-magnetic) atom-projected PDOS comparing clean O_surf 2p (dashed gray), CO₂-bound O_surf 2p (solid blue), and CO₂ 2p (solid orange, ×0.5); 10–90% occupied (−10 to 0 eV) PDOS weight bands with black median ticks for O_surf 2p and active metal d states (Zn 3d / Zr 4d), normalized vertical CO₂ 2p trace, local 3D adsorption geometry (top inset), and Henkelman Bader electron-count shifts Δn_e = n_e(CO₂*) − n_e(host/gas) from ACF.dat (bottom inset; cyan = electron gain, gold = electron loss; q(CO₂) = −0.21 e in R29 and −0.25 e in R49); and spin-summed LOBSTER pCOOP curves comparing C–O_surf (solid red), M–O_ads (solid blue), and H₂O surface interactions (dashed green), with the integrated occupied (−10 to 0 eV) C–O_surf antibonding ICOOP noted at bottom-left (−0.14 in R29; −0.10 in R49). Note that R49 pCOOP uses the zero-imaginary-mode escaped geometry whereas R49 PDOS/Bader derives from the isoenergetic (+0.08 kJ mol⁻¹, 0.020 Å MIC-RMSD) baseline wavefunction. (c) Internal CO₂ C–O bond weakening (−ICOHP for C–O_ads1 and C–O_ads2) relative to gas-phase CO₂ (18.36 eV, dashed red line) alongside newly formed C–O_surf bonds (~10.3–10.4 eV) across all Top-5 leads. (d) Formed CO₂ surface-channel Σ|ICOHP| (light blue), net CO₂ covalent balance Δ|ICOHP| (+2.7 to +5.5 eV, dark blue), and gross H₂O surface-channel |ICOHP| (2.0–3.0 eV, gray; gas-phase H₂O not projected).",
        max_width_in=5.85, start_new_page=True, layout_log=fig_layout_log,
    )
    add_figure_page(
        doc, FIG_DIR / "Fig_7_sensitivity_afm.png", "Figure 7.",
        "Thermochemical sensitivity checks and α-Cr₂O₃(0001) spin-state diagnostics. (a) Selectivity rank stability heatmap across harmonic frequency floors ν_min = 25, 50, 75, and 100 cm⁻¹ for all 16 CO₂-selective sorbents (* indicates uniform AFM Cr₂O₃), demonstrating exact rank invariance of the Top-5 leads. (b) Rank trajectories across shared host Hessian subspace size k = 1, 2, and ≤3 for the 12 non-Cr₂O₃ selective sorbents (using post-escape R49; ΔΔG spreads across k in parentheses in kJ mol⁻¹). (c) Spin-resolved Cr 3d PDOS of R47 comparing FM CO₂-bound (red), AFM clean host (orange; exhibiting metallic bottom-layer states at E_F), and AFM CO₂-bound (blue; opening a gap with DOS(E_F) = 0.00 eV⁻¹; dashed negative curves show spin-down states). (d) Atom-resolved local Cr magnetic moments (Cr1–Cr12) contrasting FM (~+2.8 to +3.4 μ_B) and 6-up/6-down layer-alternating AFM ordering.",
        max_width_in=6.20, start_new_page=True, layout_log=fig_layout_log,
    )
    add_figure_page(
        doc, FIG_DIR / "Fig_S1_vib_diagnostics.png", "Figure S1.",
        "Vibrational thermochemistry and saddle-resolution diagnostics across the 50 DFT triplets. (a) Parity plot of initial baseline versus final site-matched ΔΔG (unchanged blue circles, 44; saddle escapes R23 [−49.48 → −26.63 kJ mol⁻¹] and R49 [−26.39 → −29.58 kJ mol⁻¹], orange diamonds; uniform AFM Cr₂O₃ updates incl. R47 [−42.36 → −14.98] and R46 [+8.99 → −12.01], red squares). (b) Distribution of ΔΔG shifts relative to ν_min = 50 cm⁻¹ when varying the harmonic frequency floor to 25, 75, and 100 cm⁻¹ (box = IQR, orange line = median, circles = individual systems). (c) Complete Hessian outcome accounting summing to Σ = 50 triplets: 32 clean initial 0-imaginary-mode minima, 2 selective sorbents escaped to 0 imaginary modes (R23, R49), 3 lower-ranked selective sorbents retaining baseline or sub-floor modes (R03, R13, R14), and 13 non-selective interfaces with residual modes (full inventory in Table S5). (d) Temperature–relative-humidity ΔΔG map for R29 (ZnO/DBN) computed using the Buck (1996) vapor-pressure correlation; gold star denotes the 298.15 K, 50% RH reference condition.",
        max_width_in=6.15, start_new_page=True, layout_log=fig_layout_log,
    )
    add_figure_page(
        doc, FIG_DIR / "Fig_S2_electronic_descriptors.png", "Figure S2.",
        "Electronic and geometric descriptors across the clean protocol-controlled DFT cohort (n = 48; red diamonds show excluded R20 and R37). (a) Bader net CO₂ charge q(CO₂) versus electronic CO₂ binding energy ΔE(CO₂), separating negatively charged carbamates (−0.48 to −0.32 e) from carbonates/bicarbonates (−0.29 to −0.12 e). (b) Adsorbed O–C–O bond angle ∠OCO versus mean C–O bond elongation Δd(C–O) relative to gas-phase CO₂ (1.177 Å; Spearman ρ = −0.95). (c) Spearman rank correlations ρ (n = 48) of q(CO₂), ∠OCO, occupied adsorbate p-band centroid ε_p, and Fermi-level shift ΔE_F against CO₂ ΔG (blue) and selectivity ΔΔG (orange); gray band marks unadjusted p ≥ 0.05 (|ρ| ≤ 0.285), and q(CO₂) vs ΔG (ρ = −0.30, unadjusted p = 0.039) is non-significant after Bonferroni correction (p_Bonf = 0.31 across 8 tests). (d) Full pairwise Spearman rank correlation matrix (n = 48) linking thermodynamic outputs and electronic/geometric descriptors.",
        max_width_in=6.15, start_new_page=True, layout_log=fig_layout_log,
    )
    add_figure_page(
        doc, FIG_DIR / "Fig_S3_pareto_and_cr2o3_layers.png", "Figure S3.",
        f"Regeneration–selectivity Pareto trade-off and layer-resolved α-Cr₂O₃(0001) electronic structure. (a) Two-objective trade-off between easier thermal regeneration (less negative CO₂ ΔG) and humidity selectivity (more negative ΔΔG) across all 16 CO₂-selective sorbents, highlighting the {n_pareto}-member non-dominated subset ({pareto_str}; blue circles and dashed line) versus {n_dom} dominated systems (gray). (b) Cr z-coordinate-resolved 3d DOS(E_F) and local band gaps across the four Cr layers of the Cr₁₂O₁₈ slab in R47 under uniform AFM ordering (U_eff = 3.50 eV), showing clean-host bottom-layer metallicity at fixed z = 8.50 Å (orange circles, 0.00 eV open orange triangle gap) alongside the 1.70–1.72 eV top-layer host gaps at z = 11.93–11.94 Å, whereas CO₂ adsorption drives DOS(E_F) to 0.00 eV⁻¹ (blue squares) and opens 0.51–1.46 eV gaps (teal filled triangles) across every Cr layer.",
        max_width_in=6.25, start_new_page=True, layout_log=fig_layout_log,
    )
    add_figure_page(
        doc, FIG_DIR / "Fig_S4_pdos_coop_r23_r50.png", "Figure S4.",
        "Companion electronic-structure and LOBSTER 6.0.0 pCOOP bonding analysis for (a) R23 (ZnO(10−10)/piperazine) and (b) R50 (t-ZrO₂(101)/DETA), presented identically to Figure 6a,b: closed-shell (non-magnetic) atom-projected PDOS (clean O_surf 2p dashed gray, CO₂-bound O_surf 2p solid blue, CO₂ 2p solid orange ×0.5); 10–90% occupied (−10 to 0 eV) PDOS weight bands with black median ticks (O_surf 2p median −1.82 → −4.81 eV in R23 and −1.56 → −3.14 eV in R50) alongside normalized CO₂ 2p trace, local 3D cluster (top inset), and Henkelman Bader Δn_e redistribution halos from ACF.dat (bottom inset; q(CO₂) = −0.20 e in R23 and −0.24 e in R50); and spin-summed LOBSTER pCOOP curves (C–O_surf solid red, M–O_ads solid blue, H₂O surface interactions dashed green; occupied C–O_surf antibonding ICOOP = −0.15 in R23 and −0.10 in R50).",
        max_width_in=6.15, start_new_page=True, layout_log=fig_layout_log,
    )

    try:
        doc.save(str(OUT_DL))
        dl_saved = OUT_DL
    except PermissionError:
        alt_dl = OUT_DL.with_name(OUT_DL.stem + "_clean.docx")
        doc.save(str(alt_dl))
        dl_saved = alt_dl
        print(f"WARNING: {OUT_DL} is locked (open in Word); saved updated copy to {alt_dl}")
    doc.save(str(OUT_REPO))

    # Strict self-audits: forbidden process/versioning language, fabricated tokens, and sequential callout order
    all_text = "\n".join(
        [p.text for p in doc.paragraphs]
        + [c.text for t in doc.tables for r in t.rows for c in r.cells]
    )
    all_lower = all_text.lower()
    forbidden = ["revised", "archived", "recorded", "audited", "prior fm", "updated afm", "still running", "internal provenance"]
    audit = {w: all_lower.count(w) for w in forbidden}
    fabricated = ["100x100", "ota 2018", "18.2 kj", "q_reg", "1.34 a", "127.8 deg", "placeholder"]
    fab_audit = {w: all_lower.count(w) for w in fabricated}

    # Check sequential first-mention order across prose prior to References
    prose_body = "\n".join(p.text for p in doc.paragraphs).split("References")[0]
    def first_order(pat):
        seen = []
        for m in re.finditer(pat, prose_body):
            v = m.group(1)
            if v not in seen:
                seen.append(v)
        return seen
    ord_t = first_order(r"\bTable\s+(\d+)\b")
    ord_ts = first_order(r"\bTable\s+(S\d+)\b")
    ord_f = first_order(r"\bFigures?\s+(\d+)")
    ord_fs = first_order(r"\bFigures?\s+(S\d+)")

    # Check reference citation monotonicity and coverage 1..34
    ref_seen = []
    for p in doc.paragraphs:
        if p.text.startswith("References"):
            break
        for r in p.runs:
            if r.font.superscript:
                for part in re.split(r"[,;\s]+", r.text.strip()):
                    if not part:
                        continue
                    if "–" in part or "-" in part:
                        a, b = re.split(r"[–-]", part)
                        for k in range(int(a), int(b) + 1):
                            if k not in ref_seen:
                                ref_seen.append(k)
                    else:
                        k = int(part)
                        if k not in ref_seen:
                            ref_seen.append(k)

    n_manual_breaks = len(doc._element.body.findall(f".//{{{qn('w:br').split('}')[0][1:]}}}br[@{{{qn('w:type').split('}')[0][1:]}}}type='page']"))
    print(f"Saved {dl_saved} and {OUT_REPO}")
    print(f"Process-language audit: {audit}")
    print(f"Non-fabrication audit: {fab_audit}")
    print(f"Manual page breaks (<w:br type=page>): {n_manual_breaks}")
    print("Figure page-fit log (label, width_in, img_h_in, cap_h_in, total_in):")
    for item in fig_layout_log:
        print(" ", item)
    print(f"Order -> Tables={ord_t} | SI_Tables={ord_ts} | Figs={ord_f} | SI_Figs={ord_fs} | Refs={ref_seen[:5]}..{ref_seen[-5:]} (n={len(ref_seen)})")
    print(f"Paragraphs: {len(doc.paragraphs)}, Tables: {len(doc.tables)}, InlineShapes: {len(doc.inline_shapes)}")
    assert n_manual_breaks == 0, f"Unexpected manual page breaks: {n_manual_breaks}"
    assert all(item[4] < 9.70 for item in fig_layout_log), f"Figure page height exceeded A4 usable space: {fig_layout_log}"
    assert all(v == 0 for v in audit.values()), f"Forbidden process language detected: {audit}"
    assert all(v == 0 for v in fab_audit.values()), f"Fabricated token detected: {fab_audit}"
    assert ord_t == [str(i) for i in range(1, 9)], f"Main table order off: {ord_t}"
    assert ord_ts == [f"S{i}" for i in range(1, 6)], f"SI table order off: {ord_ts}"
    assert ord_f == [str(i) for i in range(1, 8)], f"Main fig order off: {ord_f}"
    assert ord_fs == [f"S{i}" for i in range(1, 5)], f"SI fig order off: {ord_fs}"
    assert ref_seen == list(range(1, len(refs) + 1)), f"Citation order off: {ref_seen}"


if __name__ == "__main__":
    build_doc()
