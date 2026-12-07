"""Build streamlined Digital Discovery v9 Word manuscript matching DD-ART-11-2026-000930 proof style.
No Abstract or Introduction (to be added later); superscript numbered citations; booktabs tables at end;
List of Figures (17 cm x <=22 cm, 12/8/7 pt, no titles); Supporting Information; zero process language."""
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
    excl = HARD["exclusion_breakdown_941"]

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
    # 2. METHODOLOGY (No Abstract or Introduction — to be added later)
    # ==========================================================
    add_heading(doc, "2. Methodology", 1)

    add_heading(doc, "2.1. Combinatorial Library and Multi-uMLIP Screening", 2)
    add_rich_para(
        doc,
        "Table 1 and Scheme 1 summarize the five-stage multi-fidelity screening, electronic-structure verification, and chemical-bonding workflow. "
        "First, a combinatorial library of 1,000 oxide–modifier interfaces was assembled from 20 low-index oxide slab terminations "
        "(spanning Al₂O₃, CeO₂, α-Cr₂O₃, α-Fe₂O₃, MgO, NiO, SiO₂, SnO₂, TiO₂, ZnO, and t-ZrO₂, including hydroxylated and oxygen-vacancy surfaces) "
        "crossed with 50 surface states: bare reference surfaces (F01) and 49 amine, alkanolamine, amino acid, phosphonate, heterocycle, catechol, and cooperative-pair modifiers (F02–F50). "
        "Structure generation and geometry manipulation used the Atomic Simulation Environment (ASE).^{1} "
        "Before gas docking, each oxide slab underwent four-seed rattle conditioning and each grafted modifier underwent three-angle conformer settling (0°, 42°, 74°) with the MACE architecture^{2} in the multi-head MACE-MH-1 potential (matpes_r2scan head trained on MatPES r²SCAN data;^{3–5} hereafter MACE r²SCAN). "
        "CO₂ binding across all 1,000 interfaces was then sampled across three complementary initial channels—an explicit covalent carbamate/bicarbonate basin pre-settled with the molecular omol head, an intact modifier–oxide interfacial pocket, and a distal terrace site—while H₂O coadsorption was evaluated symmetrically across two basins (interfacial pocket vs distal terrace) for the 884 interfaces passing initial placement and energy checks, advancing the lowest-energy intact structures (116/1,000 omitted prior to H₂O scoring; 591/1,000 not advanced to four-model cross-scoring). "
        "To quantify inter-potential uncertainty across distinct universal machine-learning interatomic potential (uMLIP) architectures, 409 interfaces were cross-scored across four models (exact packages and checkpoints pinned in Table S1): "
        "MACE-MH-1 (matpes_r2scan),^{3–5} SevenNet-Omni-i12 (7net-omni-i12 with the ODAC23 direct-air-capture modal),^{6–8} Orb-v3 (orb_v3_conservative_inf_omat, augmented with D3(BJ) for CO₂),^{9} "
        "and UMA-S-1.2.1 (uma-s-1p2p1 trained on OMat24, with D3(BJ) on the selectivity head).^{10,11} "
        "Applying structural readiness filters (253 intact interfaces) and bounded consensus energy and spread windows yielded 47 strict candidates, widened to 59 eligible interfaces (CO₂ ΔE ∈ [−108, −32] kJ mol⁻¹, ΔΔE ≤ +22 kJ mol⁻¹, four-model CO₂ spread σ ≤ 35 kJ mol⁻¹). "
        "From these 59 eligible candidates, 50 interfaces (R01–R50) were advanced to periodic DFT using a composite ordering score with diversity caps of four per oxide family in pass 1 and six in pass 2 (t-ZrO₂ reached its 6/6 cap, leaving 9 eligible interfaces unevaluated by DFT; Scheme 1)."
    )

    add_heading(doc, "2.2. Periodic DFT and Uniform Spin Protocol", 2)
    add_rich_para(
        doc,
        "Periodic spin-polarized DFT calculations were executed in VASP 6.4.2^{12} using projector augmented-wave (PAW) potentials,^{13} the Perdew–Burke–Ernzerhof (PBE) exchange–correlation functional,^{14} "
        "and Grimme D3 dispersion with Becke–Johnson damping (D3(BJ)).^{15,16} "
        "All 150 slab relaxations (host, CO₂-bound, and H₂O-bound for R01–R50) and two isolated gas molecules (15 Å cubic boxes) used a 500 eV plane-wave cutoff, Gaussian smearing (σ = 0.05 eV), dipole correction along the surface normal (IDIPOL = 3),^{17} "
        f"Γ-centered 1×2×1 to 3×3×1 k-point meshes scaled to the lateral slab dimensions (Table S2 compiles all 20 surface geometries: lateral cells {slab_lat_min:.2f}–{slab_lat_max:.2f} Å, {slab_at_min}–{slab_at_max} slab atoms with bottom {slab_fix_min}–{slab_fix_max} atoms constrained, vacuum gaps {slab_vac_min:.2f}–{slab_vac_max:.2f} Å, and 19/20 slabs represented in the 50-case DFT set while Al₂O₃-a(0001)-OH had 0 candidates promoted), and a movable-atom force tolerance of 0.030 eV Å⁻¹. "
        "Electronic adsorption energies and competitive selectivity were defined as:"
    )
    add_equation(doc, "ΔE(X) = E(slab + X) − E(slab) − E(X_gas),   ΔΔE = ΔE(CO₂) − ΔE(H₂O)", 1)
    add_rich_para(
        doc,
        "Rotationally invariant Dudarev Hubbard U_eff corrections^{18,19} were applied to localized transition-metal and lanthanide d/f manifolds: 4.50 eV (Ce 4f), 3.50 eV (Cr 3d), 4.00 eV (reduced Ti 3d and Fe 3d), and 6.20 eV (Ni 3d). "
        "All four α-Cr₂O₃(0001) interfaces (R36, R46, R47, and R48) were evaluated under a uniform antiferromagnetic (AFM, 6-up/6-down layer-alternating) spin initialization^{20} at U_eff(Cr) = 3.50 eV on the 30-atom Cr-terminated four-Cr-layer slab (Cr₁₂O₁₈, Cr z-span 3.46–3.60 Å). "
        "Two systems in the 50-case cohort violated uniform reference criteria and were excluded from protocol-controlled statistics (n = 48): R20 (CeO₂(111)–OH/M–OH), which underwent a spontaneous host proton rearrangement during relaxation, and R37 (NiO(100)/2×MeNH₂), which was evaluated at U_eff(Ni) = 0 eV. "
        "Matched bare-oxide controls (host, CO₂, H₂O relaxations and Hessians) were computed with identical VASP settings for bare ZnO(10−10) and bare t-ZrO₂(101), alongside isolated gas-phase modifier relaxations (15 Å cubic boxes, 500 eV PBE-D3(BJ)) for the five leading modifiers to evaluate anchoring energies E_bind(mod) = E(slab + mod) − E(bare slab) − E(mod_gas)."
    )

    add_heading(doc, "2.3. Site-Matched Thermochemistry and Saddle-Escape Controls", 2)
    add_rich_para(
        doc,
        "Harmonic vibrational frequencies were computed by central finite differences (IBRION = 5, NFREE = 2, 0.015–0.020 Å displacements). "
        "Adsorption Gibbs free energies under representative direct air capture (DAC) conditions (T = 298.15 K, p(CO₂) = 4.0 × 10⁻⁴ bar [400 ppm], p(H₂O) = 0.015845 bar [50% RH])^{21} were evaluated via the rigid-rotor harmonic oscillator (RRHO) approximation using site-matched local partial Hessians projecting host and adsorbate states onto the same k shared host atoms plus the three adsorbate atoms, with low real frequencies floored at ν_min = 50 cm⁻¹ (following established low-frequency vibrational regularization protocols^{22,23} and tested across 25–100 cm⁻¹ and k = 1–3):"
    )
    add_equation(doc, "ΔG(X, T, p) = ΔE(X) + ΔZPE + ΔH_vib(T) − TΔS_vib(T) − Δμ_gas(T, p_X)", 2)
    add_equation(doc, "ΔΔG = ΔG(CO₂) − ΔG(H₂O)", 3)
    add_rich_para(
        doc,
        "Temperature–humidity sweeps evaluated water saturation vapor pressure using the Buck vapor-pressure correlation (1981 formulation with 1996 coefficients):^{24,25}"
    )
    add_equation(doc, "p_sat(T_C) = 6.1121 × 10⁻³ exp[(18.678 − T_C/234.5)(T_C / (257.14 + T_C))]  bar", 4)
    add_rich_para(
        doc,
        "Equilibrium DAC screening requires both favorable CO₂ uptake (ΔG(CO₂) < 0) and CO₂-over-H₂O selectivity (ΔΔG < 0). "
        "Across the initial 50 vibrational triplets (Figure S1c), 32 were zero-imaginary-mode minima and 18 exhibited imaginary modes (5 among the CO₂-selective sorbents: R23 H₂O [278.48i cm⁻¹], R49 CO₂ [44.05i cm⁻¹], R03 H₂O [70.19i cm⁻¹], R13 CO₂ [59.99i cm⁻¹], and R14 CO₂ [39.52i, 30.10i cm⁻¹]; plus 13 non-selective interfaces). "
        "All five saddle modes among the selective sorbents underwent eigenspace displacement (±0.15 Å along the imaginary eigenvector), conjugate-gradient relaxation, and fresh IBRION = 5 Hessian verification; the 13 non-selective interfaces were not re-relaxed because they fail the thermodynamic criteria."
    )

    add_heading(doc, "2.4. Statistical Benchmarking and LOBSTER Chemical Bonding", 2)
    add_rich_para(
        doc,
        "All uMLIP models were benchmarked on the uniform AFM DFT cohort (n = 50, n = 48 clean excluding R20/R37, and n = 47 excluding R20/R37/R07) using mean absolute error (MAE), maximum absolute error (MaxAE), binary confusion metrics at ΔΔE_ML < 0, and Precision–Recall Average Precision (AP, positive class ΔΔE_DFT < 0, 25/50 systems) implemented with scikit-learn^{26} and SciPy.^{27} "
        "Uncertainty intervals for model comparisons used paired nonparametric bootstrapping (10,000 resamples with replacement across n = 50),^{28} reporting paired differences uniformly as Selection consensus minus 3-model mean for both ΔMAE and ΔAP. "
        "Net atomic charges were partitioned via grid-based Henkelman Bader analysis,^{29,30} and occupied adsorbate p-band centroids (ε_p, −10 to 0 eV vs E_F) and Fermi-level shifts (ΔE_F) were extracted from static PBE+U wavefunctions. "
        "Crystal orbital overlap and Hamilton populations (pCOOP/pCOHP) were computed with LOBSTER 6.0.0^{31–33} using recommended PAW basis sets (useRecommendedBasisFunctions: C/N/O 2s2p, H 1s, Zn 3d4s, Zr 4s4p4d5s; NBANDS ≥ total local basis orbitals). "
        "Reported ICOHP(E_F) values are spin-summed per bond (negative = bonding) across gas-phase CO₂ (charge spilling 1.74%), all five CO₂-bound Top-5 interfaces (0.98%–1.05%), and all five H₂O-bound Top-5 interfaces (0.98%–1.05%). "
        "Gas-phase H₂O and isolated molecular carbonate species were not projected in LOBSTER; bonding comparisons are therefore interpreted strictly alongside the internal C–O weakening balance."
    )

    # ==========================================================
    # 3. RESULTS AND DISCUSSION
    # ==========================================================
    add_heading(doc, "3. Results and discussion", 1)

    add_heading(doc, "3.1. Screening Landscape and Uniform-AFM uMLIP Benchmarking", 2)
    add_rich_para(
        doc,
        "Figure 1 summarizes the screening flow from the 1,000-interface library to the 50-interface DFT cohort and 16 CO₂-selective sorbents under ambient DAC conditions. "
        "Initial MACE r²SCAN CO₂ (Figure 1a; 1,000 interfaces) and H₂O (Figure 1b; 884 evaluated interfaces) binding distributions span physisorbed to overbound chemisorbed states, while the 50 DFT-promoted interfaces cluster within the moderate-to-strong binding window. "
        "The four-stage alluvial flow (Figure 1c) traces all 1,000 interfaces from the five equal-size oxide family blocks (200 each) through their initial MACE r²SCAN binding channels (337 terrace carbonate, 262 covalent carbamate, 385 physisorbed, 16 other), four-model cross-scoring (409 scored vs 591 not cross-scored), and uniform-AFM DFT outcomes (16 selective sorbents, 34 non-selective DFT systems, 950 MLIP-only). "
        "Comparing each modifier against its corresponding bare F01 slab in MACE r²SCAN (Figure 1d) shows strongly support-dependent selectivity shifts: most modifiers improve ΔΔE on hydroxylated TiO₂ and CeO₂ surfaces while inducing mixed shifts on ZnO and t-ZrO₂; blank columns (notably F19 N-methylpiperazine [19/20], F47 TBD [17/20], and F42 imidazole [14/20]) mark interfaces omitted before Stage-1 H₂O evaluation (116/1,000 CO₂-only systems). "
        "Within the 409 four-model scored interfaces (Figure 1e), strict consensus criteria selected 47 candidates and widening added 12 (59 eligible total, from which 50 entered periodic DFT)."
    )
    add_rich_para(
        doc,
        f"Evaluating all six uMLIP estimators directly against the uniform AFM DFT targets (Table 2, Figure 2, and Figure 3) yields two key benchmarking findings. "
        f"First, the prospective four-model selection consensus (Joint MAE = {mods_bench['Selection consensus']['MAE_joint_n50']:.2f} kJ mol⁻¹, AP = {mods_bench['Selection consensus']['AP']:.3f} at n = 50) provides no accuracy or ranking advantage over MACE r²SCAN alone ({mods_bench['MACE r2SCAN']['MAE_joint_n50']:.2f} kJ mol⁻¹, AP = {mods_bench['MACE r2SCAN']['AP']:.3f}; Figure 3a,b). "
        f"The three-model mean excluding UMA ({mods_bench['3-model mean']['MAE_joint_n50']:.2f} kJ mol⁻¹, AP = {mods_bench['3-model mean']['AP']:.3f}) lowers joint error only retrospectively: paired bootstrap differences (Selection consensus minus 3-model mean) give ΔJoint MAE = {pd_ci['dMAE_joint']['mean_diff']:+.2f} kJ mol⁻¹ (95% CI [{pd_ci['dMAE_joint']['ci95'][0]:+.2f}, {pd_ci['dMAE_joint']['ci95'][1]:+.2f}]) and ΔAP = {pd_ci['dAP']['mean_diff']:+.3f} ([{pd_ci['dAP']['ci95'][0]:+.3f}, {pd_ci['dAP']['ci95'][1]:+.3f}]; Figure 3c). "
        f"Evaluated as a binary selectivity classifier (ΔΔE_ML < 0 vs ΔΔE_DFT < 0 at n = 50; Table 2 and Table S3), however, selection consensus achieves precision = {clf50['Selection consensus']['precision']:.3f}, recall = {clf50['Selection consensus']['recall']:.3f}, FPR = {clf50['Selection consensus']['fpr']:.3f}, and FNR = {clf50['Selection consensus']['fnr']:.3f} (TP = {clf50['Selection consensus']['TP']}, FP = {clf50['Selection consensus']['FP']}, TN = {clf50['Selection consensus']['TN']}, FN = {clf50['Selection consensus']['FN']}; recovering all 16/16 DFT-verified selective sorbents), substantially cutting false negatives compared with MACE r²SCAN alone (FNR = {clf50['MACE r2SCAN']['fnr']:.3f}, {clf50['MACE r2SCAN']['dac_hits_recovered']}/16 sorbents) while avoiding the high false-positive rate of Orb-v3 (FPR = {clf50['Orb-v3']['fpr']:.3f}); the exact same advantage holds across the clean n = 48 cohort (Table S3: selection consensus precision = {clf48['Selection consensus']['precision']:.3f}, recall = {clf48['Selection consensus']['recall']:.3f}, FPR = {clf48['Selection consensus']['fpr']:.3f}, FNR = {clf48['Selection consensus']['fnr']:.3f}, 16/16 sorbents vs MACE FNR = {clf48['MACE r2SCAN']['fnr']:.3f}). "
        f"Although a 10–14 kJ mol⁻¹ uMLIP MAE cannot resolve 2–4 kJ mol⁻¹ gaps among the top five leads—requiring DFT+RRHO for final ranking—it suffices for coarse enrichment across the 76 kJ mol⁻¹ CO₂ selection window, enabling a prospective 1,000 → 50 down-selection (20× compute reduction, 16/50 = 32% selective-sorbent yield). "
        f"This benchmark therefore constitutes a conditional validation of accuracy and selectivity within the funnel-selected candidate window: the {excl['excluded_total']} excluded interfaces predominantly violate basic thermodynamic or structural bounds ({excl['bare_refs']} bare references, {excl['omitted_before_h2o']} omitted before Stage-1 H₂O scoring, {excl['weak_co2_gt_m32']} weak/physisorbed CO₂ interfaces [> −32 kJ mol⁻¹] that remain uphill against the ~65–70 kJ mol⁻¹ 400 ppm entropy penalty, {excl['overbound_co2_lt_m108']} overbound interfaces [< −108 kJ mol⁻¹], {excl['strongly_h2o_selective_gt_p22']} strongly H₂O-selective systems [MACE ΔΔE > +22 kJ mol⁻¹], and {excl['remaining_readiness_or_4mlip_window']} filtered by readiness or four-model window/spread limits), while exhaustive DFT verification outside the energy window lay beyond the computational budget. "
        f"Moreover, inter-model spread σ is uncalibrated for physical failure detection (Figure 3d): the largest selectivity errors arise from DFT-only structural rearrangements—H₂O dissociation on Fe₂O₃ in R07 (ΔΔE error 154 kJ mol⁻¹, MaxAE across all models; Figure 2a,b,e) and host proton transfer on CeO₂ in R20 (CO₂ error {sl['r20_res_kJ']:.1f} kJ mol⁻¹; Figure 2c,e)—neither of which is flagged by extreme σ. "
        f"Removing R20 and R37 (n = 48 clean cohort) reduces selection-consensus Joint MAE from {mods_bench['Selection consensus']['MAE_joint_n50']:.2f} to {mods_bench['Selection consensus']['MAE_joint_n48']:.2f} kJ mol⁻¹, and further excluding dissociative R07 (n = 47) brings it to {mods_bench['Selection consensus']['MAE_joint_n47']:.2f} kJ mol⁻¹ (Figure 2d). "
        f"Second, CO₂ residuals exhibit a negative slope against DFT ΔE (all-50 OLS slope = {sl['ols_all50']:.2f}; Figure 2c). "
        f"While systematic potential-energy-surface softening has been documented across universal MLIPs,^{{34}} selecting DFT candidates inside a bounded MLIP energy window (Figure 1e) also truncates the predictor range and induces a regression-to-the-mean artifact; excluding the R20 proton-transfer outlier (+36.4, −126.9 kJ mol⁻¹) reduces the OLS slope to {sl['ols_excl_R20']:.2f} (robust Theil–Sen slope = {sl['theil_sen_all50']:.2f}), confirming that apparent compression here is substantially amplified by window selection and R20. "
        f"Under the uniform AFM protocol, the R47 CO₂ residual is +{sl['r47_afm_res_kJ']:.1f} kJ mol⁻¹ (DFT −132.42 vs ML −106.52 kJ mol⁻¹), smaller than R06 (+{sl['r06_res_kJ']:.1f}) and R48 (+{sl['r48_afm_res_kJ']:.1f} kJ mol⁻¹). Across oxide families (Figure 2f), per-system absolute errors and non-negative bootstrap CIs (n ≥ 3) are largest for redox-active Cr₂O₃ and CeO₂ (driven by R20) and smallest for closed-shell MgO, SiO₂, SnO₂, and Al₂O₃."
    )

    add_heading(doc, "3.2. Single-Site DAC Thermochemistry and Binding Motifs", 2)
    add_rich_para(
        doc,
        f"Across the clean protocol-controlled cohort (n = 48; Table 3 and Figure 4c), CO₂ binding motif dictates thermodynamic selectivity far more strongly than any scalar electronic descriptor: "
        f"oxide-bound carbonate/bicarbonate states (n = 19) are the only class with negative mean and median selectivity (mean {motifs['carbonate/bicarbonate']['mean_ddG']:+.2f}, median {motifs['carbonate/bicarbonate']['median_ddG']:+.2f} kJ mol⁻¹), "
        f"whereas direct amine carbamates (n = 23) are strongly H₂O-selective (mean {motifs['carbamate']['mean_ddG']:+.2f}, median {motifs['carbamate']['median_ddG']:+.2f} kJ mol⁻¹; excluding dissociative R07 changes the carbamate mean to {carb_r07['carbamate_mean_without_R07']:+.2f} and median to {carb_r07['carbamate_median_without_R07']:+.2f} kJ mol⁻¹), consistent with severe moisture competition noted for amine chemisorbents in humid air.^{{21}} "
        f"Bent/activated CO₂ (n = 4; median {motifs['bent/activated']['median_ddG']:+.2f}) and physisorbed CO₂ (n = 2; mean {motifs['physisorbed']['mean_ddG']:+.2f} kJ mol⁻¹) rarely overcome humidity competition. "
        f"Grouped by modifier class (Figure 4d), only multi-member classes (n ≥ 3) with negative medians are diamines (n = 4), alkanolamines (n = 3), and amino acids (n = 3); single-member classes (catechol, heterocycle, hydrate; n = 1 each) are plotted strictly as individual points without claiming class-level trends. "
        f"Applying the ambient DAC equilibrium criteria (ΔG(CO₂) < 0 and ΔΔG < 0 at 298.15 K, 400 ppm CO₂, and 50% RH) across all 50 DFT-evaluated interfaces (Table 4 and Figure 4a,b; full 50-interface dataset including oxide, modifier, motif, ΔE, ΔG, and ΔΔG tabulated in Table S4) yields 16 CO₂-selective sorbents. "
        f"As illustrated by the R29 thermodynamic waterfall (Figure 4e), gaseous translational/rotational entropy penalties (−TΔS = +68.9 kJ mol⁻¹ for CO₂ vs +52.4 kJ mol⁻¹ for H₂O) offset much of the electronic binding strength, so net selectivity requires electronic CO₂ binding to exceed H₂O by at least ~20 kJ mol⁻¹. "
        f"Electronic and geometric descriptor analysis across the clean n = 48 cohort (Figure S2) confirms clear charge separation between strongly negative amine carbamates (q(CO₂) = {q_caba.min():.2f} to {q_caba.max():.2f} e) and oxide carbonates/bicarbonates ({q_carb.min():.2f} to {q_carb.max():.2f} e; Figure S2a), coupled with a tight inverse relation between ∠OCO bending and C–O elongation Δd(C–O) (Spearman ρ = {angle_dco_rho:.2f}; Figure S2b). "
        f"Nevertheless, none of the scalar descriptors (q(CO₂), ∠OCO, ε_p, or ΔE_F) exhibit statistically significant rank correlation with CO₂ ΔG or selectivity ΔΔG (all |ρ| ≤ 0.284, p ≥ 0.050 across Figure S2c,d). "
        f"On the two-objective uptake-versus-selectivity map across the 16 selective sorbents (Figure S3a), {n_pareto} candidates ({pareto_str}) lie on the non-dominated Pareto frontier while {n_dom} are Pareto-dominated."
    )

    add_heading(doc, "3.3. Leading Interfaces, Support-Mediated Selectivity, and LOBSTER Bonding", 2)
    add_rich_para(
        doc,
        f"All five leading CO₂-selective sorbents are non-magnetic, zero-imaginary-mode minima forming oxide-surface carbonates or monodentate-like carbonates (Table 5, Figure 5): "
        f"R29 (ZnO(10−10)/DBN, ΔG(CO₂) = −43.43, ΔΔG = −32.53 kJ mol⁻¹), R49 (t-ZrO₂(101)/MEA, −32.14, −29.58 kJ mol⁻¹), R23 (ZnO(10−10)/piperazine, −39.19, −26.63 kJ mol⁻¹), "
        f"R50 (t-ZrO₂(101)/DETA, −28.21, −25.55 kJ mol⁻¹), and R12 (t-ZrO₂(101)/EDA, −26.84, −22.90 kJ mol⁻¹). "
        f"Notably, these five leads span only two independent oxide-support chemistries—ZnO(10−10) (two leads) and t-ZrO₂(101) (three leads)—and none bind CO₂ directly as a covalent amine carbamate; their branched competitive adsorption free-energy levels comparing H₂O* and CO₂* against the shared * + gases reference (Figure 5b) directly illustrate the −22.90 to −32.53 kJ mol⁻¹ thermodynamic preference for CO₂* over H₂O*. "
        f"Bare-oxide free-energy controls (Figure 5d, Table 5) clarify the distinct roles of the modifiers on each support. "
        f"Bare ZnO(10−10) is already CO₂-selective under ambient DAC conditions on its own (ΔG(CO₂) = {bare['bare_zno']['dG_CO2_kJ']:.2f}, ΔG(H₂O) = {bare['bare_zno']['dG_H2O_kJ']:.2f}, ΔΔG = {bare['bare_zno']['ddG_kJ']:.2f} kJ mol⁻¹, 0 imaginary modes); "
        f"grafting DBN (R29) or piperazine (R23) via strong N–Zn coordination ({nm['R29']['co2']['min_dist_A']:.2f} and {nm['R23']['co2']['min_dist_A']:.2f} Å) deepens selectivity by −19.77 and −13.87 kJ mol⁻¹, aided by weak CO₂···H–modifier contacts ({ct['R29']['min_co2_mod_dist_A']:.2f} Å in R29 and {ct['R23']['min_co2_mod_dist_A']:.2f} Å in R23; Figure 5a). "
        f"In contrast, bare t-ZrO₂(101) is slightly H₂O-selective and fails DAC screening (ΔG(CO₂) = {bare['bare_zro2']['dG_CO2_kJ']:.2f}, ΔG(H₂O) = {bare['bare_zro2']['dG_H2O_kJ']:.2f}, ΔΔG = {bare['bare_zro2']['ddG_kJ']:+.2f} kJ mol⁻¹, 0 imaginary modes). "
        f"Grafting MEA (O-anchored), DETA, or EDA onto t-ZrO₂(101) flips ΔΔG by −23.74 to −30.42 kJ mol⁻¹ into the selective regime despite CO₂ sitting {ct['R49']['min_co2_mod_dist_A']:.2f}–{ct['R12']['min_co2_mod_dist_A']:.2f} Å from the nearest modifier atom (Figure 5a). "
        f"On t-ZrO₂(101), modifier promotion is therefore indirect—operating through surface-dipole/electrostatic modulation and competitive blockage of strong Zr–H₂O sites rather than direct covalent CO₂–amine bonding. "
        f"Modifier anchoring energies relative to isolated gas-phase modifiers and bare slabs (Table 5) clarify grafting robustness across the five leads: DBN (R29: {anch['R29']['E_bind_mod_kJ']:.1f} kJ mol⁻¹) and piperazine (R23: {anch['R23']['E_bind_mod_kJ']:.1f} kJ mol⁻¹) anchor strongly on ZnO(10−10), DETA (R50: {anch['R50']['E_bind_mod_kJ']:.1f} kJ mol⁻¹) and EDA (R12: {anch['R12']['E_bind_mod_kJ']:.1f} kJ mol⁻¹) bind moderately on t-ZrO₂(101), whereas O-anchored MEA in R49 binds more weakly ({anch['R49']['E_bind_mod_kJ']:.1f} kJ mol⁻¹) and is therefore more susceptible to H₂O displacement or thermal leaching near its 440 K crossing. "
        f"As scope boundaries, neither expanded lateral supercells (beyond the {anch['R49']['cell_A'][0]:.2f} × {anch['R49']['cell_A'][1]:.2f} Å t-ZrO₂(101) and {anch['R29']['cell_A'][0]:.2f} × {anch['R29']['cell_A'][1]:.2f} Å ZnO(10−10) cells) nor simultaneous CO₂ + H₂O coadsorption were computed here. "
        f"Under Buck (1996) humidity-coupled heating at 400 ppm CO₂ (Figure 5c), equilibrium ΔG(CO₂) = 0 crossings span {ct['R12']['T_cross_400ppm_K']:.0f}–{ct['R29']['T_cross_400ppm_K']:.0f} K (R12 418, R50 424, R49 440, R23 468, R29 487 K)."
    )
    add_rich_para(
        doc,
        f"Atom-projected densities of states (PDOS), Bader electron redistribution, and LOBSTER 6.0.0 COOP/ICOHP projections (Table 6, Figure 6, and Figure S4) elucidate the electronic and covalent origin of carbonate stabilization relative to physisorbed/H-bonded H₂O. "
        f"Upon CO₂ attachment to surface lattice oxygen (O_surf), the occupied (−10 to 0 eV) O_surf 2p 10–90% weight window and median downshift substantially due to C–O_surf σ/π hybridization—from −1.86 to −4.76 eV in R29 (ZnO/DBN; Figure 6a) and from −1.53 to −2.80 eV in R49 (t-ZrO₂/MEA; Figure 6b), accompanied by Bader electron transfer onto adsorbed CO₂ (q(CO₂) = −0.21 e in R29 and −0.25 e in R49). "
        f"The same electronic signature holds across the companion leads R23 (ZnO/piperazine: O_surf 2p median −1.82 → −4.81 eV, q(CO₂) = −0.20 e; Figure S4a) and R50 (t-ZrO₂/DETA: −1.56 → −3.14 eV, q(CO₂) = −0.24 e; Figure S4b). "
        f"Relative to isolated gas-phase CO₂ (C–O = 1.177 Å; spin-summed ICOHP = −18.49 and −18.23 eV, sum 36.72 eV; ICOOP = 0.623/0.628), carbonate formation creates a strong covalent C–O_surf bond (−10.27 to −10.43 eV; ICOOP 0.286–0.322; sharp bonding COOP peaks between −8.5 and −5.5 eV in Figures 6a,b and S4) alongside one or two metal–O_ads bonds (bidentate Zn–O_ads in R29/R23; monodentate-like Zr–O_ads in R49/R50/R12, where O_ads2 sits 4.05–4.10 Å from Zr). "
        f"Because CO₂ rehybridization simultaneously weakens the two internal C–O bonds by 9.19–9.67 eV (from 36.72 down to 27.04–27.53 eV; Figure 6c), the raw sum of formed surface bonds (12.37–14.69 eV) cannot be equated directly with adsorption energy. "
        f"Evaluating the net |ICOHP| balance (formed surface channels minus internal C–O weakening; Figure 6d) yields positive net covalent gains of +{nb['R29']['co2_net_balance_eV']:.2f} to +{nb['R50']['co2_net_balance_eV']:.2f} eV across the five leads, compared with summed H₂O surface-channel |ICOHP| values (M–O_H2O plus O_surf···H) of {nb['R29']['h2o_surface_eV']:.2f}–{nb['R49']['h2o_surface_eV']:.2f} eV (consistent with the much weaker H₂O COOP peaks in Figures 6a,b and S4). "
        f"Because ICOHP is a covalent bond-order descriptor rather than a total energy and omits ionic/electrostatic contributions and intramolecular H₂O O–H shifts, this net covalent balance is interpreted as consistent with—rather than a direct energetic explanation of—the DFT selectivity."
    )

    add_heading(doc, "3.4. Hessian Stability, Cr₂O₃ Spin-State Sensitivity, and Numerical Controls", 2)
    add_rich_para(
        doc,
        f"Targeted validation controls quantify dynamical, magnetic, and numerical uncertainties (Table 7, Figure 7, and Figure S1). "
        f"Specifically, baseline-versus-final site-matched ΔΔG comparisons (Figure S1a) highlight the corrective shifts in R23 and R49, and varying the harmonic frequency floor across 25–100 cm⁻¹ relative to 50 cm⁻¹ induces median ΔΔG shifts near 0 kJ mol⁻¹ with bounded spread (≤3.5 kJ mol⁻¹ even at 100 cm⁻¹; Figure S1b). "
        f"For vibrational stability, escaping the large 278.48i cm⁻¹ saddle in R23 H₂O stabilized intact H-bonded water by −20.44 kJ mol⁻¹ (0/18 imaginary modes), shifting ΔΔG from −49.48 to −26.63 kJ mol⁻¹ (preventing an artificial #1 ranking caused by an under-relaxed initial H₂O geometry). "
        f"Escaping the 44.05i cm⁻¹ mode in R49 CO₂ eliminated all imaginary modes (18 real, min +63.58 cm⁻¹; ΔE = +0.08 kJ mol⁻¹) and tightened ΔΔG from −26.39 to −29.58 kJ mol⁻¹ (rank #2). "
        f"Among the three remaining lower-ranked selective sorbents with initial imaginary modes, R14 and R13 CO₂ escapes remained isoenergetic ({r14['dE_esc_minus_orig_kJ']:+.2f} and {r13['dE_esc_minus_orig_kJ']:+.2f} kJ mol⁻¹) and softened the modes below the 50 cm⁻¹ RRHO floor (R14: 39.52i/30.10i → {r14['esc_imag_cm1'][0]:.2f}i cm⁻¹; R13: 59.99i → {r13['esc_imag_cm1'][0]:.2f}i cm⁻¹), while R03 H₂O (+0.15 Å) converged to a 0-imaginary-mode secondary minimum sitting +{r03['dE_esc_minus_orig_kJ']:.2f} kJ mol⁻¹ higher in energy, so R03 retains its lower-energy baseline (full 50-triplet accounting summarized in Figure S1c). "
        f"Frequency-floor sweeps (25–100 cm⁻¹, Figure 7a) leave Top-5 ordering unchanged, temperature–humidity mapping for lead R29 via Buck (1996) confirms robust CO₂ selectivity from 273 to 360 K and 10% to 90% RH (ΔΔG ≈ −42 to −18 kJ mol⁻¹; Figure S1d), and varying shared host subspace size k = 1–3 (Figure 7b; noting that 43/50 host masks pull modifier H/N atoms into the subspace, whereas t-ZrO₂ leads sample only lattice oxygens) preserves Top-5 membership identically (R29 #1, R49 #2, R12 #5 across all k; R23 and R50 swap ranks 3 and 4 at k = 1 by 0.01 kJ mol⁻¹). "
        f"Plane-wave cutoff (600 eV, +0.15 kJ mol⁻¹), denser k-mesh (+0.20 kJ mol⁻¹), reciprocal-space projectors (LREAL = False, ≤0.18 kJ mol⁻¹), and +6 Å vacuum expansion (≤2.38 kJ mol⁻¹) confirm tight electronic convergence."
    )
    add_rich_para(
        doc,
        f"Spin-state verification on α-Cr₂O₃(0001) exposes a major finite-slab modeling limitation (Table 8, Figures 7c,d and S3b). "
        f"Under uniform AFM initialization (U_eff = 3.50 eV), all four Cr₂O₃ interfaces remain selective under DAC conditions but drop out of the Top-5: R36 (−19.46, 6th), R48 (−18.99, 7th), R47 (−14.98, 9th, vs −42.36 kJ mol⁻¹ under FM), and R46 (−12.01 kJ mol⁻¹, 12th). "
        f"However, on this asymmetric 4-Cr-layer Cr-terminated slab (Cr₁₂O₁₈), the converged AFM total energy sits +0.42 to +0.70 eV above the FM solution (R47: +0.420 eV host, +0.704 eV CO₂, +0.439 eV H₂O), and the clean AFM host exhibits metallic density of states at E_F (DOS_up(E_F) = {cr_mag['r47_afm_dos_at_ef']['host']['DOS_up_at_EF']:.2f} states eV⁻¹), unlike bulk insulating AFM α-Cr₂O₃.^{{20}} "
        f"Layer-resolved Cr 3d PDOS analysis (Figure S3b) shows that this metallicity originates primarily from undercoordinated bottom-surface Cr ions (z = 8.50 Å, DOS_d(E_F) = 1.43–3.04 eV⁻¹), whereas top amine-coordinated Cr ions (z = 11.94 Å) already open a 1.70–1.72 eV local gap; upon CO₂ adsorption, DOS_d(E_F) collapses to 0.000 eV⁻¹ across all 12 Cr ions (opening a 0.51–1.46 eV gap everywhere; Figure 7c). "
        f"Because alternative AFM patterns, thicker symmetric slabs, and U-dependence were not exhaustively sampled, neither thin-slab magnetic branch can be claimed as the definitive bulk-like ground state. "
        f"Crucially, none of the main conclusions or Top-5 leads rely on Cr₂O₃: all five top candidates are closed-shell, non-magnetic ZnO and t-ZrO₂ interfaces."
    )

    # ==========================================================
    # 4. CONCLUSIONS
    # ==========================================================
    add_heading(doc, "4. Conclusions", 1)
    add_rich_para(
        doc,
        f"Coupling multi-uMLIP screening across 1,000 functionalized oxide interfaces with 50 periodic PBE-D3(BJ)+U DFT triplets, site-matched harmonic thermochemistry, bare-oxide controls, saddle-escape verification, and LOBSTER 6.0.0 bonding analysis yields four concrete findings:\n"
        f"1. Realistic uMLIP ensemble value: On the uniform AFM DFT benchmark (n = 50), the prospective four-model consensus (Joint MAE = {mods_bench['Selection consensus']['MAE_joint_n50']:.2f} kJ mol⁻¹, AP = {mods_bench['Selection consensus']['AP']:.3f}) does not outperform MACE r²SCAN alone ({mods_bench['MACE r2SCAN']['MAE_joint_n50']:.2f} kJ mol⁻¹, AP = {mods_bench['MACE r2SCAN']['AP']:.3f}) on point-wise error, and the three-model mean ({mods_bench['3-model mean']['MAE_joint_n50']:.2f} kJ mol⁻¹, AP = {mods_bench['3-model mean']['AP']:.3f}) wins only retrospectively; however, at the ΔΔE_ML < 0 screening cutoff, selection consensus cuts FNR from {clf50['MACE r2SCAN']['fnr']:.3f} (MACE alone, 14/16 selective sorbents) to {clf50['Selection consensus']['fnr']:.3f} (16/16 sorbents, FPR = {clf50['Selection consensus']['fpr']:.3f}), enabling a prospective 20× DFT down-selection (1,000 → 50; conditional validation within the funnel-selected window, where the 941 excluded interfaces predominantly fail thermodynamic, selectivity, or structural readiness bounds). Inter-model spread σ is uncalibrated and does not flag DFT-only structural rearrangements (R07 water dissociation, R20 host proton transfer), while negative residual-vs-DFT slopes (−0.50 all 50; −0.29 excluding R20) reflect predictor-window selection bias.\n"
        f"2. Non-magnetic, zero-imaginary-mode Top-5 shortlist: Sixteen interfaces satisfy single-site ambient DAC criteria (400 ppm CO₂, 50% RH, 298.15 K). Vibrational saddle artifacts are fully eliminated for all five Top-5 leads (including escaped R23 and R49; residual sub-floor or baseline modes remain in three lower-ranked selective sorbents [R03, R13, R14] and 13 non-selective interfaces). All five top leads are non-magnetic and span two support chemistries—ZnO(10−10) (R29 −32.53, R23 −26.63 kJ mol⁻¹) and t-ZrO₂(101) (R49 −29.58, R50 −25.55, R12 −22.90 kJ mol⁻¹)—with 400 ppm equilibrium crossings of 418–487 K and complete independence from thin-slab Cr₂O₃ spin-state uncertainty.\n"
        f"3. Indirect oxide-carbonate mechanism and anchoring bounds: Oxide carbonate/bicarbonate motifs drive all selective leads (n = 19, median ΔΔG = −12.01 kJ mol⁻¹), whereas covalent amine carbamates perform poorly (n = 23, median +25.23 kJ mol⁻¹). Bare ZnO(10−10) is already selective (ΔΔG = −12.76 kJ mol⁻¹), whereas bare t-ZrO₂(101) is non-selective (+0.84 kJ mol⁻¹) and gains 23.7–30.4 kJ mol⁻¹ selectivity via indirect modifier stabilization across 3.85–4.36 Å CO₂–modifier separations. Converged modifier anchoring energies span −74.9 to −159.7 kJ mol⁻¹, highlighting stronger anchoring for ZnO/DBN (R29) and ZnO/piperazine (R23) than for t-ZrO₂/MEA (R49).\n"
        f"4. Covalent bonding consistency and process caveats: Accounting for 9.19–9.67 eV of internal CO₂ C–O weakening relative to gas CO₂ (36.72 eV), LOBSTER 6.0.0 yields net positive |ICOHP| gains of +2.70 to +5.50 eV for CO₂ versus 1.96–2.98 eV surface-channel |ICOHP| for H₂O, consistent with DFT selectivity. Realistic process viability still requires mixed CO₂ + H₂O coadsorption, expanded supercell tests, finite-loading kinetics, and hydrolytic cycling stability verification."
    )

    # ==========================================================
    # DATA AVAILABILITY STATEMENT
    # ==========================================================
    add_heading(doc, "Data availability", 1)
    add_rich_para(
        doc,
        "All screening tables, relaxed DFT structures, vibrational Hessians, PDOS/Bader outputs, gas-phase modifier anchoring runs, LOBSTER 6.0.0 bonding files, and standalone analysis, verification, and figure-generation scripts are publicly available at https://github.com/Tonoy77/co2-adsorption-data (Releases v1.0.0, v2.0.1, and v2.0.2; code under MIT License, data under CC-BY-4.0; persistent Zenodo archival DOI to be added upon deposit). "
        "Exact uMLIP package and checkpoint identifiers are pinned in Table S1 and the repository README."
    )

    # ==========================================================
    # REFERENCES (34 sequentially cited verified references, RSC / Digital Discovery style)
    # ==========================================================
    add_heading(doc, "References", 1)
    refs = [
        "(1) Hjorth Larsen, A.; Jørgen Mortensen, J.; Blomqvist, J.; Castelli, I. E.; Christensen, R.; Dułak, M.; Friis, J.; Groves, M. N.; Hammer, B.; Hargus, C.; et al. The Atomic Simulation Environment—A Python Library for Working with Atoms. J. Phys.: Condens. Matter 2017, 29, 273002. DOI: 10.1088/1361-648X/aa680e.",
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
        "(12) Kresse, G.; Furthmüller, J. Efficient Iterative Schemes for Ab Initio Total-Energy Calculations Using a Plane-Wave Basis Set. Phys. Rev. B 1996, 54, 11169–11186. DOI: 10.1103/PhysRevB.54.11169.",
        "(13) Blöchl, P. E. Projector Augmented-Wave Method. Phys. Rev. B 1994, 50, 17953–17979. DOI: 10.1103/PhysRevB.50.17953; Kresse, G.; Joubert, D. From Ultrasoft Pseudopotentials to the Projector Augmented-Wave Method. Phys. Rev. B 1999, 59, 1758–1775. DOI: 10.1103/PhysRevB.59.1758.",
        "(14) Perdew, J. P.; Burke, K.; Ernzerhof, M. Generalized Gradient Approximation Made Simple. Phys. Rev. Lett. 1996, 77, 3865–3868. DOI: 10.1103/PhysRevLett.77.3865.",
        "(15) Grimme, S.; Antony, J.; Ehrlich, S.; Krieg, H. A Consistent and Accurate Ab Initio Parametrization of Density Functional Dispersion Correction (DFT-D) for the 94 Elements H–Pu. J. Chem. Phys. 2010, 132, 154104. DOI: 10.1063/1.3382344.",
        "(16) Grimme, S.; Ehrlich, S.; Goerigk, L. Effect of the Damping Function in Dispersion Corrected Density Functional Theory. J. Comput. Chem. 2011, 32, 1456–1465. DOI: 10.1002/jcc.21759.",
        "(17) Neugebauer, J.; Scheffler, M. Adsorbate-Substrate and Adsorbate-Adsorbate Interactions of Na and K Adlayers on Al(111). Phys. Rev. B 1992, 46, 16067–16080. DOI: 10.1103/PhysRevB.46.16067.",
        "(18) Dudarev, S. L.; Botton, G. A.; Savrasov, S. Y.; Humphreys, C. J.; Sutton, A. P. Electron-Energy-Loss Spectra and the Structural Stability of Nickel Oxide: An LSDA+U Study. Phys. Rev. B 1998, 57, 1505–1509. DOI: 10.1103/PhysRevB.57.1505.",
        "(19) Wang, L.; Maxisch, T.; Ceder, G. Oxidation Energies of Transition Metal Oxides within the GGA+U Framework. Phys. Rev. B 2006, 73, 195107. DOI: 10.1103/PhysRevB.73.195107.",
        "(20) Rohrbach, A.; Hafner, J.; Kresse, G. Ab Initio Study of the (0001) Surfaces of Hematite and Chromia: Influence of Strong Electronic Correlations. Phys. Rev. B 2004, 70, 125426. DOI: 10.1103/PhysRevB.70.125426.",
        "(21) Sanz-Pérez, E. S.; Murdock, C. R.; Didas, S. A.; Jones, C. W. Direct Capture of CO₂ from Ambient Air. Chem. Rev. 2016, 116, 11840–11876. DOI: 10.1021/acs.chemrev.6b00173.",
        "(22) Ribeiro, R. F.; Marenich, A. V.; Cramer, C. J.; Truhlar, D. G. Use of Solution-Phase Vibrational Frequencies in Continuum Models for the Free Energy of Solvation. J. Phys. Chem. B 2011, 115, 14556–14562. DOI: 10.1021/jp205508z.",
        "(23) Grimme, S. Supramolecular Binding Thermodynamics by Dispersion-Corrected Density Functional Theory. Chem. Eur. J. 2012, 18, 9955–9964. DOI: 10.1002/chem.201200497.",
        "(24) Buck, A. L. New Equations for Computing Vapor Pressure and Enhancement Factor. J. Appl. Meteorol. 1981, 20, 1527–1532. DOI: 10.1175/1520-0450(1981)020<1527:NEFCVP>2.0.CO;2.",
        "(25) Buck Research Instruments L.L.C. Model CR-1A Hygrometer Operating Manual, Appendix 1 (1996 Updated Vapor-Pressure Equations); Boulder, CO, 1996.",
        "(26) Pedregosa, F.; Varoquaux, G.; Gramfort, A.; Michel, V.; Thirion, B.; Grisel, O.; et al. Scikit-Learn: Machine Learning in Python. J. Mach. Learn. Res. 2011, 12, 2825–2830.",
        "(27) Virtanen, P.; Gommers, R.; Oliphant, T. E.; Haberland, M.; Reddy, T.; Cournapeau, D.; et al. SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python. Nat. Methods 2020, 17, 261–272. DOI: 10.1038/s41592-019-0686-2.",
        "(28) Efron, B.; Tibshirani, R. J. An Introduction to the Bootstrap; Chapman & Hall/CRC: Boca Raton, FL, 1993.",
        "(29) Henkelman, G.; Arnaldsson, A.; Jónsson, H. A Fast and Robust Algorithm for Bader Decomposition of Charge Density. Comput. Mater. Sci. 2006, 36, 354–360. DOI: 10.1016/j.commatsci.2005.04.010.",
        "(30) Tang, W.; Sanville, E.; Henkelman, G. A Grid-Based Bader Analysis Algorithm without Lattice Bias. J. Phys.: Condens. Matter 2009, 21, 084204. DOI: 10.1088/0953-8984/21/8/084204.",
        "(31) Dronskowski, R.; Blöchl, P. E. Crystal Orbital Hamilton Populations (COHP): Energy-Resolved Visualization of Chemical Bonding in Solids Based on Density-Functional Calculations. J. Phys. Chem. 1993, 97, 8617–8624. DOI: 10.1021/j100135a014.",
        "(32) Maintz, S.; Deringer, V. L.; Tchougréeff, A. L.; Dronskowski, R. Analytic Projection from Plane-Wave and PAW Wavefunctions and Application to Chemical-Bonding Analysis in Solids. J. Comput. Chem. 2013, 34, 2557–2567. DOI: 10.1002/jcc.23424.",
        "(33) Maintz, S.; Deringer, V. L.; Tchougréeff, A. L.; Dronskowski, R. LOBSTER: A Tool to Extract Chemical Bonding from Plane-Wave Based DFT. J. Comput. Chem. 2016, 37, 1030–1035. DOI: 10.1002/jcc.24300; Nelson, R.; Ertural, C.; George, J.; Deringer, V. L.; Hautier, G.; Dronskowski, R. LOBSTER: Local Orbital Projections, Atomic Charges, and Chemical-Bonding Analysis from Projector-Augmented-Wave Wavefunctions. J. Comput. Chem. 2020, 41, 1931–1940. DOI: 10.1002/jcc.26353.",
        "(34) Deng, B.; Choi, Y.; Zhong, P.; Riebesell, J.; Anand, S.; Li, Z.; Jun, K.; Persson, K. A.; Ceder, G. Systematic Softening in Universal Machine Learning Interatomic Potentials. npj Comput. Mater. 2025, 11, 9. DOI: 10.1038/s41524-024-01500-6.",
    ]
    for rtxt in refs:
        add_rich_para(doc, rtxt, space_after=3, line_spacing=1.2, size=10.0)

    # ==========================================================
    # LIST OF TABLES (Main Tables 1–8 followed directly by Table S1–S4)
    # ==========================================================
    add_heading(doc, "List of Tables", 1, page_break_before=True)

    add_booktabs_table(
        doc,
        "Table 1. Multi-fidelity screening, DFT, thermochemistry, and bonding workflow",
        ["Stage", "Method / Protocol", "Output Scope"],
        [
            ["1. Library", "20 oxide slabs × 50 surface states (F01 bare + 49 modifiers)", "1,000 interfaces"],
            ["2. uMLIP screen", "MACE-MH-1 (r²SCAN), SevenNet-Omni-i12, Orb-v3, UMA-S-1.2.1", "884 H₂O; 409 4-MLIP; 59 eligible"],
            ["3. Periodic DFT", "VASP 6.4.2 PBE-D3(BJ)+U, 500 eV, IDIPOL = 3; uniform AFM Cr₂O₃", "50 triplets (150 slabs + 2 gas) + bare ZnO/ZrO₂"],
            ["4. RRHO vib.", "Site-matched local Hessians (ν_min = 50 cm⁻¹; k = 1–3); 5 saddle escapes", "32 clean + 2 escaped 0-imag (R23, R49); 16 selective"],
            ["5. Bonding & spin", "LOBSTER 6.0.0 (spill ≤1.74%); Henkelman Bader; layer PDOS", "Gas CO₂ + Top-5 CO₂ & H₂O; AFM Cr₂O₃ audit"],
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
        note="Clean protocol subset n = 48 excludes R20 (host proton rearrangement) and R37 (U = 0); n = 47 further excludes R07 (dissociative H₂O). Positive AP class: ΔΔE_DFT < 0 (25/50). Binary FPR and FNR use ΔΔE_ML < 0 vs ΔΔE_DFT < 0 at n = 50 (full TP/FP/TN/FN, precision, recall, n = 48, and CO₂-selective sorbent recovery in Table S3). Single sign convention (Selection consensus minus 3-model mean) for both ΔMAE and ΔAP.",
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
        "Table 6. LOBSTER 6.0.0 spin-summed per-bond ICOHP(E_F) (eV) and net |ICOHP| balance (spilling 0.98%–1.74%)",
        ["System", "Spill (%)", "C–O_surf", "C–O_ads 1 / 2", "Σ M–O_ads", "CO₂ Net Δ|ICOHP|", "H₂O Surf. Σ|ICOHP|"],
        [
            ["Gas CO₂", f"{lob['gas_co2']['spilling_pct']:.2f}", "—",
             f"{gas_co2[0]['ICOHP_eV']:.2f} / {gas_co2[1]['ICOHP_eV']:.2f}", "—", "0.00 (ref.)", "—"],
        ] + [
            [
                rk,
                f"{lob['co2_bound'][rk]['spilling_pct']:.2f} / {lob['h2o_bound'][rk]['spilling_pct']:.2f}",
                f"{lob['co2_bound'][rk]['C_Osurf']['ICOHP']:.2f}",
                f"{lob['co2_bound'][rk]['C_Oads_1']['ICOHP']:.2f} / {lob['co2_bound'][rk]['C_Oads_2']['ICOHP']:.2f}",
                f"{sum(m['ICOHP'] for m in lob['co2_bound'][rk]['M_Oads']):.2f}",
                f"+{nb[rk]['co2_net_balance_eV']:.2f}",
                f"{nb[rk]['h2o_surface_eV']:.2f}",
            ]
            for rk in ["R29", "R49", "R23", "R50", "R12"]
        ],
        note="Basis: useRecommendedBasisFunctions (C/N/O 2s2p, H 1s, Zn 3d4s, Zr 4s4p4d5s). CO₂ Net Δ|ICOHP| = (|C–O_surf| + Σ|M–O_ads|) − (36.72 − |C–O_ads1| − |C–O_ads2|). H₂O Surf. = |M–O_H2O| + |O_surf···H|. Gas-phase H₂O and molecular carbonate were not projected.",
        font_size=8.4,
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
        "Table 8. Uniform AFM-initialized thermochemistry (U_eff = 3.50 eV) and AFM–FM offsets for all four α-Cr₂O₃(0001) interfaces",
        ["ID", "Modifier", "CO₂ ΔG (AFM)", "H₂O ΔG (AFM)", "ΔΔG AFM (FM)", "E_AFM − E_FM (host/CO₂, eV)", "Pos."],
        [
            ["R36", "Sarcosine", "−19.78", "−0.32", "−19.46 (−23.22)", f"+{r36_mag['host']['E_AFM_minus_FM_eV']:.3f} / +{r36_mag['co2']['E_AFM_minus_FM_eV']:.3f}", "6th"],
            ["R48", "Dopamine", "−62.48", "−43.49", "−18.99 (−25.13)", f"+{r48_mag['host']['E_AFM_minus_FM_eV']:.3f} / +{r48_mag['co2']['E_AFM_minus_FM_eV']:.3f}", "7th"],
            ["R47", "EDA", "−56.60", "−41.62", "−14.98 (−42.36)", f"+{r47_mag['host']['E_AFM_minus_FM_eV']:.3f} / +{r47_mag['co2']['E_AFM_minus_FM_eV']:.3f}", "9th"],
            ["R46", "MDEA", "−47.76", "−35.75", "−12.01 (+8.28*)", "U = 3.5 vs U = 0*", "12th"],
        ],
        note="*R46 initial run used U = 0 eV and FM; uniform AFM U = 3.5 eV places it at 12th. All four Cr₂O₃ entries lie outside the Top-5.",
        font_size=8.6,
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
        "Uniform-AFM uMLIP benchmarking, classification ranking, and uncertainty calibration (n = 50). (a) Target-resolved MAEs (CO₂ ΔE, H₂O ΔE, ΔΔE) across all six estimators with 10,000-resample bootstrap 95% confidence intervals. (b) Precision–Recall step curves and Average Precision (AP) for identifying ΔΔE_DFT < 0 (positive class prevalence 25/50 = 0.500, horizontal dotted line). (c) Paired 10,000-resample bootstrap 95% confidence intervals for Selection consensus minus retrospective 3-model mean using a single sign convention (positive ΔMAE favors 3-model mean; negative 100×ΔAP favors 3-model mean; red intervals exclude zero). (d) Absolute selectivity error |ΔΔE_ML − ΔΔE_DFT| versus four-model CO₂ spread σ, demonstrating uncalibrated uncertainty where major physical failures (R07, R20) are not flagged by high σ.",
        max_width_in=6.15, start_new_page=True, layout_log=fig_layout_log,
    )
    add_figure_page(
        doc, FIG_DIR / "Fig_4_dft_energetics.png", "Figure 4.",
        "DFT direct air capture thermochemistry at 298.15 K, 400 ppm CO₂, and 50% RH (site-matched partial Hessians, ν_min = 50 cm⁻¹). (a) CO₂ ΔG versus H₂O ΔG across all 50 interfaces; the shaded upper-left wedge marks equilibrium CO₂ selectivity (ΔG(CO₂) < 0 and ΔΔG = ΔG(CO₂) − ΔG(H₂O) < 0), containing 16 selective sorbents (blue dots; Top-5 leads starred gold) and 34 non-selective systems (gray). (b) Ranked ΔΔG for all 16 selective sorbents (blue Top-5, red AFM Cr₂O₃*, teal remaining selective sorbents). (c) ΔΔG box-and-strip distributions across the clean protocol cohort (n = 48) grouped by CO₂ binding motif, showing median, interquartile range, whiskers, and all individual interfaces (orange dots). (d) Individual ΔΔG values resolved by chemical modifier class (n = 48); black vertical bars indicate medians only for classes with n ≥ 3 (* marks single-member classes). (e) Signed thermodynamic energy decomposition (ΔE_elec, ΔZPE, ΔH_therm, −TΔS, and total ΔG_ads) for lead R29 (ZnO/DBN), highlighting how gas-phase entropy loss offsets ~60% of electronic binding.",
        max_width_in=6.15, start_new_page=True, layout_log=fig_layout_log,
    )
    add_figure_page(
        doc, FIG_DIR / "Fig_5_top5_structures_thermo.png", "Figure 5.",
        "Atomic geometries, branched competitive adsorption free-energy levels, equilibrium temperature sweeps, and bare-oxide controls for the five non-magnetic zero-imaginary-mode leading sorbents. (a) Uncropped metallic 3D ball-and-stick views of CO₂-bound R29 (ZnO/DBN), R49 (t-ZrO₂/MEA), R23 (ZnO/piperazine), R50 (t-ZrO₂/DETA), and R12 (t-ZrO₂/EDA) with the shared atomic color key, showing surface carbonate/monodentate-like CO₂ binding and shortest CO₂···modifier distances (dashed orange lines, 2.35–4.36 Å). (b) Branched competitive adsorption free-energy levels comparing equilibrium H₂O* (left) and CO₂* (right) states relative to the shared * + gases reference (center, 0 kJ mol⁻¹) at 298.15 K, 400 ppm CO₂, and 50% RH (legend values report ΔΔG = ΔG(CO₂) − ΔG(H₂O) in kJ mol⁻¹). (c) Equilibrium CO₂ ΔG temperature profiles at 400 ppm CO₂, yielding ΔG = 0 crossing temperatures of 418–487 K (vertical dotted line at 298.15 K). (d) Competitive ΔΔG comparison against matched bare-oxide controls: bare ZnO(10−10) is already selective (ΔΔG = −12.76 kJ mol⁻¹), whereas bare t-ZrO₂(101) is non-selective (+0.84 kJ mol⁻¹) and turns CO₂-selective via indirect modifier promotion.",
        max_width_in=6.00, start_new_page=True, layout_log=fig_layout_log,
    )
    add_figure_page(
        doc, FIG_DIR / "Fig_6_lobster_coop.png", "Figure 6.",
        "Electronic structure, Henkelman Bader charge redistribution, and LOBSTER 6.0.0 chemical bonding analysis of the top two distinct oxide chemistries and full Top-5 ICOHP comparison (spilling 0.98%–1.74%, spin-summed per bond). (a) R29 (ZnO(10−10)/DBN) and (b) R49 (t-ZrO₂(101)/MEA), each showing left-to-right: closed-shell (non-magnetic) atom-projected PDOS comparing clean O_surf 2p (dashed gray), CO₂-bound O_surf 2p (solid blue), and CO₂ 2p (solid orange, ×0.5); 10–90% occupied (−10 to 0 eV) PDOS weight bands with black median ticks for O_surf 2p and active metal d states (Zn 3d / Zr 4d), normalized vertical CO₂ 2p trace, local 3D adsorption geometry (top inset), and Henkelman Bader electron-count shifts Δn_e = n_e(CO₂*) − n_e(host/gas) from ACF.dat (bottom inset; cyan = electron gain, gold = electron loss; q(CO₂) = −0.21 e in R29 and −0.25 e in R49); and spin-summed LOBSTER pCOOP curves comparing C–O_surf (solid red), M–O_ads (solid blue), and H₂O surface interactions (dashed green). Note that R49 pCOOP uses the zero-imaginary-mode escaped geometry whereas R49 PDOS/Bader derives from the isoenergetic (+0.08 kJ mol⁻¹, 0.020 Å MIC-RMSD) baseline wavefunction. (c) Internal CO₂ C–O bond weakening (−ICOHP for C–O_ads1 and C–O_ads2) relative to gas-phase CO₂ (18.36 eV, dashed red line) alongside newly formed C–O_surf bonds (~10.3–10.4 eV) across all Top-5 leads. (d) Formed CO₂ surface-channel Σ|ICOHP| (light blue), net CO₂ covalent balance Δ|ICOHP| (+2.7 to +5.5 eV, dark blue), and summed H₂O surface-channel |ICOHP| (2.0–3.0 eV, gray).",
        max_width_in=5.85, start_new_page=True, layout_log=fig_layout_log,
    )
    add_figure_page(
        doc, FIG_DIR / "Fig_7_sensitivity_afm.png", "Figure 7.",
        "Thermochemical sensitivity checks and α-Cr₂O₃(0001) spin-state diagnostics. (a) Selectivity rank stability heatmap across harmonic frequency floors ν_min = 25, 50, 75, and 100 cm⁻¹ for all 16 CO₂-selective sorbents (* indicates uniform AFM Cr₂O₃), demonstrating exact rank invariance of the Top-5 leads. (b) Rank trajectories across shared host Hessian subspace size k = 1, 2, and ≤3 for the 12 non-Cr₂O₃ selective sorbents (using post-escape R49; ΔΔG spreads across k in parentheses in kJ mol⁻¹). (c) Spin-resolved Cr 3d PDOS of R47 comparing FM CO₂-bound (red), AFM clean host (orange; exhibiting metallic bottom-layer states at E_F), and AFM CO₂-bound (blue; opening a gap with DOS(E_F) = 0.00 eV⁻¹; dashed negative curves show spin-down states). (d) Atom-resolved local Cr magnetic moments (Cr1–Cr12) contrasting FM (~+2.8 to +3.4 μ_B) and 6-up/6-down layer-alternating AFM ordering.",
        max_width_in=6.20, start_new_page=True, layout_log=fig_layout_log,
    )
    add_figure_page(
        doc, FIG_DIR / "Fig_S1_vib_diagnostics.png", "Figure S1.",
        "Vibrational thermochemistry and saddle-resolution diagnostics across the 50 DFT triplets. (a) Parity plot of baseline versus final site-matched ΔΔG (outliers correspond to saddle escapes in R23 H₂O and R49 CO₂). (b) Distribution of ΔΔG shifts relative to ν_min = 50 cm⁻¹ when varying the harmonic frequency floor to 25, 75, and 100 cm⁻¹ (box = IQR, orange line = median, circles = individual systems). (c) Complete Hessian outcome accounting summing to Σ = 50 triplets: 32 clean initial 0-imaginary-mode minima, 2 selective sorbents escaped to 0 imaginary modes (R23, R49), 3 lower-ranked selective sorbents retaining baseline or sub-floor modes (R03, R13, R14), and 13 non-selective interfaces with residual modes. (d) Temperature–relative-humidity ΔΔG map for R29 (ZnO/DBN) computed using the Buck (1996) vapor-pressure correlation; gold star denotes the 298.15 K, 50% RH reference condition.",
        max_width_in=6.15, start_new_page=True, layout_log=fig_layout_log,
    )
    add_figure_page(
        doc, FIG_DIR / "Fig_S2_electronic_descriptors.png", "Figure S2.",
        "Electronic and geometric descriptors across the clean protocol-controlled DFT cohort (n = 48; red diamonds show excluded R20 and R37). (a) Bader net CO₂ charge q(CO₂) versus electronic CO₂ binding energy ΔE(CO₂), separating negatively charged carbamates (−0.48 to −0.32 e) from carbonates/bicarbonates (−0.29 to −0.12 e). (b) Adsorbed O–C–O bond angle ∠OCO versus mean C–O bond elongation Δd(C–O) relative to gas-phase CO₂ (1.177 Å; Spearman ρ = −0.95). (c) Null Spearman rank correlations ρ of q(CO₂), ∠OCO, occupied adsorbate p-band centroid ε_p, and Fermi-level shift ΔE_F against CO₂ ΔG (blue) and selectivity ΔΔG (orange); gray shading indicates the p ≥ 0.05 insignificance band (|ρ| ≤ 0.285). (d) Full pairwise Spearman rank correlation matrix linking thermodynamic outputs and electronic/geometric descriptors.",
        max_width_in=6.15, start_new_page=True, layout_log=fig_layout_log,
    )
    add_figure_page(
        doc, FIG_DIR / "Fig_S3_pareto_and_cr2o3_layers.png", "Figure S3.",
        f"Secondary Pareto trade-off and layer-resolved α-Cr₂O₃(0001) electronic structure. (a) Uptake (CO₂ ΔG) versus selectivity (ΔΔG) across all 16 CO₂-selective sorbents, highlighting the {n_pareto}-member non-dominated Pareto subset ({pareto_str}; blue circles and dashed line) versus {n_dom} dominated systems (gray). (b) Cr z-coordinate-resolved 3d DOS(E_F) and local band gaps across the four Cr layers of the Cr₁₂O₁₈ slab in R47 under uniform AFM ordering (U_eff = 3.50 eV), showing that clean-host metallicity resides at the undercoordinated bottom Cr layer (z = 8.50 Å, orange) whereas CO₂ adsorption drives DOS(E_F) to 0.00 eV⁻¹ (blue squares) and opens a 0.51–1.46 eV gap (green triangles) across all Cr ions.",
        max_width_in=6.25, start_new_page=True, layout_log=fig_layout_log,
    )
    add_figure_page(
        doc, FIG_DIR / "Fig_S4_pdos_coop_r23_r50.png", "Figure S4.",
        "Companion electronic-structure and LOBSTER 6.0.0 pCOOP bonding analysis for (a) R23 (ZnO(10−10)/piperazine) and (b) R50 (t-ZrO₂(101)/DETA), presented identically to Figure 6a,b: closed-shell (non-magnetic) atom-projected PDOS (clean O_surf 2p dashed gray, CO₂-bound O_surf 2p solid blue, CO₂ 2p solid orange ×0.5); 10–90% occupied (−10 to 0 eV) PDOS weight bands with black median ticks (O_surf 2p median −1.82 → −4.81 eV in R23 and −1.56 → −3.14 eV in R50) alongside normalized CO₂ 2p trace, local 3D cluster (top inset), and Henkelman Bader Δn_e redistribution halos from ACF.dat (bottom inset; q(CO₂) = −0.20 e in R23 and −0.24 e in R50); and spin-summed LOBSTER pCOOP curves (C–O_surf solid red, M–O_ads solid blue, H₂O surface interactions dashed green).",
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
    assert ord_ts == [f"S{i}" for i in range(1, 5)], f"SI table order off: {ord_ts}"
    assert ord_f == [str(i) for i in range(1, 8)], f"Main fig order off: {ord_f}"
    assert ord_fs == [f"S{i}" for i in range(1, 5)], f"SI fig order off: {ord_fs}"
    assert ref_seen == list(range(1, len(refs) + 1)), f"Citation order off: {ref_seen}"


if __name__ == "__main__":
    build_doc()
