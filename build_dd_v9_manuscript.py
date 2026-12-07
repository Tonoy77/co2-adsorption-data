"""Build streamlined Digital Discovery v9 Word manuscript matching DD-ART-11-2026-000930 proof style.
No Abstract or Introduction (to be added later); superscript numbered citations; booktabs tables at end;
List of Figures (17 cm x <=22 cm, 12/8/7 pt, no titles); Supporting Information; zero process language."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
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


def add_heading(doc, text, level=1):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12 if level == 1 else 8)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.keep_with_next = True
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


def add_figure_page(doc, img_path: Path, fig_label: str, caption_text: str, width_in=6.25):
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(4)
    p_img.paragraph_format.space_after = Pt(4)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_cap.paragraph_format.space_after = Pt(8)
    p_cap.paragraph_format.line_spacing = 1.35
    r1 = p_cap.add_run(f"{fig_label} ")
    r1.font.name = FONT_BODY
    r1.font.size = Pt(10.5)
    r1.font.bold = True
    r2 = p_cap.add_run(caption_text)
    r2.font.name = FONT_BODY
    r2.font.size = Pt(10.5)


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

    # ==========================================================
    # 2. METHODS (No Abstract or Introduction — to be added later)
    # ==========================================================
    add_heading(doc, "2. Methods", 1)

    add_heading(doc, "2.1. Combinatorial Library and Multi-uMLIP Screening", 2)
    add_rich_para(
        doc,
        "A combinatorial library of 1,000 oxide–modifier interfaces was assembled from 20 low-index oxide slab terminations "
        "(spanning Al₂O₃, CeO₂, α-Cr₂O₃, α-Fe₂O₃, MgO, NiO, SiO₂, SnO₂, TiO₂, ZnO, and t-ZrO₂, including hydroxylated and oxygen-vacancy surfaces) "
        "crossed with 50 surface states: bare reference surfaces (F01) and 49 amine, alkanolamine, amino acid, phosphonate, heterocycle, catechol, and cooperative-pair modifiers (F02–F50). "
        "Structure generation and geometry manipulation used the Atomic Simulation Environment (ASE).^{1} "
        "Before gas docking, each oxide slab underwent four-seed rattle conditioning and each grafted modifier underwent three-angle conformer settling (0°, 42°, 74°) with MACE-MH-1 (matpes_r2scan head;^{2,3} hereafter MACE r²SCAN). "
        "CO₂ binding across all 1,000 interfaces was then sampled across three complementary initial channels—an explicit covalent carbamate/bicarbonate basin pre-settled with the molecular omol head, an intact modifier–oxide interfacial pocket, and a distal terrace site—while H₂O coadsorption was evaluated symmetrically across two basins (interfacial pocket vs distal terrace) for the 884 interfaces passing initial placement and energy checks, advancing the lowest-energy intact structures (116/1,000 omitted prior to H₂O scoring; 591/1,000 not advanced to four-model cross-scoring). "
        "To assess inter-potential spread across distinct universal machine-learning interatomic potential (uMLIP) families, 409 interfaces were scored across four models: "
        "MACE-MH-1 (matpes_r2scan),^{2,3} SevenNet-Omni-i12 (7net-omni-i12, modal = odac23),^{4,5} Orb-v3 (orb_v3_conservative_inf_omat, with Grimme D3(BJ) for CO₂),^{6,10,11} "
        "and UMA (uma-s-1p2p1, task = omat with D3(BJ) selectivity head).^{7} "
        "Applying readiness filters (253 intact interfaces) and bounded consensus energy and spread windows yielded 47 strict candidates, widened to 59 eligible interfaces (CO₂ ΔE ∈ [−108, −32] kJ mol⁻¹, ΔΔE ≤ +22 kJ mol⁻¹, four-model spread σ ≤ 35 kJ mol⁻¹). "
        "From these 59 eligible candidates, 50 interfaces (R01–R50) were advanced to periodic DFT using a composite ordering score with diversity caps of four per oxide family in pass 1 and six in pass 2 (t-ZrO₂ reached its 6/6 cap, leaving 9 eligible interfaces unevaluated by DFT; Scheme 1)."
    )

    add_heading(doc, "2.2. Periodic DFT and Uniform Spin Protocol", 2)
    add_rich_para(
        doc,
        "Periodic spin-polarized DFT calculations were executed in VASP 6.4.2^{8} using projector augmented-wave (PAW) potentials,^{9} the Perdew–Burke–Ernzerhof (PBE) exchange–correlation functional,^{10} "
        "and Grimme D3 dispersion with Becke–Johnson damping (D3(BJ)).^{11,12} "
        "All 150 slab relaxations (host, CO₂-bound, and H₂O-bound for R01–R50) and two isolated gas molecules (15 Å cubic boxes) used a 500 eV plane-wave cutoff, Gaussian smearing (σ = 0.05 eV), dipole correction along the surface normal (IDIPOL = 3), "
        "Γ-centered 1×2×1 to 3×3×1 k-point meshes scaled to the lateral slab dimensions (complete 20-slab cell dimensions, fixed bottom-half atom counts, vacuum thicknesses, and k-point meshes are listed in Table S2), and a movable-atom force tolerance of 0.030 eV Å⁻¹. "
        "Electronic adsorption energies and competitive selectivity were defined as:"
    )
    add_equation(doc, "ΔE(X) = E(slab + X) − E(slab) − E(X_gas),   ΔΔE = ΔE(CO₂) − ΔE(H₂O)", 1)
    add_rich_para(
        doc,
        "Rotationally invariant Dudarev Hubbard U_eff corrections^{13} were applied to localized d/f manifolds: 4.50 eV (Ce 4f), 3.50 eV (Cr 3d), 4.00 eV (reduced Ti 3d and Fe 3d), and 6.20 eV (Ni 3d). "
        "All four α-Cr₂O₃(0001) interfaces (R36, R46, R47, and R48) were evaluated under a uniform antiferromagnetic (AFM, 6-up/6-down layer-alternating) spin initialization at U_eff(Cr) = 3.50 eV on the 30-atom Cr-terminated four-Cr-layer slab (Cr₁₂O₁₈, Cr z-span 3.46–3.60 Å). "
        "Two systems in the 50-case cohort violated uniform reference criteria and were excluded from protocol-controlled statistics (n = 48): R20 (CeO₂(111)–OH/M–OH), which underwent a spontaneous host proton rearrangement during relaxation, and R37 (NiO(100)/2×MeNH₂), which was evaluated at U_eff(Ni) = 0 eV. "
        "Matched bare-oxide controls (host, CO₂, H₂O relaxations and Hessians) were computed with identical VASP settings for bare ZnO(10−10) and bare t-ZrO₂(101), alongside isolated gas-phase modifier relaxations (15 Å cubic boxes, 500 eV PBE-D3(BJ)) for the five leading modifiers to evaluate anchoring energies E_bind(mod) = E(slab + mod) − E(bare slab) − E(mod_gas)."
    )

    add_heading(doc, "2.3. Site-Matched Thermochemistry and Saddle-Escape Controls", 2)
    add_rich_para(
        doc,
        "Harmonic vibrational frequencies were computed by central finite differences (IBRION = 5, NFREE = 2, 0.015–0.020 Å displacements). "
        "Adsorption Gibbs free energies at direct air capture (DAC) conditions (T = 298.15 K, p(CO₂) = 4.0 × 10⁻⁴ bar [400 ppm], p(H₂O) = 0.015845 bar [50% RH]) were evaluated via the rigid-rotor harmonic oscillator (RRHO) approximation using site-matched local partial Hessians projecting host and adsorbate states onto the same k shared host atoms plus the three adsorbate atoms, with real frequencies floored at ν_min = 50 cm⁻¹ (tested across 25–100 cm⁻¹ and k = 1–3):"
    )
    add_equation(doc, "ΔG(X, T, p) = ΔE(X) + ΔZPE + ΔH_vib(T) − TΔS_vib(T) − Δμ_gas(T, p_X)", 2)
    add_equation(doc, "ΔΔG = ΔG(CO₂) − ΔG(H₂O)", 3)
    add_rich_para(
        doc,
        "Temperature–humidity sweeps evaluated water saturation vapor pressure using the Buck vapor-pressure correlation (1981 formulation with 1996 coefficients):^{14,15}"
    )
    add_equation(doc, "p_sat(T_C) = 6.1121 × 10⁻³ exp[(18.678 − T_C/234.5)(T_C / (257.14 + T_C))]  bar", 4)
    add_rich_para(
        doc,
        "Equilibrium DAC screening requires both favorable CO₂ uptake (ΔG(CO₂) < 0) and CO₂-over-H₂O selectivity (ΔΔG < 0). "
        "Across the initial 50 vibrational triplets, 32 were zero-imaginary-mode minima and 18 exhibited imaginary modes (5 among the CO₂-selective sorbents: R23 H₂O [278.48i cm⁻¹], R49 CO₂ [44.05i cm⁻¹], R03 H₂O [70.19i cm⁻¹], R13 CO₂ [59.99i cm⁻¹], and R14 CO₂ [39.52i, 30.10i cm⁻¹]; plus 13 non-selective interfaces). "
        "All five saddle modes among the selective sorbents underwent eigenspace displacement (±0.15 Å along the imaginary eigenvector), conjugate-gradient relaxation, and fresh IBRION = 5 Hessian verification; the 13 non-selective interfaces were not re-relaxed because they fail the thermodynamic criteria."
    )

    add_heading(doc, "2.4. Statistical Benchmarking and LOBSTER Chemical Bonding", 2)
    add_rich_para(
        doc,
        "All uMLIP models were benchmarked on the uniform AFM DFT cohort (n = 50, n = 48 clean excluding R20/R37, and n = 47 excluding R20/R37/R07) using mean absolute error (MAE), maximum absolute error (MaxAE), and Precision–Recall Average Precision (AP, positive class ΔΔE_DFT < 0, 25/50 systems) implemented with scikit-learn.^{16} "
        "Uncertainty intervals for model comparisons used paired nonparametric bootstrapping (10,000 resamples with replacement across n = 50),^{17} reporting paired differences uniformly as Selection consensus minus 3-model mean for both ΔMAE and ΔAP. "
        "Net atomic charges were partitioned via Henkelman Bader analysis,^{18} and occupied adsorbate p-band centroids (ε_p, −10 to 0 eV vs E_F) and Fermi-level shifts (ΔE_F) were extracted from static PBE+U wavefunctions. "
        "Crystal orbital overlap and Hamilton populations (pCOOP/pCOHP) were computed with LOBSTER 6.0.0^{19,20} using recommended PAW basis sets (useRecommendedBasisFunctions: C/N/O 2s2p, H 1s, Zn 3d4s, Zr 4s4p4d5s; NBANDS ≥ total local basis orbitals). "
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
        "Within the 409 four-model scored interfaces (Figure 1e), strict consensus criteria selected 47 candidates and widening added 12 (59 eligible total, from which 50 entered periodic DFT, Table S4)."
    )
    add_rich_para(
        doc,
        f"Evaluating all six uMLIP estimators directly against the uniform AFM DFT targets (Table 2, Figures 2 and 3) yields two key benchmarking findings. "
        f"First, the prospective four-model selection consensus (Joint MAE = {mods_bench['Selection consensus']['MAE_joint_n50']:.2f} kJ mol⁻¹, AP = {mods_bench['Selection consensus']['AP']:.3f} at n = 50) provides no accuracy or ranking advantage over MACE r²SCAN alone ({mods_bench['MACE r2SCAN']['MAE_joint_n50']:.2f} kJ mol⁻¹, AP = {mods_bench['MACE r2SCAN']['AP']:.3f}). "
        f"The three-model mean excluding UMA ({mods_bench['3-model mean']['MAE_joint_n50']:.2f} kJ mol⁻¹, AP = {mods_bench['3-model mean']['AP']:.3f}) lowers joint error only retrospectively: paired bootstrap differences (Selection consensus minus 3-model mean) give ΔJoint MAE = {pd_ci['dMAE_joint']['mean_diff']:+.2f} kJ mol⁻¹ (95% CI [{pd_ci['dMAE_joint']['ci95'][0]:+.2f}, {pd_ci['dMAE_joint']['ci95'][1]:+.2f}]) and ΔAP = {pd_ci['dAP']['mean_diff']:+.3f} ([{pd_ci['dAP']['ci95'][0]:+.3f}, {pd_ci['dAP']['ci95'][1]:+.3f}]; Figure 3c). "
        f"Evaluated as a binary selectivity classifier (ΔΔE_ML < 0 vs ΔΔE_DFT < 0 at n = 50; Table 2 and Table S3), however, selection consensus achieves precision = {clf50['Selection consensus']['precision']:.3f}, recall = {clf50['Selection consensus']['recall']:.3f}, FPR = {clf50['Selection consensus']['fpr']:.3f}, and FNR = {clf50['Selection consensus']['fnr']:.3f} (TP = {clf50['Selection consensus']['TP']}, FP = {clf50['Selection consensus']['FP']}, TN = {clf50['Selection consensus']['TN']}, FN = {clf50['Selection consensus']['FN']}; recovering all 16/16 DFT-verified selective sorbents), substantially cutting false negatives compared with MACE r²SCAN alone (FNR = {clf50['MACE r2SCAN']['fnr']:.3f}, {clf50['MACE r2SCAN']['dac_hits_recovered']}/16 sorbents) while avoiding the high false-positive rate of Orb-v3 (FPR = {clf50['Orb-v3']['fpr']:.3f}). "
        f"Although a 10–14 kJ mol⁻¹ uMLIP MAE cannot resolve 2–4 kJ mol⁻¹ gaps among the top five leads—requiring DFT+RRHO for final ranking—it suffices for coarse enrichment across the 76 kJ mol⁻¹ CO₂ selection window, enabling a prospective 1,000 → 50 down-selection (20× compute reduction, 16/50 = 32% selective-sorbent yield). "
        f"This benchmark therefore constitutes a conditional validation of accuracy and selectivity within the funnel-selected candidate window: the {excl['excluded_total']} excluded interfaces predominantly violate basic thermodynamic or structural bounds ({excl['bare_refs']} bare references, {excl['omitted_before_h2o']} omitted before Stage-1 H₂O scoring, {excl['weak_co2_gt_m32']} weak/physisorbed CO₂ interfaces [> −32 kJ mol⁻¹] that remain uphill against the ~65–70 kJ mol⁻¹ 400 ppm entropy penalty, {excl['overbound_co2_lt_m108']} overbound interfaces [< −108 kJ mol⁻¹], {excl['strongly_h2o_selective_gt_p22']} strongly H₂O-selective systems [MACE ΔΔE > +22 kJ mol⁻¹], and {excl['remaining_readiness_or_4mlip_window']} filtered by readiness or four-model window/spread limits), while exhaustive DFT verification outside the energy window lay beyond the computational budget. "
        f"Moreover, inter-model spread σ is uncalibrated for physical failure detection (Figure 3d): the largest selectivity errors arise from DFT-only structural rearrangements—H₂O dissociation on Fe₂O₃ in R07 (ΔΔE error 154 kJ mol⁻¹, MaxAE across all models; Figure 2b,e) and host proton transfer on CeO₂ in R20 (CO₂ error {sl['r20_res_kJ']:.1f} kJ mol⁻¹; Figure 2c,e)—neither of which is flagged by extreme σ. "
        f"Removing R20 and R37 (n = 48 clean cohort) reduces selection-consensus Joint MAE from {mods_bench['Selection consensus']['MAE_joint_n50']:.2f} to {mods_bench['Selection consensus']['MAE_joint_n48']:.2f} kJ mol⁻¹, and further excluding dissociative R07 (n = 47) brings it to {mods_bench['Selection consensus']['MAE_joint_n47']:.2f} kJ mol⁻¹ (Figure 2d). "
        f"Second, CO₂ residuals exhibit a negative slope against DFT ΔE (all-50 OLS slope = {sl['ols_all50']:.2f}; Figure 2c). "
        f"Because the 50 DFT interfaces were selected within a bounded MLIP energy window (Figure 1e), truncating the predictor range induces a regression-to-the-mean selection artifact; excluding the R20 proton-transfer outlier (+36.4, −126.9 kJ mol⁻¹) reduces the OLS slope to {sl['ols_excl_R20']:.2f} (robust Theil–Sen slope = {sl['theil_sen_all50']:.2f}), confirming that apparent compression is substantially amplified by window selection and R20. "
        f"Under the uniform AFM protocol, the R47 CO₂ residual is +{sl['r47_afm_res_kJ']:.1f} kJ mol⁻¹ (DFT −132.42 vs ML −106.52 kJ mol⁻¹), smaller than R06 (+{sl['r06_res_kJ']:.1f}) and R48 (+{sl['r48_afm_res_kJ']:.1f} kJ mol⁻¹). Across oxide families (Figure 2f), per-system absolute errors and non-negative bootstrap CIs (n ≥ 3) are largest for redox-active Cr₂O₃ and CeO₂ (driven by R20) and smallest for closed-shell MgO, SiO₂, SnO₂, and Al₂O₃."
    )

    add_heading(doc, "3.2. Single-Site DAC Thermochemistry and Binding Motifs", 2)
    add_rich_para(
        doc,
        f"At 298.15 K, 400 ppm CO₂, and 50% RH, 16 of the 50 DFT-evaluated interfaces satisfy both ΔG(CO₂) < 0 and ΔΔG < 0 (Table 4, Figure 4a,b). "
        f"Across the clean protocol-controlled cohort (n = 48, Table 3, Figure 4c), binding motif dictates thermodynamic selectivity far more strongly than any scalar electronic descriptor: "
        f"oxide-bound carbonate/bicarbonate states (n = 19) are the only class with negative mean and median selectivity (mean {motifs['carbonate/bicarbonate']['mean_ddG']:+.2f}, median {motifs['carbonate/bicarbonate']['median_ddG']:+.2f} kJ mol⁻¹), "
        f"whereas direct amine carbamates (n = 23) are strongly H₂O-selective (mean {motifs['carbamate']['mean_ddG']:+.2f}, median {motifs['carbamate']['median_ddG']:+.2f} kJ mol⁻¹; excluding dissociative R07 changes the carbamate mean to {carb_r07['carbamate_mean_without_R07']:+.2f} and median to {carb_r07['carbamate_median_without_R07']:+.2f} kJ mol⁻¹). "
        f"Bent/activated CO₂ (n = 4; median {motifs['bent/activated']['median_ddG']:+.2f}) and physisorbed CO₂ (n = 2; mean {motifs['physisorbed']['mean_ddG']:+.2f} kJ mol⁻¹) rarely overcome humidity competition. "
        f"Grouped by modifier class (Figure 4d), only multi-member classes (n ≥ 3) with negative medians are diamines (n = 4), alkanolamines (n = 3), and amino acids (n = 3); single-member classes (catechol, heterocycle, hydrate; n = 1 each) are plotted strictly as individual points without claiming class-level trends. "
        f"As illustrated by the R29 thermodynamic waterfall (Figure 4e), gaseous translational/rotational entropy penalties (−TΔS = +68.9 kJ mol⁻¹ for CO₂ vs +52.4 kJ mol⁻¹ for H₂O) offset much of the electronic binding strength, so net selectivity requires electronic CO₂ binding to exceed H₂O by at least ~20 kJ mol⁻¹. "
        f"Consistent with the motif separation, scalar electronic descriptors (q(CO₂), ∠OCO, ε_p, ΔE_F) show no statistically significant rank correlation with ΔΔG across n = 48 (all |ρ| ≤ 0.284, p ≥ 0.050; Figure S2)."
    )

    add_heading(doc, "3.3. Leading Interfaces, Support-Mediated Selectivity, and LOBSTER Bonding", 2)
    add_rich_para(
        doc,
        f"All five leading CO₂-selective sorbents are non-magnetic, zero-imaginary-mode minima forming oxide-surface carbonates or monodentate-like carbonates (Table 5, Figure 5): "
        f"R29 (ZnO(10−10)/DBN, ΔG(CO₂) = −43.43, ΔΔG = −32.53 kJ mol⁻¹), R49 (t-ZrO₂(101)/MEA, −32.14, −29.58 kJ mol⁻¹), R23 (ZnO(10−10)/piperazine, −39.19, −26.63 kJ mol⁻¹), "
        f"R50 (t-ZrO₂(101)/DETA, −28.21, −25.55 kJ mol⁻¹), and R12 (t-ZrO₂(101)/EDA, −26.84, −22.90 kJ mol⁻¹). "
        f"Notably, these five leads span only two independent oxide-support chemistries—ZnO(10−10) (two leads) and t-ZrO₂(101) (three leads)—and none bind CO₂ directly as a covalent amine carbamate. "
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
        f"LOBSTER 6.0.0 COOP and ICOHP projections (Table 6, Figure 6) characterize the covalent bonding contrast between chemisorbed CO₂ and physisorbed/H-bonded H₂O. "
        f"Relative to isolated gas-phase CO₂ (C–O = 1.177 Å; spin-summed ICOHP = −18.49 and −18.23 eV, sum 36.72 eV; ICOOP = 0.623/0.628), carbonate formation creates a strong covalent C–O_surf bond (−10.27 to −10.43 eV; ICOOP 0.286–0.322) alongside one or two metal–O_ads bonds (bidentate Zn–O_ads in R29/R23; monodentate-like Zr–O_ads in R49/R50/R12, where O_ads2 sits 4.05–4.10 Å from Zr). "
        f"Because CO₂ rehybridization simultaneously weakens the two internal C–O bonds by 9.19–9.67 eV (from 36.72 down to 27.04–27.53 eV; Figure 6b), the raw sum of formed surface bonds (12.37–14.69 eV) cannot be equated directly with adsorption energy. "
        f"Evaluating the net |ICOHP| balance (formed surface channels minus internal C–O weakening; Figure 6c) yields positive net covalent gains of +{nb['R29']['co2_net_balance_eV']:.2f} to +{nb['R50']['co2_net_balance_eV']:.2f} eV across the five leads, compared with summed H₂O surface-channel |ICOHP| values (M–O_H2O plus O_surf···H) of {nb['R29']['h2o_surface_eV']:.2f}–{nb['R49']['h2o_surface_eV']:.2f} eV (consistent with the much weaker H₂O COOP peaks in Figure 6a). "
        f"Because ICOHP is a covalent bond-order descriptor rather than a total energy and omits ionic/electrostatic contributions and intramolecular H₂O O–H shifts, this net covalent balance is interpreted as consistent with—rather than a direct energetic explanation of—the DFT selectivity."
    )

    add_heading(doc, "3.4. Hessian Stability, Cr₂O₃ Spin-State Sensitivity, and Numerical Controls", 2)
    add_rich_para(
        doc,
        f"Targeted validation controls quantify dynamical, magnetic, and numerical uncertainties (Table 7, Figures 7 and S1). "
        f"For vibrational stability, escaping the large 278.48i cm⁻¹ saddle in R23 H₂O stabilized intact H-bonded water by −20.44 kJ mol⁻¹ (0/18 imaginary modes), shifting ΔΔG from −49.48 to −26.63 kJ mol⁻¹ (preventing an artificial #1 ranking caused by an under-relaxed initial H₂O geometry). "
        f"Escaping the 44.05i cm⁻¹ mode in R49 CO₂ eliminated all imaginary modes (18 real, min +63.58 cm⁻¹; ΔE = +0.08 kJ mol⁻¹) and tightened ΔΔG from −26.39 to −29.58 kJ mol⁻¹ (rank #2). "
        f"Among the three remaining lower-ranked selective sorbents with initial imaginary modes, R14 and R13 CO₂ escapes remained isoenergetic ({r14['dE_esc_minus_orig_kJ']:+.2f} and {r13['dE_esc_minus_orig_kJ']:+.2f} kJ mol⁻¹) and softened the modes below the 50 cm⁻¹ RRHO floor (R14: 39.52i/30.10i → {r14['esc_imag_cm1'][0]:.2f}i cm⁻¹; R13: 59.99i → {r13['esc_imag_cm1'][0]:.2f}i cm⁻¹), while R03 H₂O (+0.15 Å) converged to a 0-imaginary-mode secondary minimum sitting +{r03['dE_esc_minus_orig_kJ']:.2f} kJ mol⁻¹ higher in energy, so R03 retains its lower-energy baseline. "
        f"Frequency-floor sweeps (25–100 cm⁻¹, Figure 7a) leave Top-5 ordering unchanged, and varying shared host subspace size k = 1–3 (Figure 7b; noting that 43/50 host masks pull modifier H/N atoms into the subspace, whereas t-ZrO₂ leads sample only lattice oxygens) preserves Top-5 membership identically (R29 #1, R49 #2, R12 #5 across all k; R23 and R50 swap ranks 3 and 4 at k = 1 by 0.01 kJ mol⁻¹). "
        f"Plane-wave cutoff (600 eV, +0.15 kJ mol⁻¹), denser k-mesh (+0.20 kJ mol⁻¹), reciprocal-space projectors (LREAL = False, ≤0.18 kJ mol⁻¹), and +6 Å vacuum expansion (≤2.38 kJ mol⁻¹) confirm tight electronic convergence."
    )
    add_rich_para(
        doc,
        f"Spin-state verification on α-Cr₂O₃(0001) exposes a major finite-slab modeling limitation (Table 8, Figures 7c,d and S3b). "
        f"Under uniform AFM initialization (U_eff = 3.50 eV), all four Cr₂O₃ interfaces remain selective under DAC conditions but drop out of the Top-5: R36 (−19.46, 6th), R48 (−18.99, 7th), R47 (−14.98, 9th, vs −42.36 kJ mol⁻¹ under FM), and R46 (−12.01 kJ mol⁻¹, 12th). "
        f"However, on this asymmetric 4-Cr-layer Cr-terminated slab (Cr₁₂O₁₈), the converged AFM total energy sits +0.42 to +0.70 eV above the FM solution (R47: +0.420 eV host, +0.704 eV CO₂, +0.439 eV H₂O), and the clean AFM host exhibits metallic density of states at E_F (DOS_up(E_F) = {cr_mag['r47_afm_dos_at_ef']['host']['DOS_up_at_EF']:.2f} states eV⁻¹), unlike bulk insulating AFM α-Cr₂O₃. "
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
    # REFERENCES (Superscript numbered, Digital Discovery / RSC style)
    # ==========================================================
    add_heading(doc, "References", 1)
    refs = [
        "(1) Hjorth Larsen, A.; Jørgen Mortensen, J.; Blomqvist, J.; Castelli, I. E.; Christensen, R.; Dułak, M.; Friis, J.; Groves, M. N.; Hammer, B.; Hargus, C.; et al. The Atomic Simulation Environment—A Python Library for Working with Atoms. J. Phys.: Condens. Matter 2017, 29, 273002. DOI: 10.1088/1361-648X/aa680e.",
        "(2) Batatia, I.; Kovács, D. P.; Simm, G. N. C.; Ortner, C.; Csányi, G. MACE: Higher Order Equivariant Message Passing Neural Networks for Fast and Accurate Force Fields. Adv. Neural Inf. Process. Syst. 2022, 35, 11423–11436. DOI: 10.48550/arXiv.2206.07697.",
        "(3) Batatia, I.; Lin, C.; Hart, J.; Kasoar, E.; Elena, A. M.; Norwood, S. W.; et al. Cross Learning between Electronic Structure Theories for Unifying Molecular, Surface, and Inorganic Crystal Foundation Force Fields. arXiv 2025, 2510.25380. DOI: 10.48550/arXiv.2510.25380.",
        "(4) Park, Y.; Kim, J.; Hwang, S.; Han, S. Scalable Parallel Algorithm for Graph Neural Network Interatomic Potentials in Molecular Dynamics Simulations. J. Chem. Theory Comput. 2024, 20, 4857–4868. DOI: 10.1021/acs.jctc.4c00190.",
        "(5) Kim, J.; You, J.; Park, Y.; Lim, Y.; Kang, Y.; Kim, J.; et al. Optimizing Cross-Domain Transfer for Universal Machine Learning Interatomic Potentials. Nat. Commun. 2026, 17, 3432. DOI: 10.1038/s41467-026-70195-8.",
        "(6) Rhodes, B.; Vandenhaute, S.; Šimkus, V.; Gin, J.; Godwin, J.; Duignan, T.; et al. Orb-v3: Atomistic Simulation at Scale. arXiv 2025, 2504.06231. DOI: 10.48550/arXiv.2504.06231.",
        "(7) Wood, B. M.; Dzamba, M.; Fu, X.; Gao, M.; Shuaibi, M.; Barroso-Luque, L.; et al. UMA: A Family of Universal Models for Atoms. arXiv 2025, 2506.23971. DOI: 10.48550/arXiv.2506.23971.",
        "(8) Kresse, G.; Furthmüller, J. Efficient Iterative Schemes for Ab Initio Total-Energy Calculations Using a Plane-Wave Basis Set. Phys. Rev. B 1996, 54, 11169–11186. DOI: 10.1103/PhysRevB.54.11169.",
        "(9) Blöchl, P. E. Projector Augmented-Wave Method. Phys. Rev. B 1994, 50, 17953–17979. DOI: 10.1103/PhysRevB.50.17953; Kresse, G.; Joubert, D. From Ultrasoft Pseudopotentials to the Projector Augmented-Wave Method. Phys. Rev. B 1999, 59, 1758–1775. DOI: 10.1103/PhysRevB.59.1758.",
        "(10) Perdew, J. P.; Burke, K.; Ernzerhof, M. Generalized Gradient Approximation Made Simple. Phys. Rev. Lett. 1996, 77, 3865–3868. DOI: 10.1103/PhysRevLett.77.3865.",
        "(11) Grimme, S.; Antony, J.; Ehrlich, S.; Krieg, H. A Consistent and Accurate Ab Initio Parametrization of Density Functional Dispersion Correction (DFT-D) for the 94 Elements H–Pu. J. Chem. Phys. 2010, 132, 154104. DOI: 10.1063/1.3382344.",
        "(12) Grimme, S.; Ehrlich, S.; Goerigk, L. Effect of the Damping Function in Dispersion Corrected Density Functional Theory. J. Comput. Chem. 2011, 32, 1456–1465. DOI: 10.1002/jcc.21759.",
        "(13) Dudarev, S. L.; Botton, G. A.; Savrasov, S. Y.; Humphreys, C. J.; Sutton, A. P. Electron-Energy-Loss Spectra and the Structural Stability of Nickel Oxide: An LSDA+U Study. Phys. Rev. B 1998, 57, 1505–1509. DOI: 10.1103/PhysRevB.57.1505.",
        "(14) Buck, A. L. New Equations for Computing Vapor Pressure and Enhancement Factor. J. Appl. Meteorol. 1981, 20, 1527–1532. DOI: 10.1175/1520-0450(1981)020<1527:NEFCVP>2.0.CO;2.",
        "(15) Buck Research Instruments L.L.C. Model CR-1A Hygrometer Operating Manual, Appendix 1 (1996 Updated Vapor-Pressure Equations); Boulder, CO, 1996.",
        "(16) Pedregosa, F.; Varoquaux, G.; Gramfort, A.; Michel, V.; Thirion, B.; Grisel, O.; et al. Scikit-Learn: Machine Learning in Python. J. Mach. Learn. Res. 2011, 12, 2825–2830.",
        "(17) Efron, B.; Tibshirani, R. J. An Introduction to the Bootstrap; Chapman & Hall/CRC: Boca Raton, FL, 1993.",
        "(18) Henkelman, G.; Arnaldsson, A.; Jónsson, H. A Fast and Robust Algorithm for Bader Decomposition of Charge Density. Comput. Mater. Sci. 2006, 36, 354–360. DOI: 10.1016/j.commatsci.2005.04.010.",
        "(19) Dronskowski, R.; Blöchl, P. E. Crystal Orbital Hamilton Populations (COHP): Energy-Resolved Visualization of Chemical Bonding in Solids Based on Density-Functional Calculations. J. Phys. Chem. 1993, 97, 8617–8624. DOI: 10.1021/j100135a014.",
        "(20) Maintz, S.; Deringer, V. L.; Tchougréeff, A. L.; Dronskowski, R. LOBSTER: A Tool to Extract Chemical Bonding from Plane-Wave Based DFT. J. Comput. Chem. 2016, 37, 1030–1035. DOI: 10.1002/jcc.24300.",
    ]
    for rtxt in refs:
        add_rich_para(doc, rtxt, space_after=3, line_spacing=1.2, size=10.0)

    # ==========================================================
    # TABLES (Placed cleanly after References, Digital Discovery style)
    # ==========================================================
    doc.add_page_break()
    add_heading(doc, "Tables", 1)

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

    doc.add_page_break()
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

    doc.add_page_break()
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

    # ==========================================================
    # LIST OF FIGURES (One figure + caption per page, Digital Discovery style)
    # ==========================================================
    doc.add_page_break()
    add_heading(doc, "List of Figures", 1)

    add_figure_page(
        doc, FIG_DIR / "Scheme_1_workflow.png", "Scheme 1.",
        "Multi-fidelity uMLIP-to-DFT screening and verification workflow from the 1,000-interface library to the 16 CO₂-selective sorbents under DAC conditions and five non-magnetic zero-imaginary-mode leading interfaces.",
        width_in=6.25,
    )
    doc.add_page_break()
    add_figure_page(
        doc, FIG_DIR / "Fig_1_screening_landscape.png", "Figure 1.",
        "Combinatorial library flow, modifier selectivity shifts, and screening window. (a) Initial MACE r²SCAN CO₂ ΔE distribution (1,000 library vs 50 DFT-promoted interfaces). (b) Initial MACE r²SCAN H₂O ΔE distribution (884 evaluated vs 50 DFT). (c) Four-stage alluvial flow tracing all 1,000 interfaces from the five oxide-family blocks (200 each) through initial MACE r²SCAN binding channels (337 terrace carbonate, 262 carbamate, 385 physisorbed, 16 other), four-model cross-scoring (409 scored vs 591 not cross-scored), and uniform-AFM DFT outcomes (16 selective sorbents, 34 other DFT, 950 MLIP-only). (d) MACE r²SCAN modifier selectivity shift ΔΔE(mod) − ΔΔE(F01) across 20 oxide slabs and 49 modifiers, with yellow stars marking the 16 DFT-verified CO₂-selective sorbents (blank columns such as F19, F42, and F47 denote interfaces omitted before Stage-1 H₂O scoring). (e) Four-model consensus CO₂ ΔE versus ΔΔE across 409 scored interfaces showing strict (47) and widened (+12) selection windows (50 of these 59 eligible candidates advanced to periodic DFT; listed in Table S4).",
        width_in=6.15,
    )
    doc.add_page_break()
    add_figure_page(
        doc, FIG_DIR / "Fig_2_mlip_errors.png", "Figure 2.",
        "uMLIP error structure against uniform AFM PBE-D3(BJ)+U DFT targets. (a) Selection-consensus ΔΔE parity highlighting R07, R20, and R37. (b) Separated MaxAE by target across all six estimators (all peaking at R07). (c) CO₂ residual versus DFT ΔE showing the all-50 OLS slope (−0.50), the slope excluding R20 (−0.29; Theil–Sen −0.28), the R20 outlier (−127 kJ mol⁻¹), and AFM R47 (+26 kJ mol⁻¹). (d) Joint MAE across n = 50, clean n = 48, and n = 47 (−R07). (e) Metallic ball-and-stick structures of DFT-only structural rearrangements in R07 (dissociative H₂O) and R20 (host proton shift H28 from O7 to O13). (f) Per-system CO₂ absolute errors by oxide family with means and non-negative bootstrap 95% CIs (n ≥ 3).",
        width_in=6.05,
    )
    doc.add_page_break()
    add_figure_page(
        doc, FIG_DIR / "Fig_3_benchmark_ranking.png", "Figure 3.",
        "Uniform-AFM uMLIP benchmarking and uncertainty calibration (n = 50). (a) Target-resolved MAEs with 95% bootstrap CIs. (b) Precision–Recall curves and AP for ΔΔE_DFT < 0 (25/50 positive). (c) Paired bootstrap 95% CIs for Selection consensus minus 3-model mean using a uniform sign convention for MAE and 100×AP. (d) Absolute ΔΔE error versus four-model CO₂ spread σ showing unflagged large errors in R07 and R20.",
        width_in=6.15,
    )
    doc.add_page_break()
    add_figure_page(
        doc, FIG_DIR / "Fig_4_dft_energetics.png", "Figure 4.",
        "DFT direct air capture thermochemistry at 298.15 K, 400 ppm CO₂, and 50% RH. (a) CO₂ ΔG versus H₂O ΔG across all 50 interfaces (shaded selective quadrant; 16 selective sorbents, Top-5 starred). (b) Ranked ΔΔG for all 16 selective sorbents (* denotes AFM Cr₂O₃). (c) ΔΔG distributions by CO₂ binding motif across the clean cohort (n = 48). (d) Individual ΔΔG values by modifier class with medians drawn only for n ≥ 3 (* denotes n = 1 classes). (e) Signed thermodynamic decomposition for R29 CO₂ versus H₂O.",
        width_in=6.15,
    )
    doc.add_page_break()
    add_figure_page(
        doc, FIG_DIR / "Fig_5_top5_structures_thermo.png", "Figure 5.",
        "Atomic geometries, thermochemistry, and bare-oxide comparison of the five leading non-magnetic interfaces. (a) Uncropped metallic ball-and-stick structures of CO₂-bound R29, R49, R23, R50, and R12 with minimum CO₂···modifier distances (dashed lines) and atomic color key. (b) Separate CO₂ and H₂O adsorption free energies at 298.15 K. (c) Equilibrium CO₂ ΔG temperature sweeps at 400 ppm showing ΔG = 0 crossings (418–487 K). (d) Competitive ΔΔG of bare ZnO(10−10) (−12.76 kJ mol⁻¹) and bare t-ZrO₂(101) (+0.84 kJ mol⁻¹) compared against the five modified leads.",
        width_in=6.05,
    )
    doc.add_page_break()
    add_figure_page(
        doc, FIG_DIR / "Fig_6_lobster_coop.png", "Figure 6.",
        "LOBSTER 6.0.0 chemical bonding analysis across the five leading interfaces. (a) Spin-summed pCOOP curves for CO₂ C–O_surf and M–O_ads channels, H₂O surface-channel pCOOP (M–O_H2O + O_surf···H), and gas-phase CO₂ (scaled ×0.2). (b) Internal CO₂ C–O bond weakening (−ICOHP) relative to gas-phase CO₂ (18.36 eV mean) alongside formed C–O_surf bonds. (c) Summed formed CO₂ surface |ICOHP|, net CO₂ |ICOHP| balance after subtracting internal C–O weakening (+2.7 to +5.5 eV), and H₂O surface-channel |ICOHP| (2.0–3.0 eV).",
        width_in=6.20,
    )
    doc.add_page_break()
    add_figure_page(
        doc, FIG_DIR / "Fig_7_sensitivity_afm.png", "Figure 7.",
        "Thermochemical sensitivity and α-Cr₂O₃(0001) spin-state diagnostics. (a) Selectivity rank stability of all 16 selective sorbents across harmonic frequency floors (25–100 cm⁻¹). (b) Selectivity rank trajectories across shared host Hessian sizes k = 1–3 for the 12 non-Cr₂O₃ selective sorbents (using post-escape R49; ΔΔG spans in parentheses). (c) Cr 3d PDOS of R47 comparing FM CO₂, AFM clean host (metallic bottom layer), and AFM CO₂-bound (gapped to 0.00 eV⁻¹). (d) Local Cr magnetic moments contrasting FM and 6-up/6-down AFM ordering.",
        width_in=6.20,
    )

    # ==========================================================
    # SUPPORTING INFORMATION
    # ==========================================================
    doc.add_page_break()
    add_heading(doc, "Supporting Information", 1)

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

    doc.add_page_break()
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

    doc.add_page_break()
    add_figure_page(
        doc, FIG_DIR / "Fig_S1_vib_diagnostics.png", "Figure S1.",
        "Vibrational thermochemistry diagnostics. (a) Baseline versus final site-matched ΔΔG. (b) ΔΔG shifts across harmonic frequency floors relative to 50 cm⁻¹. (c) Complete 50-triplet Hessian accounting (32 clean initial minima, 2 selective sorbents escaped to 0 imaginary modes [R23, R49], 3 lower-ranked selective sorbents [R03, R13, R14], and 13 non-selective interfaces with residual imaginary modes). (d) R29 temperature–RH ΔΔG contour using Buck (1996).",
        width_in=6.15,
    )
    doc.add_page_break()
    add_figure_page(
        doc, FIG_DIR / "Fig_S2_electronic_descriptors.png", "Figure S2.",
        "Electronic and geometric descriptors across the clean cohort (n = 48). (a) Bader charge q(CO₂) versus CO₂ ΔE. (b) Adsorbed ∠OCO versus mean C–O elongation Δd(C–O). (c) Null Spearman rank correlations of scalar electronic descriptors with ΔG(CO₂) and ΔΔG (all |ρ| ≤ 0.28). (d) Full descriptor Spearman correlation matrix.",
        width_in=6.15,
    )
    doc.add_page_break()
    add_figure_page(
        doc, FIG_DIR / "Fig_S3_pareto_and_cr2o3_layers.png", "Figure S3.",
        "Secondary Pareto trade-off and layer-resolved α-Cr₂O₃(0001) electronic structure. (a) Non-dominated uptake-versus-selectivity Pareto frontier across the 16 selective sorbents (8 non-dominated systems). (b) Cr-atom z-resolved 3d DOS(E_F) and local band gaps for R47 AFM clean host versus CO₂-bound state, demonstrating that clean-host metallicity is localized at the unpassivated bottom Cr layer (z = 8.50 Å) and collapses to 0.00 eV⁻¹ everywhere upon CO₂ adsorption.",
        width_in=6.25,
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

    # Strict self-audit for forbidden process/versioning language
    all_text = "\n".join(
        [p.text for p in doc.paragraphs]
        + [c.text for t in doc.tables for r in t.rows for c in r.cells]
    ).lower()
    forbidden = ["revised", "archived", "recorded", "audited", "prior fm", "updated afm", "still running", "internal provenance"]
    audit = {w: all_text.count(w) for w in forbidden}
    print(f"Saved {dl_saved} and {OUT_REPO}")
    print(f"Process-language audit: {audit}")
    print(f"Paragraphs: {len(doc.paragraphs)}, Tables: {len(doc.tables)}, InlineShapes: {len(doc.inline_shapes)}")
    assert all(v == 0 for v in audit.values()), f"Forbidden process language detected: {audit}"


if __name__ == "__main__":
    build_doc()
