"""Audit the current reference-panel inputs against local calculation archives.

Reads source calculations only. Writes audit reports and a source-hash manifest
beside the reference figures; does not launch calculations or alter source data.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import traceback

import numpy as np
import pandas as pd
from ase.io import read as read_atoms
from scipy.integrate import trapezoid

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures/individual_reference_style"
STORY = ROOT / "v6_dd_revision_dft/manuscript_revision/story_revision_20261130"
BENCH = ROOT / "v6_dd_revision_dft/consensus_development_20261130"
ANALYSIS = ROOT / "v6_dd_revision_dft/followup_12h_20261129/analysis"
STAGE4 = ROOT / "v6_top50_stage4_dft_results"
VIB = ROOT / "v6_top50_stage5_vib_decks"
PDOS = ROOT / "v6_top50_stage5b_pdos_bader_results"
KJ_PER_EV = 96.48533212
CHECKS = []
READS = set()


def trace_reads(event, args):
    if event != "open" or not isinstance(args[0], str):
        return
    path = Path(args[0])
    if not path.is_absolute():
        path = ROOT / path
    try:
        rel = path.relative_to(ROOT)
    except ValueError:
        return
    mode = args[1]
    if isinstance(mode, str) and not any(c in mode for c in "wax+"):
        if any("quarantined" in part.lower() for part in rel.parts):
            raise RuntimeError(f"Quarantined input requested: {rel}")
        READS.add(path)


sys.addaudithook(trace_reads)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def check(name, passed, **details):
    CHECKS.append({"check": name, "passed": bool(passed), **details})
    print(("PASS " if passed else "FAIL ") + name, flush=True)


def compare(name, actual, expected, tolerance=1e-8):
    actual, expected = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    if actual.shape != expected.shape:
        check(name, False, actual_shape=list(actual.shape), expected_shape=list(expected.shape))
        return
    matches = np.isclose(actual, expected, atol=tolerance, rtol=0, equal_nan=True)
    delta = np.abs(actual - expected)
    finite = delta[np.isfinite(delta)]
    check(name, matches.all(), values=int(actual.size), tolerance=tolerance,
          maximum_absolute_difference=float(finite.max()) if finite.size else 0,
          mismatch_indices=np.argwhere(~matches).tolist()[:30])


def final_toten(path):
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    if "General timing and accounting" not in text:
        raise RuntimeError(f"Incomplete OUTCAR: {path}")
    values = re.findall(r"free\s+energy\s+TOTEN\s*=\s*([-\d.E+]+)", text)
    if not values:
        raise RuntimeError(f"Missing TOTEN: {path}")
    return float(values[-1])


def audit():
    import vasp_analysis as main
    import vasp_analysis as extra
    import vasp_analysis as vib

    master, ready, canonical, _, thermo, _, validation = main.load_all_canonical()
    canonical = canonical.set_index("Rank").sort_index()
    baseline = pd.read_csv(STORY / "baseline_geometry_and_thermochemistry.csv").set_index("Rank").sort_index()
    top = pd.read_csv(STORY / "top5_thermodynamic_descriptors.csv").set_index("Rank")
    check("Baseline identities and complete 50-case rank coverage",
          baseline.index.tolist() == list(range(1, 51))
          and baseline.System_ID.equals(canonical.System_ID))
    for col in [c for c in canonical if pd.api.types.is_numeric_dtype(canonical[c])]:
        compare("Canonical baseline: " + col, baseline[col], canonical[col])
    check("Motif assignments and protocol flags retain the archived classifications",
          baseline.co2_class.equals(canonical.co2_class)
          and baseline.h2o_class.equals(canonical.h2o_class)
          and baseline.index[~baseline.Clean_Hamiltonian].tolist() == [20, 37, 46])

    workers = [*sorted((ROOT / "v6_live_sync").glob("results_v6_*.csv")),
               ROOT / "kaggle_v6_700_unpacked/results_v6_kaggle_700_dedup.csv"]
    archived = pd.concat([pd.read_csv(p) for p in workers], ignore_index=True)
    key = "dE_CO2_MH1_r2scan_kJ"
    joined = master[["System_ID", key]].merge(archived[["System_ID", key]], on="System_ID", suffixes=("_master", "_worker"))
    joined["match"] = np.isclose(joined[key+"_master"], joined[key+"_worker"], rtol=0, atol=1e-8)
    matched_ids = set(joined.loc[joined.match, "System_ID"])
    check("All 1,000 screening heatmap energies match archived worker records",
          set(master.System_ID) == matched_ids, matched=len(matched_ids),
          missing_ids=sorted(set(master.System_ID)-matched_ids))
    check("Screening and readiness counts", len(master) == 1000 and master.System_ID.is_unique
          and master.Slab_ID.nunique() == 20 and master.Modifier_ID.nunique() == 50
          and int(master.H2O_Evaluated.sum()) == 884
          and int(master.dE_CO2_SuperCons4_kJ.notna().sum()) == 409 and len(ready) == 253)
    score_archive = pd.read_csv(ROOT / "v6_live_sync/v6_4lab_scores.csv").drop_duplicates("System_ID", keep="last").set_index("System_ID")
    score_cols = ["dE_CO2_7Net_i12_odac23_kJ", "dE_H2O_7Net_i12_odac23_kJ",
                  "dE_CO2_Orb_v3_D3_kJ", "dE_H2O_Orb_v3_noD3_kJ",
                  "dE_CO2_UMA_omat_kJ", "dE_H2O_UMA_omat_kJ"]
    ids = master.loc[master.dE_CO2_SuperCons4_kJ.notna(), "System_ID"]
    compare("Scored master predictions match archived Stage-2 scores",
            master.set_index("System_ID").loc[ids, score_cols], score_archive.loc[ids, score_cols])

    scored = master.dE_CO2_SuperCons4_kJ.notna()
    eligible = scored & (master.N_Mod > 0) & master.Ready_For_4Lab_Score.eq(True)
    strict = (eligible & master.dE_CO2_SuperCons4_kJ.between(-105, -34)
              & master.ddE_Selectivity_SuperCons4_kJ.le(18) & master.Spread_4Lab_CO2_kJ.le(28))
    wide = (eligible & master.dE_CO2_SuperCons4_kJ.between(-108, -32)
            & master.ddE_Selectivity_SuperCons4_kJ.le(22) & master.Spread_4Lab_CO2_kJ.le(35))
    check("Figure 1a covers all 409 scored cases with disjoint 350/47/12 categories",
          int((scored & ~wide).sum()) == 350 and int(strict.sum()) == 47
          and int((wide & ~strict).sum()) == 12 and not (strict & ~wide).any())
    candidates = master[wide].copy()
    candidates["replayed_score"] = (-abs(candidates.dE_CO2_SuperCons4_kJ + 65)
        - .45*candidates.ddE_Selectivity_SuperCons4_kJ
        - .35*candidates.Spread_4Lab_CO2_kJ
        + np.where(candidates.Win_CO2_Channel.eq("Covalent_Product"), 8, 0))
    candidates = candidates.sort_values("replayed_score", ascending=False)
    selected, counts, seen = [], {}, set()
    for cap in (4, 6):
        for _, row in candidates.iterrows():
            if len(selected) >= 50:
                break
            if row.System_ID in seen or counts.get(row.Slab_ID, 0) >= cap:
                continue
            selected.append(row)
            seen.add(row.System_ID)
            counts[row.Slab_ID] = counts.get(row.Slab_ID, 0) + 1
    replay = pd.DataFrame(selected)
    check("Figure 1a DFT selections reproduce the archived selection order and support caps",
          replay.System_ID.tolist() == baseline.System_ID.tolist())
    compare("Figure 1a selection scores reproduce the archived scores",
            replay.replayed_score, baseline.Final_Rank_Score)

    hits = baseline[(baseline.dG_CO2 < 0) & (baseline.ddG_DAC < 0)].sort_values("ddG_DAC")
    check("DAC selection and lead ordering derive from baseline criteria",
          len(hits) == 15 and hits.index[:5].tolist() == top.index.tolist(),
          lead_ranks=[int(x) for x in top.index])
    for col in [c for c in top if c in baseline and pd.api.types.is_numeric_dtype(top[c])]:
        compare("Top-five source: " + col, top[col], baseline.loc[top.index, col])

    frame = pd.read_csv(ROOT / "v6_top50_for_vasp_dft.csv").set_index("Rank").sort_index()
    columns = {
        "Raw MACE fixed": ("dE_CO2_MH1_r2scan_kJ", "dE_H2O_MH1_r2scan_kJ"),
        "Raw SevenNet": ("dE_CO2_7Net_i12_odac23_kJ", "dE_H2O_7Net_i12_odac23_kJ"),
        "Raw Orb recorded": ("dE_CO2_Orb_v3_D3_kJ", "dE_H2O_Orb_v3_noD3_kJ"),
        "Raw UMA fixed": ("dE_CO2_UMA_omat_kJ", "dE_H2O_UMA_omat_kJ"),
        "Original consensus": ("dE_CO2_SuperCons4_kJ", "dE_H2O_SuperCons4_kJ"),
    }
    model_cols = list(dict.fromkeys(c for pair in columns.values() for c in pair))
    compare("Selected-case model inputs match the screening master by System_ID",
            frame[model_cols], master.set_index("System_ID").loc[frame.System_ID, model_cols])
    predictions = pd.read_csv(BENCH / "all50_predictions.csv")
    for method, cols in columns.items():
        rows = predictions[predictions.method.eq(method)].set_index("Rank").sort_index()
        expected = frame[list(cols)].to_numpy()
        expected = np.column_stack((expected, expected[:, 0]-expected[:, 1]))
        compare("Archived model predictions: " + method,
                rows[["prediction_CO2", "prediction_H2O", "prediction_selectivity"]], expected)
        compare("Model reference energies: " + method,
                rows[["DFT_CO2", "DFT_H2O", "DFT_selectivity"]],
                baseline[["dE_CO2_Stage4_kJ", "dE_H2O_Stage4_kJ", "ddE_Selectivity_Stage4_kJ"]])
    three = pd.read_csv(BENCH / "three_model_consensus_selected50.csv").set_index("Rank").sort_index()
    expected = np.stack([frame[list(columns[k])].to_numpy() for k in ("Raw MACE fixed", "Raw SevenNet", "Raw Orb recorded")]).mean(axis=0)
    compare("Three-model mean reproduced from its archived constituents",
            three[["consensus_CO2_kJ_mol", "consensus_H2O_kJ_mol", "consensus_selectivity_kJ_mol"]],
            np.column_stack((expected, expected[:, 0]-expected[:, 1])))

    gases = {}
    for species, label, geometry, pressure in (("co2", "CO2", "linear", .0004), ("h2o", "H2O", "nonlinear", .015845)):
        folder = STAGE4 / ("Gas_"+label)
        frequencies = vib.parse_vib_outcar(VIB / ("Gas_"+label+"_vib") / "OUTCAR")
        pos = vib.parse_poscar(folder / "CONTCAR")
        gases[species] = {"energy": final_toten(folder / "OUTCAR"),
                          "thermo": vib.ideal_gas_thermo(pos, frequencies["real_cm1"], geometry, 2, p_bar=pressure)}
    floors = pd.read_csv(ANALYSIS / "frequency_floor_by_candidate.csv")
    subspaces = pd.read_csv(ANALYSIS / "hessian_subspace_by_candidate.csv")
    electronic, geometry_rows, thermo_rows, floor_rows, subspace_rows = [], [], [], [], []
    raw_by_rank = {int(x["System"].split("_")[1]): x for x in thermo["systems"]}
    gas_atoms = read_atoms(STAGE4 / "Gas_CO2/CONTCAR")
    gas_c = [a.index for a in gas_atoms if a.symbol == "C"][0]
    gas_co = np.mean([gas_atoms.get_distance(gas_c, a.index) for a in gas_atoms if a.symbol == "O"])

    for rank, row in baseline.iterrows():
        system = f"Rank_{rank:02}_{row.System_ID}"
        energy = {s: final_toten(STAGE4 / system / s / "OUTCAR") for s in ("host", "co2", "h2o")}
        de = [(energy[s]-energy["host"]-gases[s]["energy"])*KJ_PER_EV for s in ("co2", "h2o")]
        electronic.append([*de, de[0]-de[1]])
        atoms = read_atoms(STAGE4 / system / "co2/CONTCAR")
        hess = {s: vib.parse_outcar_hessian_matrix(VIB / system / (s+"_vib/OUTCAR")) for s in energy}
        ph, pc, pw = [hess[s]["poscar"] for s in ("host", "co2", "h2o")]
        mc, ac = vib.build_host_ads_map(ph, pc)
        mw, aw = vib.build_host_ads_map(ph, pw)
        carbon = [i for i in ac if pc["symbols"][i] == "C"]
        oxygen = [i for i in ac if pc["symbols"][i] == "O"]
        if len(carbon) != 1 or len(oxygen) != 2:
            raise RuntimeError(f"Invalid adsorbate identity: {system}")
        c = carbon[0]
        distance = atoms.get_distances(c, oxygen, mic=True)
        angle = atoms.get_angle(oxygen[0], c, oxygen[1], mic=True)
        host_o = [mc[i] for i, sym in enumerate(ph["symbols"]) if sym == "O"]
        co_surface = min(atoms.get_distances(c, host_o, mic=True))
        geometry_rows.append([np.mean(distance), np.mean(distance)-gas_co, angle, co_surface])
        mutual = sorted(i for i in hess["host"]["free_atom_indices"]
                        if mc.get(i) in set(hess["co2"]["free_atom_indices"])
                        and mw.get(i) in set(hess["h2o"]["free_atom_indices"]))

        def project(k):
            mask = vib.select_triplet_matched_active_site_mask(ph, pc, pw, k_host=int(k), allowed_host_indices=mutual)
            kh = mask["selected_host_indices"]
            return {s: vib.parse_outcar_hessian_subblock(hess[s], indices) for s, indices in
                    (("host", kh), ("co2", [mc[i] for i in kh]+ac), ("h2o", [mw[i] for i in kh]+aw))}

        blocks = project(3)
        values = {s: vib.compute_dac_free_energy(energy[s], energy["host"], gases[s]["energy"],
                  blocks[s]["real_cm1"], blocks["host"]["real_cm1"], gases[s]["thermo"]) for s in ("co2", "h2o")}
        thermo_rows.append([values[s][key] for s in ("co2", "h2o") for key in
                            ("dE_elec_kJ", "dZPE_kJ", "dH_ads_kJ", "dG_ads_kJ")])
        compare(f"R{rank:02} thermochemistry JSON reproduced from raw Hessians and energies",
                [values[s][k] for s in values for k in values[s]],
                [raw_by_rank[rank]["matched_k3"][s][k] for s in values for k in values[s]], .011)

        def unrounded_free_energy(species, projected, floor):
            comp = vib.harmonic_vib_thermo(projected[species]["real_cm1"], floor_cm1=float(floor))
            host = vib.harmonic_vib_thermo(projected["host"]["real_cm1"], floor_cm1=float(floor))
            return ((energy[species]-energy["host"]-gases[species]["energy"])*KJ_PER_EV
                    + comp["f_vib_kJ"]-host["f_vib_kJ"]-gases[species]["thermo"]["G_corr_total_kJ"])

        n_shared = len(vib.select_triplet_matched_active_site_mask(
            ph, pc, pw, k_host=3, allowed_host_indices=mutual)["selected_host_indices"])
        for _, record in floors[floors.Rank.eq(rank)].iterrows():
            gc, gw = [unrounded_free_energy(s, blocks, record.floor_cm1) for s in ("co2", "h2o")]
            floor_rows.append(([gc, gw, gc-gw, n_shared]+[len(blocks[s]["imag_cm1"]) for s in blocks],
                               [record.dG_CO2, record.dG_H2O, record.ddG, record.k_host]+[record[s+"_imaginary_count"] for s in blocks]))
        for _, record in subspaces[subspaces.Rank.eq(rank)].iterrows():
            projected = project(record.k_host)
            gc, gw = [unrounded_free_energy(s, projected, 50) for s in ("co2", "h2o")]
            subspace_rows.append(([gc, gw, gc-gw], [record.dG_CO2, record.dG_H2O, record.ddG]))
        if rank % 10 == 0:
            print(f"Recomputed raw inputs for {rank}/50 triplets", flush=True)

    compare("All 150 DFT adsorption/selectivity energy entries versus final raw TOTEN",
            baseline[["dE_CO2_Stage4_kJ", "dE_H2O_Stage4_kJ", "ddE_Selectivity_Stage4_kJ"]], electronic, .011)
    geometry_rows = np.asarray(geometry_rows)
    compare("All 50 DFT geometries: C-O lengths, elongations and O-C-O angles",
            baseline[["d_CO_mean_A", "delta_dCO_A", "angle_OCO_deg"]], geometry_rows[:, :3])
    compare("All 100 adsorption thermochemistry records versus raw Hessian reconstruction",
            baseline[["dE_CO2_5A", "dZPE_CO2", "dH_CO2", "dG_CO2", "dE_H2O_5A", "dZPE_H2O", "dH_H2O", "dG_H2O"]], thermo_rows, .011)
    compare("All frequency-floor values, shared host-atom counts, and projected imaginary-mode counts", *map(list, zip(*floor_rows)), tolerance=1e-7)
    compare("All archived Hessian-subspace sensitivity values", *map(list, zip(*subspace_rows)), tolerance=1e-7)
    recomputed, _ = extra.compute_co2_geom_table(canonical.reset_index())
    compare("All 50 CO2 net Bader charges versus raw ACF.dat and OUTCAR ZVAL",
            baseline.q_CO2_e, recomputed.set_index("Rank").sort_index().q_CO2_e)

    descriptors = []
    for rank, row in baseline.iterrows():
        folder = PDOS / f"Rank_{rank:02}_{row.System_ID}"
        lines = (folder / "co2_pdos/DOSCAR").read_text(errors="replace").splitlines()
        n, ef = int(lines[5].split()[2]), float(lines[5].split()[3])
        ns = 2 if len(lines[6].split()) == 5 else 1
        energies = np.loadtxt(lines[6:6+n])[:, 0]-ef
        host_pos, co2_pos = [vib.parse_poscar(folder / s / "POSCAR") for s in ("host_pdos", "co2_pdos")]
        _, ads = vib.build_host_ads_map(host_pos, co2_pos)
        density = np.zeros(n)
        for site in ads:
            start = 6+n+site*(n+1)+1
            values = np.loadtxt(lines[start:start+n])[:, 1:].reshape(n, -1, ns)
            density += values[:, 1:4, :].sum(axis=(1, 2))
        occupied = (energies >= -10) & (energies <= 0)
        centroid = trapezoid(energies[occupied]*density[occupied], energies[occupied])/trapezoid(density[occupied], energies[occupied])
        with (folder / "host_pdos/DOSCAR").open() as handle:
            for _ in range(5):
                next(handle)
            host_ef = float(next(handle).split()[3])
        descriptors.append([centroid, ef-host_ef])
    saved_desc = pd.read_csv(OUT / "data/electronic_descriptors.csv").set_index("Rank").sort_index()
    compare("All 50 electronic descriptors reproduced from raw DOSCAR projections", saved_desc, descriptors)
    cols = ["dE_CO2_Stage4_kJ", "dG_CO2", "ddG_DAC", "q_CO2_e", "angle_OCO_deg", "delta_dCO_A"]
    corr_input = baseline[baseline.Clean_Hamiltonian][cols].join(saved_desc).dropna()
    check("Spearman matrix uses identical 47 complete protocol-controlled rows", len(corr_input) == 47)
    compare("Exported Spearman matrix versus descriptor recomputation",
            pd.read_csv(OUT / "data/spearman_descriptor_correlations.csv", index_col=0), corr_input.corr(method="spearman"))
    full = pd.read_csv(OUT / "data/full_50_triplets.csv").set_index("Rank").sort_index()
    full_cols = ["dE_CO2_Stage4_kJ", "dE_H2O_Stage4_kJ", "dG_CO2", "dG_H2O", "ddG_DAC"]
    compare("Exported 50-triplet CSV energies and descriptors",
            full[full_cols+list(saved_desc)], baseline[full_cols].join(saved_desc))
    check("Full triplet CSV retains 250 finite archived energies and all 50 identities",
          full.index.tolist() == list(range(1, 51))
          and np.isfinite(full[full_cols].to_numpy()).all()
          and full.System_ID.tolist() == baseline.System_ID.tolist())

    bond = pd.read_csv(OUT / "data/bond_resolved_coop.csv")
    check("COOP missing channels remain absent rather than filled",
          bond.groupby("Rank").size().to_dict() == {23: 5, 29: 5, 47: 5, 49: 4, 50: 4})
    for rank, rows in bond.groupby("Rank"):
        branch = "cohp_band_repair/cohp_band_repair" if rank in (47, 49, 50) else "lobster_6.0.0_compact/lobster_6.0.0"
        folder = ROOT / "v6_dd_revision_dft/lobster_top5_prerequisites_20261130/results" / branch / f"rank_{rank:02}_co2_static"
        lines = (folder / "COOPCAR.lobster").read_text().splitlines()
        nb, ns, ne = map(int, lines[1].split()[:3])
        channels = {frozenset(map(int, re.findall(r"[A-Za-z]+(\d+)", line.split("(")[0]))): j
                    for j, line in enumerate(lines[3:nb+2], 1)}
        values = np.loadtxt(lines[2+nb:2+nb+ne])
        spin = values[:, 1::2].reshape(ne, ns, nb)
        compare(f"R{rank:02} COOP average agrees with the recorded bond channels",
                spin[:, :, 0], spin[:, :, 1:].mean(axis=2), 1.1e-5)
        geometry_path = folder / "POSCAR"
        if not geometry_path.is_file():
            geometry_path = ROOT / "v6_dd_revision_dft/lobster_top5_prerequisites_20261130/decks" / folder.name / "POSCAR"
        atoms = read_atoms(geometry_path)
        integrated = {}
        for line in (folder / "ICOOPLIST.lobster").read_text().splitlines():
            fields = line.split()
            if fields and fields[0].isdigit():
                key = frozenset(int(re.search(r"\d+", x)[0]) for x in fields[1:3])
                integrated[key] = sum(float(x) for x in fields[-ns:])
        actual, expected, distances, calculated_distances = [], [], [], []
        for _, row in rows.iterrows():
            key = frozenset(map(int, re.findall(r"\d+", row.Pair)))
            curve, energy = spin[:, :, channels[key]].sum(axis=1), values[:, 0]
            x = np.r_[energy[energy < 0], 0]
            y = np.r_[curve[energy < 0], np.interp(0, energy, curve)]
            negative = trapezoid(np.maximum(-y, 0), x)/trapezoid(np.abs(y), x)
            i, j = sorted(key)
            actual.append([row.ICOOP_EF, row.Negative_overlap_fraction_Emin_to_EF])
            expected.append([integrated[key], negative])
            distances.append(row.Distance_A)
            calculated_distances.append(atoms.get_distance(i-1, j-1, mic=True))
        compare(f"R{rank:02} COOP descriptors versus raw COOPCAR and ICOOPLIST", actual, expected)
        compare(f"R{rank:02} rounded COOP distances match the associated geometry",
                distances, calculated_distances, .008)

    control = load_json(ROOT / "v6_dd_revision_dft/manuscript_revision/revision_control_provenance.json")
    for rec in control["rows"]:
        if rec["prefix"] not in ("bare_zno", "bare_zro2", "bare_cr2o3_afm"):
            continue
        eh, ec, ew = [final_toten(p) for p in rec["sources"]]
        expected = ((ec-eh-gases["co2"]["energy"])-(ew-eh-gases["h2o"]["energy"]))*KJ_PER_EV
        compare("Bare-support selectivity: "+rec["prefix"], [rec["ddE_kJ_mol"]], [expected], .001)

    wave1 = ROOT / "v6_option1_reviewer_validation/wave1_results"

    def selectivity(energies, gas_energies=None):
        ref = gas_energies or {s: gases[s]["energy"] for s in gases}
        return ((energies["co2"]-energies["host"]-ref["co2"])
                -(energies["h2o"]-energies["host"]-ref["h2o"]))*KJ_PER_EV

    def canonical_energies(rank):
        system = f"Rank_{rank:02}_{baseline.loc[rank, 'System_ID']}"
        return {s: final_toten(STAGE4 / system / s / "OUTCAR") for s in ("host", "co2", "h2o")}

    old_water = final_toten(ROOT / "backups/pre_option1_rank23_fix/stage4_dft_h2o/OUTCAR")
    old23 = canonical_energies(23)
    old23["h2o"] = old_water
    new23 = canonical_energies(23)
    saddle = validation["suite_a_saddle_escape"]
    compare("R23 saddle-escape electronic selectivity shift versus raw OUTCARs",
            [saddle["post_fix_plus_branch"]["ads_kJ"]["ddE_kJ"]-saddle["pre_fix"]["ads_kJ"]["ddE_kJ"]],
            [selectivity(new23)-selectivity(old23)], .011)
    afm = {s: final_toten(wave1 / f"rank47_afm_{s}/OUTCAR") for s in ("host", "co2", "h2o")}
    compare("R47 AFM selectivity and FM-to-AFM shift versus raw OUTCARs",
            [validation["suite_b_afm_cr2o3"]["afm_toten_kJ"]["ddE_kJ"],
             validation["suite_b_afm_cr2o3"]["delta_AFM_minus_FM_toten_kJ"]["ddE_kJ"]],
            [selectivity(afm), selectivity(afm)-selectivity(canonical_energies(47))], .011)
    for suite, job, field in (("suite_c_vacuum_6A", "vac6", "delta_vac6_minus_orig_kJ"),
                              ("suite_d_lreal_false", "lrealF", "delta_lrealF_minus_auto_kJ")):
        for label, rec in validation[suite].items():
            rank = int(label.split("_")[1])
            energies = {s: final_toten(wave1 / f"rank{rank}_{job}_{s}/OUTCAR") for s in ("host", "co2", "h2o")}
            parent = old23 if rank == 23 else canonical_energies(rank)
            compare(f"{label} {job} numerical sensitivity versus raw OUTCARs",
                    [rec[field]["ddE_kJ"]], [selectivity(energies)-selectivity(parent)], .011)
    r29 = load_json(ROOT / "v6_dd_revision_dft/remaining_completion_20261130/R29_completed_numerical_controls.json")
    r29_job_files = {}
    for archive in ("followup_12h_20261129", "remaining_completion_20261130"):
        for path in (ROOT / "v6_dd_revision_dft" / archive / "results").glob("*/runs/*/OUTCAR"):
            r29_job_files.setdefault(path.parent.name, []).append(path)

    def r29_energy(job):
        candidates = r29_job_files.get(job, [])
        if len(candidates) != 1:
            raise RuntimeError(f"Expected one raw R29 job {job}; found {candidates}")
        return final_toten(candidates[0])

    for rec in r29:
        jobs = rec["source_jobs"]
        energies = {s: r29_energy(jobs[s]) for s in ("host", "co2", "h2o")}
        ref = {s: r29_energy(jobs["gas_"+s]) for s in gases}
        compare("R29 "+rec["variant"]+" selectivity versus its matched raw references",
                [rec["ddE_kJ_mol"]], [selectivity(energies, ref)], .001)

    raw_thermo = pd.DataFrame(thermo_rows, index=baseline.index)
    raw_thermo.columns = ["ec", "zpec", "hc", "gc", "ew", "zpew", "hw", "gw"]
    raw_hits = raw_thermo[(raw_thermo.gc < 0) & (raw_thermo.gc < raw_thermo.gw)]
    decision = pd.read_csv(OUT / "data/dac_decision_points.csv").set_index("Rank").sort_index()
    compare("Figure 4b: 50 paired free-energy points and selectivity versus raw Hessians",
            decision[["dG_CO2", "dG_H2O", "ddG_DAC"]],
            raw_thermo.assign(ddg=raw_thermo.gc-raw_thermo.gw)[["gc", "gw", "ddg"]], .021)
    check("Figure 4b: DAC criteria select the same 15 candidates on the raw reconstruction",
          set(decision.index[decision.meets_DAC_criteria]) == set(raw_hits.index) == set(hits.index)
          and decision.Clean_Hamiltonian.equals(baseline.Clean_Hamiltonian)
          and decision.System_ID.equals(baseline.System_ID))

    floors_index = ["Rank", "floor_cm1"]
    plotted_ranks = pd.read_csv(OUT / "data/archived_frequency_floor_ranks.csv").set_index(floors_index).sort_index()
    expected_floors = floors[floors.Rank.isin(raw_hits.index)].set_index(floors_index).sort_index()
    raw_floors = pd.DataFrame([pair[0][:4] for pair in floor_rows],
                             index=floors.sort_values("Rank", kind="stable").set_index(floors_index).index,
                             columns=["gc", "gw", "ddg", "k_host"]).loc[expected_floors.index]
    compare("Figure 7a: all 60 free-energy triplets versus raw floor recalculations",
            plotted_ranks[["dG_CO2", "dG_H2O", "ddG"]], raw_floors[["gc", "gw", "ddg"]], 1e-7)
    compare("Figure 7a: each floor variant retains its actual matched host-atom count",
            plotted_ranks.k_host, raw_floors.k_host, 0)
    expected_ranks = raw_floors.groupby(level="floor_cm1").ddg.apply(
        lambda group: pd.Series([1+sum(group < value) for value in group], index=group.index)
    ).droplevel(0).sort_index()
    check("Figure 7a: 15 candidates remain DAC-eligible at each of the four frequency floors",
          plotted_ranks.index.equals(expected_floors.index)
          and set(plotted_ranks.index.get_level_values("floor_cm1")) == {25, 50, 75, 100}
          and len(plotted_ranks) == 60
          and (raw_floors.gc < 0).all() and (raw_floors.ddg < 0).all()
          and bool(plotted_ranks.meets_DAC_criteria.all()))
    compare("Figure 7a: selectivity ranks reproduce all 60 plotted rank cells",
            plotted_ranks.selectivity_rank, expected_ranks, 0)

    pareto = pd.read_csv(OUT / "data/nominal_dac_pareto.csv").set_index("Rank").sort_index()
    raw_hits = raw_hits.loc[pareto.index]
    compare("Figure 7d: all 15 enthalpy and selectivity coordinates versus raw thermochemistry",
            pareto[["abs_dH_CO2", "ddG_DAC"]],
            np.column_stack((raw_hits.hc.abs(), raw_hits.gc-raw_hits.gw)), .021)
    expected_front = set()
    coordinates = dict(zip(raw_hits.index, zip(raw_hits.hc.abs(), raw_hits.gc-raw_hits.gw)))
    for rank, (enthalpy, selectivity_value) in coordinates.items():
        if not any(other != rank and other_h <= enthalpy and other_g <= selectivity_value
                   and (other_h < enthalpy or other_g < selectivity_value)
                   for other, (other_h, other_g) in coordinates.items()):
            expected_front.add(rank)
    check("Figure 7d: raw values produce the same nominal nondominated set",
          set(pareto.index[pareto.nondominated]) == expected_front and set(pareto.index) == set(hits.index),
          nondominated_ranks=sorted(int(r) for r in expected_front))
    return {"screening_rows": len(master), "DFT_triplets": len(baseline),
            "screening_scored": int(scored.sum()), "strict_pool": int(strict.sum()),
            "wide_pool": int(wide.sum()), "full_triplet_energy_cells": int(full[full_cols].size),
            "baseline_DAC_candidates": len(hits), "archived_floor_rank_cells": len(plotted_ranks),
            "nominal_Pareto_candidates": len(expected_front),
            "DFT_stage4_states_including_gases": 152, "lead_ranks": [int(x) for x in top.index],
            "frequency_floor_rows": len(floors), "hessian_subspace_rows": len(subspaces),
            "COOP_channels": len(bond), "correlation_rows": len(corr_input)}


def main():
    summary, fatal = {}, None
    try:
        summary = audit()
        verified = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--verify-exports"],
                                  cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
        check("All figure PNGs and companion exports reproduce from the current plotting code",
              verified.returncode == 0, output=verified.stdout, errors=verified.stderr)
        summary["PNG_exports"] = len(list(OUT.glob("fig*/*.png")))
        figures = {p.relative_to(OUT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in sorted(OUT.glob("fig*/*.png"))}
        export_report = {"status": "PASS" if verified.returncode == 0 else "FAIL",
                         "PNG_count": len(figures), "verification": verified.stdout,
                         "errors": verified.stderr, "png_sha256": figures}
        (OUT / "figure_export_verification.json").write_text(
            json.dumps(export_report, indent=2)+"\n", encoding="utf-8")
    except Exception:
        fatal = traceback.format_exc()
        check("Audit completed without an unhandled input/processing error", False, traceback=fatal)
    inputs = []
    sources = READS | set(OUT.glob("fig*/*.png"))
    sources.update(ROOT / name for name in ("plot_full_figure_plan.py", "export_reference_panels.py",
                                            "metallic_structure_render.py", Path(__file__).name))
    for path in sorted(sources):
        if not path.is_file() or path.suffix.lower() in (".pyc", ".jpg"):
            continue
        digest = hashlib.file_digest(path.open("rb"), "sha256").hexdigest()
        inputs.append({"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size, "sha256": digest})
    failed = [x for x in CHECKS if not x["passed"]]
    report = {"generated_utc": datetime.now(timezone.utc).isoformat(),
              "status": "PASS" if not failed else "FAIL", "summary": summary,
              "checks": CHECKS, "input_manifest": inputs,
              "scope": "Local-file consistency and raw-output reconstruction; not external authentication of original calculations.",
              "assumptions": [
                  "Figures 4b and 7d use archived baseline thermochemistry. Figure 7a shows sensitivity to four archived real-mode frequency floors.",
                  "Calibrated joint free-energy and enthalpy errors were unavailable. The DAC classifications and Pareto membership apply to the evaluated reference protocol.",
                  "Figure 3's random-selection range is an analytical hypergeometric reference within the DFT-selected 50.",
                  "S1g is Gaussian-smoothed projected normal-mode density, not calculated IR intensity.",
                  "S1h and 5c are RRHO/ideal-gas evaluations using archived Hessians, a 50 cm^-1 real-mode floor, and specified gas pressures.",
                  "S2e shows deterministic modifier-builder starting conformers, not additional DFT-relaxed geometries.",
              ],
              "limits": [
                  "Archived MLIP records were checked; model checkpoints were not rerun or independently authenticated.",
                  "Raw Hessian reconstructions use the project's existing projection and thermochemistry routines.",
                  "Missing gas, water and AFM COOP channels were not inferred or filled.",
                  "AFM, vacuum, projector and R29 control energies were checked against raw files; agreement does not independently establish convergence or physical accuracy.",
              ]}
    (OUT / "data_provenance_audit.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    lines = ["# Reference-figure data provenance audit", "", f"Status: **{report['status']}**", "",
             f"Checks passed: {len(CHECKS)-len(failed)}/{len(CHECKS)}. Hashed input files: {len(inputs)}.", "",
             report["scope"], "", "## Scope", "", *[f"- {k}: {v}" for k, v in summary.items()],
             "", "## Explicit model assumptions", "", *["- "+x for x in report["assumptions"]],
             "", "## Limits", "", *["- "+x for x in report["limits"]],
             "", "## Checks", "", *[f"- {'PASS' if x['passed'] else 'FAIL'}: {x['check']}" for x in CHECKS],
             "", "Full tolerances, differences, failures and SHA-256 input hashes are in `data_provenance_audit.json`."]
    (OUT / "DATA_PROVENANCE_AUDIT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "checks": len(CHECKS), "failed": len(failed), "hashed_inputs": len(inputs)}), flush=True)
    return 1 if failed else 0


def verify_exports():
    """Compare a fresh render and its companion files without rewriting the delivered exports."""
    from io import BytesIO
    import os
    import runpy
    from unittest.mock import patch
    from matplotlib.figure import Figure
    from matplotlib.collections import PathCollection
    from matplotlib.container import ErrorbarContainer
    from matplotlib.patches import Ellipse
    from PIL import Image

    rendered, companion = set(), set()
    savefig = Figure.savefig
    export_csv = pd.DataFrame.to_csv
    write_text = Path.write_text
    unlink = Path.unlink

    def verify_png(fig, file, *args, **kwargs):
        path = Path(file)
        payload = BytesIO()
        savefig(fig, payload, *args, format="png", **kwargs)
        assert path.read_bytes() == payload.getvalue(), f"PNG does not reproduce: {path.name}"
        panel = next(ax for ax in fig.axes if ax.get_visible())
        if path.name == "Figure_4b.png":
            data = pd.read_csv(OUT / "data/dac_decision_points.csv")
            groups = {
                "Outside DAC window": data[data.Clean_Hamiltonian & ~data.meets_DAC_criteria],
                "Protocol flagged": data[~data.Clean_Hamiltonian],
                "Meets both criteria": data[data.meets_DAC_criteria].sort_values("ddG_DAC"),
            }
            for artist in panel.collections:
                if isinstance(artist, PathCollection):
                    expected = groups.pop(artist.get_label())[["dG_CO2","dG_H2O"]]
                    np.testing.assert_allclose(artist.get_offsets(), expected, atol=1e-10, rtol=0)
            assert not groups and not any(isinstance(p, Ellipse) for p in panel.patches)
        elif path.name == "Figure_7a.png":
            data = pd.read_csv(OUT / "data/archived_frequency_floor_ranks.csv")
            ranks = [int(t.get_text()[1:]) for t in panel.get_yticklabels()]
            expected = data.pivot(index="Rank", columns="floor_cm1", values="selectivity_rank").loc[ranks]
            np.testing.assert_array_equal(panel.images[0].get_array(), expected.to_numpy())
            assert [t.get_text() for t in panel.get_xticklabels()] == ["25", "50", "75", "100"]
        elif path.name == "Figure_7d.png":
            data = pd.read_csv(OUT / "data/nominal_dac_pareto.csv")
            groups = {"Dominated candidate": data[~data.nondominated], "Nominal Pareto set": data[data.nondominated]}
            for artist in panel.collections:
                if isinstance(artist, PathCollection):
                    expected = groups.pop(artist.get_label())[["abs_dH_CO2","ddG_DAC"]]
                    np.testing.assert_allclose(artist.get_offsets(), expected, atol=1e-10, rtol=0)
            assert not groups and not any(isinstance(c, ErrorbarContainer) for c in panel.containers)
        with Image.open(payload) as image:
            assert image.size in {(2007, 2598), (4015, 2598)}, path.name
            assert all(abs(d-600)<.01 for d in image.info["dpi"]), path.name
        for ax in fig.axes:
            if ax.get_visible():
                strings = [t.get_text() for t in [*ax.texts, *ax.get_xticklabels(), *ax.get_yticklabels()]]
                strings.extend(t.get_text() for legend in ax.findobj(match=lambda o: type(o).__name__ == "Legend")
                               if legend.get_visible() for t in legend.get_texts())
                assert all("R23*" not in text for text in strings), path.name
        rendered.add(path)

    def verify_csv(frame, file=None, *args, **kwargs):
        if isinstance(file, Path) and file.is_relative_to(OUT):
            payload = export_csv(frame, None, *args, **kwargs).replace("\r\n", "\n")
            assert payload == file.read_text(encoding="utf8"), f"CSV does not reproduce: {file.name}"
            companion.add(file)
            return
        return export_csv(frame, file, *args, **kwargs)

    def verify_text(path, text, *args, **kwargs):
        if path == OUT / "Figure_Descriptions.txt":
            assert path.read_text(encoding="utf8") == text, "Figure descriptions do not reproduce"
            companion.add(path)
            return len(text)
        return write_text(path, text, *args, **kwargs)

    def protect_output(path, *args, **kwargs):
        assert not path.is_relative_to(OUT), f"Stale export: {path.name}"
        return unlink(path, *args, **kwargs)

    os.environ.pop("CO2_FIGURE_GROUPS", None)
    with (patch.object(Figure, "savefig", verify_png), patch.object(pd.DataFrame, "to_csv", verify_csv),
          patch.object(Path, "write_text", verify_text), patch.object(Path, "unlink", protect_output)):
        runpy.run_path(str(ROOT / "plot_full_figure_plan.py"), run_name="__main__")
    assert rendered == set(OUT.glob("fig*/*.png")) and len(rendered) == 47
    assert companion == set((OUT / "data").glob("*.csv")) | {OUT / "Figure_Descriptions.txt"}
    print(f"Compared {len(rendered)} PNGs byte-for-byte and verified {len(companion)} companion files.")
    return 0


if __name__ == "__main__":
    sys.exit(verify_exports() if "--verify-exports" in sys.argv else main())
