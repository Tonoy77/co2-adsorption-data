"""Compute all verified metrics for the AFM manuscript revision from raw on-disk DFT/MLIP/LOBSTER files."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from ase.io import read as read_atoms
from scipy.stats import spearmanr, theilslopes

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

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
AUDIT_DATA = ROOT / "figures" / "individual_reference_style" / "data"

KJ_PER_EV = 96.48533212
OUT_JSON = ROOT / "afm_revision_metrics_20261206.json"


def final_energy_e0_or_toten(outcar_path: Path):
    txt = outcar_path.read_text(errors="ignore")
    e0s = re.findall(r"energy\(sigma->0\)\s*=\s*([-\d.E+]+)", txt)
    totens = re.findall(r"free\s+energy\s+TOTEN\s*=\s*([-\d.E+]+)", txt)
    conv = ("reached required accuracy" in txt) or ("General timing and accounting" in txt)
    return (
        float(e0s[-1]) if e0s else None,
        float(totens[-1]) if totens else None,
        conv,
    )


def find_rank_dir(base: Path, rk: int) -> Path:
    return next(base.glob(f"Rank_{rk:02d}_*"))


def compute_r49_escaped_and_r03_note(baseline_df: pd.DataFrame):
    # Gas references using exact Stage-5 Gas_CO2 / Gas_H2O decks
    gas_co2_oc = S4 / "Gas_CO2" / "OUTCAR"
    _, e_gas_co2, _ = final_energy_e0_or_toten(gas_co2_oc)
    gas_co2_vib_oc = S5_DECKS / "Gas_CO2_vib" / "OUTCAR"
    gas_co2_freqs = parse_vib_outcar(gas_co2_vib_oc)["real_cm1"]
    gas_co2_th = ideal_gas_thermo(parse_poscar(S4 / "Gas_CO2" / "CONTCAR"), gas_co2_freqs, "linear", 2, p_bar=0.0004)

    gas_h2o_oc = S4 / "Gas_H2O" / "OUTCAR"
    _, e_gas_h2o, _ = final_energy_e0_or_toten(gas_h2o_oc)
    gas_h2o_vib_oc = S5_DECKS / "Gas_H2O_vib" / "OUTCAR"
    gas_h2o_freqs = parse_vib_outcar(gas_h2o_vib_oc)["real_cm1"]
    gas_h2o_th = ideal_gas_thermo(parse_poscar(S4 / "Gas_H2O" / "CONTCAR"), gas_h2o_freqs, "nonlinear", 2, p_bar=0.015845)

    # R49 host and h2o (baseline Stage-4 + Stage-5), R49 co2 escaped
    r49_s4 = find_rank_dir(S4, 49)
    r49_s5 = find_rank_dir(S5_DECKS, 49)
    _, e_host, _ = final_energy_e0_or_toten(r49_s4 / "host" / "OUTCAR")
    _, e_h2o, _ = final_energy_e0_or_toten(r49_s4 / "h2o" / "OUTCAR")
    _, e_co2_esc, _ = final_energy_e0_or_toten(CRIT / "r49_co2_escape_relax" / "OUTCAR")
    _, e_co2_orig, _ = final_energy_e0_or_toten(r49_s4 / "co2" / "OUTCAR")

    v_host = parse_vib_outcar(r49_s5 / "host_vib" / "OUTCAR")
    v_h2o = parse_vib_outcar(r49_s5 / "h2o_vib" / "OUTCAR")
    v_co2_orig = parse_vib_outcar(r49_s5 / "co2_vib" / "OUTCAR")
    v_co2_esc = parse_vib_outcar(CRIT / "r49_co2_escape_vib" / "OUTCAR")

    th_co2_esc = compute_dac_free_energy(
        e_co2_esc, e_host, e_gas_co2, v_co2_esc["real_cm1"], v_host["real_cm1"], gas_co2_th
    )
    th_co2_orig = compute_dac_free_energy(
        e_co2_orig, e_host, e_gas_co2, v_co2_orig["real_cm1"], v_host["real_cm1"], gas_co2_th
    )
    th_h2o = compute_dac_free_energy(
        e_h2o, e_host, e_gas_h2o, v_h2o["real_cm1"], v_host["real_cm1"], gas_h2o_th
    )

    row49 = baseline_df.loc[49]
    ddg_esc = round(th_co2_esc["dG_ads_kJ"] - float(row49["dG_H2O"]), 2)
    ddg_recomp_diff = round(th_h2o["dG_ads_kJ"] - float(row49["dG_H2O"]), 2)

    # R03 control note (+0.15 A pushed into a higher secondary basin)
    r03_s4 = find_rank_dir(S4, 3)
    _, e_r03_orig, _ = final_energy_e0_or_toten(r03_s4 / "h2o" / "OUTCAR")
    _, e_r03_esc, _ = final_energy_e0_or_toten(CRIT / "r03_h2o_escape_relax" / "OUTCAR")
    v_r03_esc = parse_vib_outcar(CRIT / "r03_h2o_escape_vib" / "OUTCAR")

    # Completed R13 and R14 CO2 saddle-escape controls
    r13_r14 = {}
    for rk, pfx in ((13, "r13"), (14, "r14")):
        s4_d = find_rank_dir(S4, rk)
        s5_d = find_rank_dir(S5_DECKS, rk)
        _, e_orig_k, _ = final_energy_e0_or_toten(s4_d / "co2" / "OUTCAR")
        _, e_esc_k, conv_k = final_energy_e0_or_toten(CRIT / f"{pfx}_co2_escape_relax" / "OUTCAR")
        v_orig_k = parse_vib_outcar(s5_d / "co2_vib" / "OUTCAR")
        v_esc_k = parse_vib_outcar(CRIT / f"{pfx}_co2_escape_vib" / "OUTCAR")
        r13_r14[f"{pfx}_co2_escape_control"] = {
            "dE_esc_minus_orig_kJ": round((e_esc_k - e_orig_k) * KJ_PER_EV, 2),
            "relax_converged": conv_k,
            "orig_imag_cm1": [round(float(x), 2) for x in v_orig_k["imag_cm1"]],
            "esc_real_count": len(v_esc_k["real_cm1"]),
            "esc_min_real_cm1": round(min(v_esc_k["real_cm1"]), 2),
            "esc_imag_cm1": [round(float(x), 2) for x in v_esc_k["imag_cm1"]],
        }

    return {
        "r49": {
            "orig_imag_cm1": v_co2_orig["imag_cm1"],
            "esc_real_count": len(v_co2_esc["real_cm1"]),
            "esc_imag_cm1": v_co2_esc["imag_cm1"],
            "esc_min_real_cm1": round(min(v_co2_esc["real_cm1"]), 2),
            "dE_elec_orig_recomp_kJ": th_co2_orig["dE_elec_kJ"],
            "dE_elec_esc_kJ": th_co2_esc["dE_elec_kJ"],
            "dZPE_esc_kJ": th_co2_esc["dZPE_kJ"],
            "dH_corr_esc_kJ": th_co2_esc["dH_corr_kJ"],
            "dH_ads_esc_kJ": th_co2_esc["dH_ads_kJ"],
            "dG_corr_esc_kJ": th_co2_esc["dG_corr_kJ"],
            "dG_CO2_orig_baseline_kJ": round(float(row49["dG_CO2"]), 2),
            "dG_CO2_orig_recomp_kJ": th_co2_orig["dG_ads_kJ"],
            "dG_CO2_esc_kJ": th_co2_esc["dG_ads_kJ"],
            "dG_H2O_baseline_kJ": round(float(row49["dG_H2O"]), 2),
            "dG_H2O_recomp_check_kJ": th_h2o["dG_ads_kJ"],
            "ddG_orig_kJ": round(float(row49["ddG_DAC"]), 2),
            "ddG_esc_kJ": ddg_esc,
            "ddG_shift_kJ": round(ddg_esc - float(row49["ddG_DAC"]), 2),
            "h2o_recomp_offset_kJ": ddg_recomp_diff,
        },
        "r03_h2o_plus015_control": {
            "dE_esc_minus_orig_kJ": round((e_r03_esc - e_r03_orig) * KJ_PER_EV, 2),
            "esc_real_count": len(v_r03_esc["real_cm1"]),
            "esc_imag_count": len(v_r03_esc["imag_cm1"]),
            "esc_min_real_cm1": round(min(v_r03_esc["real_cm1"]), 2),
        },
        **r13_r14,
    }


def build_revised_50_table(baseline_df: pd.DataFrame, r49_esc: dict):
    df = baseline_df.copy()
    # Load completed AFM Cr2O3 data for R36, R46, R47, R48
    afm_rem = json.loads((REV / "remaining_completion_20261130" / "afm_vibrational_corrections.json").read_text())
    afm_sys = {int(s["candidate_id"]): s for s in afm_rem["systems"]}
    afm_r47_48 = json.loads((ROOT / "afm_thermochemistry_R47_R48.json").read_text())

    # Update R36 & R46
    for rk in (36, 46):
        rec = afm_sys[rk]
        df.loc[rk, "dE_CO2_Stage4_kJ"] = rec["co2"]["dE_elec_kJ"]
        df.loc[rk, "dE_CO2_5A"] = rec["co2"]["dE_elec_kJ"]
        df.loc[rk, "dH_CO2"] = rec["co2"]["dH_ads_kJ"]
        df.loc[rk, "dG_CO2"] = rec["co2"]["dG_ads_kJ"]
        df.loc[rk, "dE_H2O_Stage4_kJ"] = rec["h2o"]["dE_elec_kJ"]
        df.loc[rk, "dE_H2O_5A"] = rec["h2o"]["dE_elec_kJ"]
        df.loc[rk, "dH_H2O"] = rec["h2o"]["dH_ads_kJ"]
        df.loc[rk, "dG_H2O"] = rec["h2o"]["dG_ads_kJ"]
        df.loc[rk, "ddE_Selectivity_Stage4_kJ"] = round(rec["co2"]["dE_elec_kJ"] - rec["h2o"]["dE_elec_kJ"], 2)
        df.loc[rk, "ddG_DAC"] = rec["ddG_sel_DAC_kJ"]
        df.loc[rk, "dZPE_CO2"] = rec["co2"]["dZPE_kJ"]
        df.loc[rk, "dH_corr_CO2"] = rec["co2"]["dH_corr_kJ"]
        df.loc[rk, "dG_corr_CO2"] = rec["co2"]["dG_corr_kJ"]
        df.loc[rk, "dZPE_H2O"] = rec["h2o"]["dZPE_kJ"]
        df.loc[rk, "dH_corr_H2O"] = rec["h2o"]["dH_corr_kJ"]
        df.loc[rk, "dG_corr_H2O"] = rec["h2o"]["dG_corr_kJ"]
        if rk == 46:
            # R46 AFM used U=3.5 eV cleanly
            df.loc[rk, "Clean_Hamiltonian"] = True

    r47_48_rows = afm_r47_48["systems"]
    for rk in (47, 48):
        rec = r47_48_rows[f"R{rk}"]
        co2 = rec["adsorption"]["co2"]
        h2o = rec["adsorption"]["h2o"]
        df.loc[rk, "dE_CO2_Stage4_kJ"] = round(float(co2["dE_elec_kJ"]), 2)
        df.loc[rk, "dE_CO2_5A"] = round(float(co2["dE_elec_kJ"]), 2)
        df.loc[rk, "dH_CO2"] = round(float(co2["dH_ads_kJ"]), 2)
        df.loc[rk, "dG_CO2"] = round(float(co2["dG_ads_kJ"]), 2)
        df.loc[rk, "dE_H2O_Stage4_kJ"] = round(float(h2o["dE_elec_kJ"]), 2)
        df.loc[rk, "dE_H2O_5A"] = round(float(h2o["dE_elec_kJ"]), 2)
        df.loc[rk, "dH_H2O"] = round(float(h2o["dH_ads_kJ"]), 2)
        df.loc[rk, "dG_H2O"] = round(float(h2o["dG_ads_kJ"]), 2)
        df.loc[rk, "ddE_Selectivity_Stage4_kJ"] = round(float(co2["dE_elec_kJ"]) - float(h2o["dE_elec_kJ"]), 2)
        df.loc[rk, "ddG_DAC"] = round(float(rec["ddG_kJ_mol"]), 2)
        df.loc[rk, "dZPE_CO2"] = round(float(co2["dZPE_kJ"]), 2)
        df.loc[rk, "dH_corr_CO2"] = round(float(co2["dH_corr_kJ"]), 2)
        df.loc[rk, "dG_corr_CO2"] = round(float(co2["dG_corr_kJ"]), 2)
        df.loc[rk, "dZPE_H2O"] = round(float(h2o["dZPE_kJ"]), 2)
        df.loc[rk, "dH_corr_H2O"] = round(float(h2o["dH_corr_kJ"]), 2)
        df.loc[rk, "dG_corr_H2O"] = round(float(h2o["dG_corr_kJ"]), 2)

    # Update R49 escaped CO2
    df.loc[49, "dE_CO2_Stage4_kJ"] = r49_esc["dE_elec_esc_kJ"]
    df.loc[49, "dE_CO2_5A"] = r49_esc["dE_elec_esc_kJ"]
    df.loc[49, "dZPE_CO2"] = r49_esc["dZPE_esc_kJ"]
    df.loc[49, "dH_corr_CO2"] = r49_esc["dH_corr_esc_kJ"]
    df.loc[49, "dH_CO2"] = r49_esc["dH_ads_esc_kJ"]
    df.loc[49, "dG_corr_CO2"] = r49_esc["dG_corr_esc_kJ"]
    df.loc[49, "dG_CO2"] = r49_esc["dG_CO2_esc_kJ"]
    df.loc[49, "ddG_DAC"] = round(r49_esc["dG_CO2_esc_kJ"] - float(df.loc[49, "dG_H2O"]), 2)
    df.loc[49, "ddE_Selectivity_Stage4_kJ"] = round(r49_esc["dE_elec_esc_kJ"] - float(df.loc[49, "dE_H2O_Stage4_kJ"]), 2)

    df["meets_DAC_criteria"] = (df["dG_CO2"] < 0) & (df["ddG_DAC"] < 0)
    return df


def compute_cr2o3_afm_vs_fm():
    rem_dirs = {
        36: ("v6_dd_revision_dft/results/r36_afm_host", "v6_dd_revision_dft/results/r36_afm_co2", "v6_dd_revision_dft/results/r36_afm_h2o"),
        46: ("v6_dd_revision_dft/results/r46_afm_host", "v6_dd_revision_dft/results/r46_afm_co2", "v6_dd_revision_dft/results/r46_afm_h2o"),
        47: ("v6_dd_revision_dft/afm_vibrations_20261129/results/azure_canadacentral_8c/runs/r47_afm_host",
             "v6_dd_revision_dft/afm_vibrations_20261129/results/azure_canadacentral_8c/runs/r47_afm_co2",
             "v6_dd_revision_dft/results/r47_afm_h2o_fullmask"),
        48: ("v6_dd_revision_dft/results/r48_afm_host_fullmask",
             "v6_dd_revision_dft/results/r48_afm_co2",
             "v6_dd_revision_dft/results/r48_afm_h2o"),
    }
    # Check fallback dirs for R47/R48
    out = {}
    for rk, rels in rem_dirs.items():
        s4_dir = find_rank_dir(S4, rk)
        row = {"rank": f"R{rk}", "states": {}}
        for st, afm_rel in zip(("host", "co2", "h2o"), rels):
            fm_oc = s4_dir / st / "OUTCAR"
            afm_dir = ROOT / afm_rel
            if not (afm_dir / "OUTCAR").exists():
                # find in completion results
                cands = list(REV.glob(f"results/r{rk}_afm*{st}*/OUTCAR")) + list(REV.glob(f"afm_fullmask_convergence_20261201/**/r{rk}_*{st}*/OUTCAR"))
                afm_oc = cands[0] if cands else None
            else:
                afm_oc = afm_dir / "OUTCAR"
            _, t_fm, _ = final_energy_e0_or_toten(fm_oc)
            t_afm = final_energy_e0_or_toten(afm_oc)[1] if afm_oc else None
            diff_ev = (t_afm - t_fm) if (t_afm is not None and t_fm is not None) else None
            row["states"][st] = {
                "E_FM_TOTEN_eV": round(t_fm, 6) if t_fm is not None else None,
                "E_AFM_TOTEN_eV": round(t_afm, 6) if t_afm is not None else None,
                "E_AFM_minus_FM_eV": round(diff_ev, 4) if diff_ev is not None else None,
                "E_AFM_minus_FM_kJ": round(diff_ev * KJ_PER_EV, 2) if diff_ev is not None else None,
            }
        out[f"R{rk}"] = row

    # Check DOSCAR at E_F and layer-resolved Cr 3d PDOS for r47_afm_pdos_host and r47_afm_pdos_co2
    pdos_ef = {}
    layer_pdos = {}
    for st in ("host", "co2"):
        fdir = REV / "results" / f"r47_afm_pdos_{st}"
        dcar = fdir / "DOSCAR"
        lines = dcar.read_text().splitlines()
        hdr = lines[5].split()
        nedos, efermi = int(hdr[2]), float(hdr[3])
        rows = [list(map(float, l.split())) for l in lines[6:6 + nedos]]
        best = min(rows, key=lambda r: abs(r[0] - efermi))
        pdos_ef[st] = {
            "e_fermi_eV": round(efermi, 4),
            "DOS_up_at_EF": round(best[1], 3),
            "DOS_dn_at_EF": round(best[2], 3),
            "DOS_total_at_EF": round(best[1] + best[2], 3),
        }
        atoms = read_atoms(str(fdir / "CONTCAR"))
        ns = 2 if len(lines[6].split()) == 5 else 1
        e_arr = np.loadtxt(lines[6:6 + nedos])[:, 0] - efermi
        ef_i = int(np.argmin(np.abs(e_arr)))
        cr_idx = [i for i, a in enumerate(atoms) if a.symbol == "Cr"]
        order = np.argsort([atoms.positions[i, 2] for i in cr_idx])
        cr_rows = []
        for idx_pos in order:
            ci = cr_idx[idx_pos]
            st_l = 6 + nedos + ci * (nedos + 1) + 1
            arr = np.loadtxt(lines[st_l:st_l + nedos])[:, 1:].reshape(nedos, -1, ns)
            d_tot = arr[:, 4:9, :].sum(axis=(1, 2))
            occ = e_arr[(e_arr < 0) & (d_tot > 0.05)]
            unocc = e_arr[(e_arr > 0) & (d_tot > 0.05)]
            gap = float(unocc.min() - occ.max()) if (len(occ) and len(unocc) and d_tot[ef_i] < 0.05) else 0.0
            cr_rows.append({
                "atom": f"Cr{ci+1}",
                "z_A": round(float(atoms.positions[ci, 2]), 2),
                "DOS_d_at_EF": round(float(d_tot[ef_i]), 3),
                "gap_eV": round(gap, 2),
            })
        layer_pdos[st] = cr_rows
    return {
        "afm_vs_fm": out,
        "r47_afm_dos_at_ef": pdos_ef,
        "layer_resolved_pdos": layer_pdos,
        "slab": "alpha-Cr2O3(0001) Cr-terminated 4-Cr-layer (Cr12O18, 3.46-3.60 A thickness)",
    }


def parse_lobster_pair_table(path: Path):
    rows = []
    for l in path.read_text(errors="ignore").splitlines():
        parts = l.split()
        if len(parts) >= 7 and parts[0].isdigit():
            rows.append({
                "idx": int(parts[0]),
                "a": parts[1],
                "b": parts[2],
                "dist": float(parts[3]),
                "val": float(parts[-1]),
            })
    return rows


def parse_spilling(lobsterout_path: Path):
    txt = lobsterout_path.read_text(errors="ignore")
    m = re.search(r"abs\.\s*charge spilling:\s*([\d.]+)%", txt)
    return float(m.group(1)) if m else None


def extract_lobster_suite():
    # Gas CO2
    gas_dir = CRIT / "gas_co2_lobster"
    gas_cohp = parse_lobster_pair_table(gas_dir / "ICOHPLIST.lobster")
    gas_coop = parse_lobster_pair_table(gas_dir / "ICOOPLIST.lobster")
    gas_rec = {
        "spilling_pct": parse_spilling(gas_dir / "lobsterout"),
        "bonds": [
            {"pair": f"{h['a']}–{h['b']}", "dist_A": round(h["dist"], 4), "ICOHP_eV": round(h["val"], 3), "ICOOP_EF": round(p["val"], 3)}
            for h, p in zip(gas_cohp, gas_coop)
        ],
    }

    # CO2-bound directories for new Top-5 + FM R47 reference
    co2_dirs = {
        "R29": LOB_OLD / "lobster_6.0.0_compact" / "lobster_6.0.0" / "rank_29_co2_static",
        "R23": LOB_OLD / "lobster_6.0.0_compact" / "lobster_6.0.0" / "rank_23_co2_static",
        "R49": CRIT / "r49_co2_escaped_lobster",
        "R50": LOB_OLD / "cohp_band_repair" / "cohp_band_repair" / "rank_50_co2_static",
        "R12": CRIT / "r12_co2_lobster",
        "R47_FM": LOB_OLD / "cohp_band_repair" / "cohp_band_repair" / "rank_47_co2_static",
    }

    def elem(lbl):
        return re.match(r"([A-Za-z]+)", lbl).group(1)

    co2_summary = {}
    for rk, d in co2_dirs.items():
        cohp = parse_lobster_pair_table(d / "ICOHPLIST.lobster")
        coop = parse_lobster_pair_table(d / "ICOOPLIST.lobster")
        merged = []
        for h, p in zip(cohp, coop):
            merged.append({**h, "icoop": p["val"], "icohp": h["val"]})
        # Identify C_ads: highest index C with >= 3 O neighbors in [0.9, 1.8] A (the carbonate C!)
        c_atoms = sorted({x["a"] for x in merged if elem(x["a"]) == "C"} | {x["b"] for x in merged if elem(x["b"]) == "C"},
                         key=lambda s: int(re.findall(r"\d+", s)[0]))
        c_ads = None
        for c in reversed(c_atoms):
            o_nbrs = [x for x in merged if {x["a"], x["b"]} != {c} and c in (x["a"], x["b"]) and ("O" in (elem(x["a"]), elem(x["b"]))) and x["dist"] < 1.65]
            if len(o_nbrs) == 3:
                c_ads = c
                break
        if c_ads is None:
            c_ads = c_atoms[-1]
        c_o_bonds = sorted(
            [x for x in merged if c_ads in (x["a"], x["b"]) and elem(x["b"] if x["a"] == c_ads else x["a"]) == "O" and x["dist"] < 1.65],
            key=lambda x: x["dist"],
        )
        # Distinguish C_ads-O_surf vs C-O_ads 1/2 using baseline Slab O count (ZnO has 24 O, ZrO2 has 32 O, Cr2O3 has 18 O? wait check POSCAR or bond lengths!)
        # Actually use exact Metal coordination: M-O_ads connects Metal to one of the two O_ads! And O_surf has lowest O index!
        o_labels = [x["b"] if x["a"] == c_ads else x["a"] for x in c_o_bonds]
        o_surf = min(o_labels, key=lambda s: int(re.findall(r"\d+", s)[0]))
        o_ads_list = sorted([o for o in o_labels if o != o_surf], key=lambda s: int(re.findall(r"\d+", s)[0]))
        c_osurf = next(x for x in c_o_bonds if o_surf in (x["a"], x["b"]))
        c_oads = sorted([x for x in c_o_bonds if o_surf not in (x["a"], x["b"])], key=lambda x: -x["dist"])

        metals = ("Zn", "Zr", "Cr")
        m_oads = []
        for x in merged:
            ea, eb = elem(x["a"]), elem(x["b"])
            if (ea in metals and x["b"] in o_ads_list) or (eb in metals and x["a"] in o_ads_list):
                m_oads.append(x)
        m_oads = sorted(m_oads, key=lambda x: x["dist"])

        # Also check nearest Metal-O_ads distance directly from POSCAR/CONTCAR (including >2.6 A!)
        pos = d / "CONTCAR"
        if not pos.exists() or pos.stat().st_size == 0:
            pos = d / "POSCAR"
        if not pos.exists() and rk.startswith("R") and rk[1:].isdigit():
            pos = find_rank_dir(S4, int(rk[1:])) / "co2" / "CONTCAR"
        elif not pos.exists() and rk == "R47_FM":
            pos = find_rank_dir(S4, 47) / "co2" / "CONTCAR"
        atoms = read_atoms(str(pos))
        syms = atoms.get_chemical_symbols()
        m_indices = [i for i, s in enumerate(syms) if s in metals]
        geom_mo = []
        for oa in o_ads_list:
            oi = int(re.findall(r"\d+", oa)[0]) - 1
            dists = sorted((float(atoms.get_distance(oi, mi, mic=True)), f"{syms[mi]}{mi+1}") for mi in m_indices)
            geom_mo.append({"o_ads": oa, "nearest_M": dists[0][1], "dist_A": round(dists[0][0], 4)})

        co2_summary[rk] = {
            "spilling_pct": parse_spilling(d / "lobsterout"),
            "C_Osurf": {"pair": f"{c_osurf['a']}–{c_osurf['b']}", "dist_A": round(c_osurf["dist"], 4), "ICOOP": round(c_osurf["icoop"], 4), "ICOHP": round(c_osurf["icohp"], 4)},
            "C_Oads_1": {"pair": f"{c_oads[0]['a']}–{c_oads[0]['b']}", "dist_A": round(c_oads[0]["dist"], 4), "ICOOP": round(c_oads[0]["icoop"], 4), "ICOHP": round(c_oads[0]["icohp"], 4)},
            "C_Oads_2": {"pair": f"{c_oads[1]['a']}–{c_oads[1]['b']}", "dist_A": round(c_oads[1]["dist"], 4), "ICOOP": round(c_oads[1]["icoop"], 4), "ICOHP": round(c_oads[1]["icohp"], 4)},
            "M_Oads": [{"pair": f"{x['a']}–{x['b']}", "dist_A": round(x["dist"], 4), "ICOOP": round(x["icoop"], 4), "ICOHP": round(x["icohp"], 4)} for x in m_oads],
            "nearest_M_Oads_geom": geom_mo,
        }

    # H2O-bound LOBSTER for new Top-5 (R29, R23, R49, R50, R12)
    h2o_summary = {}
    for rk in ("R29", "R23", "R49", "R50", "R12"):
        d = CRIT / f"{rk.lower()}_h2o_lobster"
        cohp = parse_lobster_pair_table(d / "ICOHPLIST.lobster")
        coop = parse_lobster_pair_table(d / "ICOOPLIST.lobster")
        merged = [{**h, "icoop": p["val"], "icohp": h["val"]} for h, p in zip(cohp, coop)]
        # Identify H2O oxygen: highest-index O with two O-H bonds < 1.15 A
        o_atoms = sorted({x["a"] for x in merged if elem(x["a"]) == "O"} | {x["b"] for x in merged if elem(x["b"]) == "O"},
                         key=lambda s: int(re.findall(r"\d+", s)[0]))
        o_h2o = o_atoms[-1]
        for o in reversed(o_atoms):
            h_short = [x for x in merged if o in (x["a"], x["b"]) and "H" in (elem(x["a"]), elem(x["b"])) and x["dist"] < 1.15]
            if len(h_short) == 2:
                o_h2o = o
                break
        oh_int = sorted([x for x in merged if o_h2o in (x["a"], x["b"]) and "H" in (elem(x["a"]), elem(x["b"])) and x["dist"] < 1.25], key=lambda x: x["dist"])
        mo_h2o = [x for x in merged if o_h2o in (x["a"], x["b"]) and any(m in (elem(x["a"]), elem(x["b"])) for m in ("Zn", "Zr"))]
        # Nearest metal to H2O O in POSCAR + H-bonds to H2O H
        atoms = read_atoms(str(d / "POSCAR"))
        syms = atoms.get_chemical_symbols()
        oi = int(re.findall(r"\d+", o_h2o)[0]) - 1
        m_dists = sorted((float(atoms.get_distance(oi, mi, mic=True)), f"{syms[mi]}{mi+1}") for mi, s in enumerate(syms) if s in ("Zn", "Zr"))
        # Nearest N-M bond
        nm = [x for x in merged if "N" in (elem(x["a"]), elem(x["b"])) and any(m in (elem(x["a"]), elem(x["b"])) for m in ("Zn", "Zr"))]
        # H-bonds involving the H atoms of H2O
        h_h2o_lbls = [x["b"] if x["a"] == o_h2o else x["a"] for x in oh_int]
        hbonds = [x for x in merged if (x["a"] in h_h2o_lbls or x["b"] in h_h2o_lbls) and o_h2o not in (x["a"], x["b"]) and x["dist"] < 2.2]
        h2o_summary[rk] = {
            "spilling_pct": parse_spilling(d / "lobsterout"),
            "O_h2o": o_h2o,
            "nearest_M_Oh2o_geom": {"M": m_dists[0][1], "dist_A": round(m_dists[0][0], 4)},
            "M_Oh2o_lobster": [{"pair": f"{x['a']}–{x['b']}", "dist_A": round(x["dist"], 4), "ICOOP": round(x["icoop"], 4), "ICOHP": round(x["icohp"], 4)} for x in mo_h2o],
            "O_H_intramol": [{"pair": f"{x['a']}–{x['b']}", "dist_A": round(x["dist"], 4), "ICOOP": round(x["icoop"], 4), "ICOHP": round(x["icohp"], 4)} for x in oh_int],
            "H_bonds": [{"pair": f"{x['a']}–{x['b']}", "dist_A": round(x["dist"], 4), "ICOOP": round(x["icoop"], 4), "ICOHP": round(x["icohp"], 4)} for x in hbonds],
            "N_M_anchor": [{"pair": f"{x['a']}–{x['b']}", "dist_A": round(x["dist"], 4), "ICOOP": round(x["icoop"], 4), "ICOHP": round(x["icohp"], 4)} for x in nm],
        }

    # Compute net |ICOHP| balance (formed surface bonds minus weakened internal CO2 C-O bonds)
    gas_co2_sum = sum(abs(b["ICOHP_eV"]) for b in gas_rec["bonds"])
    net_balance = {}
    for rk in ("R29", "R49", "R23", "R50", "R12"):
        c = co2_summary[rk]
        w = h2o_summary[rk]
        formed = abs(c["C_Osurf"]["ICOHP"]) + sum(abs(x["ICOHP"]) for x in c["M_Oads"])
        co_ads_sum = abs(c["C_Oads_1"]["ICOHP"]) + abs(c["C_Oads_2"]["ICOHP"])
        weakened = gas_co2_sum - co_ads_sum
        w_surf = sum(abs(x["ICOHP"]) for x in w["M_Oh2o_lobster"]) + sum(abs(x["ICOHP"]) for x in w["H_bonds"])
        net_balance[rk] = {
            "co2_formed_eV": round(formed, 2),
            "co2_internal_weakened_eV": round(weakened, 2),
            "co2_net_balance_eV": round(formed - weakened, 2),
            "h2o_surface_eV": round(w_surf, 2),
        }

    return {
        "protocol": {
            "software": "LOBSTER 6.0.0",
            "definition": "spin-summed per-bond ICOHP(E_F) and ICOOP(E_F)",
            "basis": "useRecommendedBasisFunctions (C/N/O: 2s 2p; H: 1s; Zn: 3d 4s; Zr: 4s 4p 4d 5s)",
            "gas_co2_total_ICOHP_eV": round(gas_co2_sum, 3),
        },
        "gas_co2": gas_rec,
        "co2_bound": co2_summary,
        "h2o_bound": h2o_summary,
        "net_icohp_balance": net_balance,
    }


def compute_bootstrap_cis(rev_df: pd.DataFrame, baseline_df: pd.DataFrame):
    """Evaluate all MLIPs and paired bootstrap CIs against UNIFORM AFM DFT targets (rev_df)."""
    pred_csv = REV / "consensus_development_20261130" / "three_model_consensus_selected50.csv"
    df3 = pd.read_csv(pred_csv).set_index("Rank").loc[1:50]

    y_co2 = rev_df.loc[1:50, "dE_CO2_Stage4_kJ"].to_numpy()
    y_h2o = rev_df.loc[1:50, "dE_H2O_Stage4_kJ"].to_numpy()
    y_dde = rev_df.loc[1:50, "ddE_Selectivity_Stage4_kJ"].to_numpy()
    dft = np.column_stack([y_co2, y_h2o, y_dde])

    models = {
        "Selection consensus": np.column_stack([
            baseline_df.loc[1:50, "dE_CO2_SuperCons4_kJ"].to_numpy(),
            baseline_df.loc[1:50, "dE_H2O_SuperCons4_kJ"].to_numpy(),
            baseline_df.loc[1:50, "ddE_Selectivity_SuperCons4_kJ"].to_numpy(),
        ]),
        "3-model mean": np.column_stack([
            df3["consensus_CO2_kJ_mol"].to_numpy(),
            df3["consensus_H2O_kJ_mol"].to_numpy(),
            df3["consensus_selectivity_kJ_mol"].to_numpy(),
        ]),
        "MACE r2SCAN": np.column_stack([
            baseline_df.loc[1:50, "dE_CO2_MH1_r2scan_kJ"].to_numpy(),
            baseline_df.loc[1:50, "dE_H2O_MH1_r2scan_kJ"].to_numpy(),
            baseline_df.loc[1:50, "ddE_MH1_r2scan_kJ"].to_numpy(),
        ]),
        "SevenNet ODAC23": np.column_stack([
            baseline_df.loc[1:50, "dE_CO2_7Net_i12_odac23_kJ"].to_numpy(),
            baseline_df.loc[1:50, "dE_H2O_7Net_i12_odac23_kJ"].to_numpy(),
            (baseline_df.loc[1:50, "dE_CO2_7Net_i12_odac23_kJ"] - baseline_df.loc[1:50, "dE_H2O_7Net_i12_odac23_kJ"]).to_numpy(),
        ]),
        "Orb-v3": np.column_stack([
            baseline_df.loc[1:50, "dE_CO2_Orb_v3_D3_kJ"].to_numpy(),
            baseline_df.loc[1:50, "dE_H2O_Orb_v3_noD3_kJ"].to_numpy(),
            (baseline_df.loc[1:50, "dE_CO2_Orb_v3_D3_kJ"] - baseline_df.loc[1:50, "dE_H2O_Orb_v3_noD3_kJ"]).to_numpy(),
        ]),
        "UMA OMat24": np.column_stack([
            baseline_df.loc[1:50, "dE_CO2_UMA_omat_kJ"].to_numpy(),
            baseline_df.loc[1:50, "dE_H2O_UMA_omat_kJ"].to_numpy(),
            baseline_df.loc[1:50, "ddE_UMA_omatD3_kJ"].to_numpy(),
        ]),
    }

    def avg_precision(scores_neg, y_true_neg):
        pos = y_true_neg < 0
        order = np.argsort(scores_neg)
        tp = np.cumsum(pos[order])
        prec = tp / np.arange(1, len(order) + 1)
        return float(np.sum(prec * pos[order]) / np.sum(pos))

    idx48 = rev_df.index[rev_df["Clean_Hamiltonian"]].to_numpy() - 1
    idx47 = rev_df.index[rev_df["Clean_Hamiltonian"] & (rev_df.index != 7)].to_numpy() - 1

    model_summary = {}
    for mname, arr in models.items():
        err = np.abs(arr - dft)
        model_summary[mname] = {
            "MAE_CO2": round(float(err[:, 0].mean()), 2),
            "MAE_H2O": round(float(err[:, 1].mean()), 2),
            "MAE_ddE": round(float(err[:, 2].mean()), 2),
            "MAE_joint_n50": round(float(err.mean()), 2),
            "MAE_joint_n48": round(float(err[idx48].mean()), 2),
            "MAE_joint_n47": round(float(err[idx47].mean()), 2),
            "MaxAE_CO2": round(float(err[:, 0].max()), 2),
            "MaxAE_H2O": round(float(err[:, 1].max()), 2),
            "MaxAE_ddE": round(float(err[:, 2].max()), 2),
            "AP": round(avg_precision(arr[:, 2], y_dde), 3),
        }

    prec = models["Selection consensus"]
    p3 = models["3-model mean"]
    rng = np.random.default_rng(42)
    n = 50
    B = 10000
    # Consistent sign convention: Selection consensus MINUS 3-model mean for ALL metrics (MAE and AP)
    diffs = {"dMAE_CO2": [], "dMAE_H2O": [], "dMAE_ddE": [], "dMAE_joint": [], "dAP": []}
    for _ in range(B):
        idx = rng.integers(0, n, size=n)
        m_r_co2 = np.mean(np.abs(prec[idx, 0] - y_co2[idx]))
        m_3_co2 = np.mean(np.abs(p3[idx, 0] - y_co2[idx]))
        m_r_h2o = np.mean(np.abs(prec[idx, 1] - y_h2o[idx]))
        m_3_h2o = np.mean(np.abs(p3[idx, 1] - y_h2o[idx]))
        m_r_dde = np.mean(np.abs(prec[idx, 2] - y_dde[idx]))
        m_3_dde = np.mean(np.abs(p3[idx, 2] - y_dde[idx]))
        diffs["dMAE_CO2"].append(m_r_co2 - m_3_co2)
        diffs["dMAE_H2O"].append(m_r_h2o - m_3_h2o)
        diffs["dMAE_ddE"].append(m_r_dde - m_3_dde)
        diffs["dMAE_joint"].append(((m_r_co2 + m_r_h2o + m_r_dde) - (m_3_co2 + m_3_h2o + m_3_dde)) / 3.0)
        if np.sum(y_dde[idx] < 0) > 0:
            diffs["dAP"].append(avg_precision(prec[idx, 2], y_dde[idx]) - avg_precision(p3[idx, 2], y_dde[idx]))

    ci_out = {}
    for k, arr in diffs.items():
        lo, hi = np.percentile(arr, [2.5, 97.5])
        ci_out[k] = {"mean_diff": round(float(np.mean(arr)), 3), "ci95": [round(float(lo), 3), round(float(hi), 3)]}

    # CO2 residual vs DFT slopes (selection artifact & robust exclusion of R20)
    res_co2 = prec[:, 0] - y_co2
    ols_all, int_all = np.polyfit(y_co2, res_co2, 1)
    m_no20 = np.arange(50) != 19
    ols_no20, int_no20 = np.polyfit(y_co2[m_no20], res_co2[m_no20], 1)
    ts = theilslopes(res_co2, y_co2)

    return {
        "n": n,
        "n_clean_afm": int(len(idx48)),
        "n_clean_no_r07": int(len(idx47)),
        "positive_ddE_count": int(np.sum(y_dde < 0)),
        "n_boot": B,
        "target_protocol": "uniform AFM Cr2O3 (R36, R46 U=3.5 eV, R47, R48) + escaped R49",
        "models": model_summary,
        "recorded_consensus": {
            "MAE_CO2": model_summary["Selection consensus"]["MAE_CO2"],
            "MAE_H2O": model_summary["Selection consensus"]["MAE_H2O"],
            "MAE_ddE": model_summary["Selection consensus"]["MAE_ddE"],
            "MAE_joint": model_summary["Selection consensus"]["MAE_joint_n50"],
            "AP": model_summary["Selection consensus"]["AP"],
        },
        "three_model_mean": {
            "MAE_CO2": model_summary["3-model mean"]["MAE_CO2"],
            "MAE_H2O": model_summary["3-model mean"]["MAE_H2O"],
            "MAE_ddE": model_summary["3-model mean"]["MAE_ddE"],
            "MAE_joint": model_summary["3-model mean"]["MAE_joint_n50"],
            "AP": model_summary["3-model mean"]["AP"],
        },
        "paired_diff_selection_minus_3model": ci_out,
        "co2_residual_slopes": {
            "ols_all50": round(float(ols_all), 3),
            "intercept_all50": round(float(int_all), 2),
            "ols_excl_R20": round(float(ols_no20), 3),
            "intercept_excl_R20": round(float(int_no20), 2),
            "theil_sen_all50": round(float(ts.slope), 3),
            "r47_afm_res_kJ": round(float(res_co2[46]), 2),
            "r20_res_kJ": round(float(res_co2[19]), 2),
            "r06_res_kJ": round(float(res_co2[5]), 2),
            "r48_afm_res_kJ": round(float(res_co2[47]), 2),
        },
    }


def compute_bare_oxide_thermo():
    """Exact bare ZnO(10-10) and bare t-ZrO2(101) dG and ddG from completed VASP vibrational decks."""
    _, e_gc, _ = final_energy_e0_or_toten(S4 / "Gas_CO2" / "OUTCAR")
    _, e_gw, _ = final_energy_e0_or_toten(S4 / "Gas_H2O" / "OUTCAR")
    gc_th = ideal_gas_thermo(parse_poscar(S4 / "Gas_CO2" / "CONTCAR"), parse_vib_outcar(S5_DECKS / "Gas_CO2_vib" / "OUTCAR")["real_cm1"], "linear", 2, p_bar=0.0004)
    gw_th = ideal_gas_thermo(parse_poscar(S4 / "Gas_H2O" / "CONTCAR"), parse_vib_outcar(S5_DECKS / "Gas_H2O_vib" / "OUTCAR")["real_cm1"], "nonlinear", 2, p_bar=0.015845)
    f12 = REV / "followup_12h_20261129" / "results"
    vmaps = {
        "bare_zno": {
            "label": "Bare ZnO(10-10)",
            "host": f12 / "azure_canadacentral_8c" / "runs" / "bare_zno_host_vib" / "OUTCAR",
            "co2": f12 / "azure_canadacentral_8c" / "runs" / "bare_zno_co2_vib" / "OUTCAR",
            "h2o": f12 / "azure_eastus2_8c" / "runs" / "bare_zno_h2o_vib" / "OUTCAR",
        },
        "bare_zro2": {
            "label": "Bare t-ZrO2(101)",
            "host": f12 / "azure_canadacentral_8c" / "runs" / "bare_zro2_host_vib" / "OUTCAR",
            "co2": f12 / "azure_eastus2_8c" / "runs" / "bare_zro2_co2_vib" / "OUTCAR",
            "h2o": f12 / "azure_eastus2_8c" / "runs" / "bare_zro2_h2o_vib" / "OUTCAR",
        },
    }
    out = {}
    for key, vm in vmaps.items():
        _, eh, _ = final_energy_e0_or_toten(REV / "results" / f"{key}_host" / "OUTCAR")
        _, ec, _ = final_energy_e0_or_toten(REV / "results" / f"{key}_co2" / "OUTCAR")
        _, ew, _ = final_energy_e0_or_toten(REV / "results" / f"{key}_h2o" / "OUTCAR")
        vh = parse_vib_outcar(vm["host"])
        vc = parse_vib_outcar(vm["co2"])
        vw = parse_vib_outcar(vm["h2o"])
        th_c = compute_dac_free_energy(ec, eh, e_gc, vc["real_cm1"], vh["real_cm1"], gc_th)
        th_w = compute_dac_free_energy(ew, eh, e_gw, vw["real_cm1"], vh["real_cm1"], gw_th)
        out[key] = {
            "label": vm["label"],
            "dE_CO2_kJ": round(th_c["dE_elec_kJ"], 2),
            "dG_CO2_kJ": round(th_c["dG_ads_kJ"], 2),
            "dE_H2O_kJ": round(th_w["dE_elec_kJ"], 2),
            "dG_H2O_kJ": round(th_w["dG_ads_kJ"], 2),
            "ddE_kJ": round(th_c["dE_elec_kJ"] - th_w["dE_elec_kJ"], 2),
            "ddG_kJ": round(th_c["dG_ads_kJ"] - th_w["dG_ads_kJ"], 2),
            "imag_counts": {"host": len(vh["imag_cm1"]), "co2": len(vc["imag_cm1"]), "h2o": len(vw["imag_cm1"])},
            "is_dac_hit": bool((th_c["dG_ads_kJ"] < 0) and (th_c["dG_ads_kJ"] - th_w["dG_ads_kJ"] < 0)),
        }
    return out


def compute_top5_contacts_and_tcross(rev_df: pd.DataFrame):
    """Minimum CO2-modifier distances and exact 400 ppm dG(CO2)=0 crossover temperatures."""
    _, e_gc, _ = final_energy_e0_or_toten(S4 / "Gas_CO2" / "OUTCAR")
    gc_p = parse_poscar(S4 / "Gas_CO2" / "CONTCAR")
    gc_f = parse_vib_outcar(S5_DECKS / "Gas_CO2_vib" / "OUTCAR")["real_cm1"]
    out = {}
    for rk in (29, 49, 23, 50, 12):
        sid = rev_df.loc[rk, "System_ID"]
        co2_pos = (CRIT / "r49_co2_escape_relax" / "CONTCAR") if rk == 49 else (S4 / f"Rank_{rk:02d}_{sid}" / "co2" / "CONTCAR")
        atoms = read_atoms(str(co2_pos))
        syms = np.array(atoms.get_chemical_symbols())
        c_ads = int(np.where(syms == "C")[0][-1])
        o_ads = [int(x) for x in np.where(syms == "O")[0][-2:]]
        co2_idx = [c_ads] + o_ads
        dmat = atoms.get_all_distances(mic=True)
        mod_non_o = [i for i, s in enumerate(syms) if s in ("C", "N", "H") and i != c_ads]
        mod_o = [i for i, s in enumerate(syms) if s == "O" and i not in o_ads and any(dmat[i, j] < 1.6 for j in mod_non_o)]
        mod_idx = sorted(set(mod_non_o + mod_o))
        pairs = sorted((float(dmat[i, j]), f"{syms[i]}{i+1}–{syms[j]}{j+1}") for i in co2_idx for j in mod_idx)

        _, eh, _ = final_energy_e0_or_toten(S4 / f"Rank_{rk:02d}_{sid}" / "host" / "OUTCAR")
        _, ec, _ = final_energy_e0_or_toten((CRIT / "r49_co2_escape_relax" / "OUTCAR") if rk == 49 else (S4 / f"Rank_{rk:02d}_{sid}" / "co2" / "OUTCAR"))
        fh = parse_vib_outcar(S5_DECKS / f"Rank_{rk:02d}_{sid}" / "host_vib" / "OUTCAR")["real_cm1"]
        fc = parse_vib_outcar((CRIT / "r49_co2_escape_vib" / "OUTCAR") if rk == 49 else (S5_DECKS / f"Rank_{rk:02d}_{sid}" / "co2_vib" / "OUTCAR"))["real_cm1"]
        Ts = np.linspace(380, 540, 321)
        dgs = [compute_dac_free_energy(ec, eh, e_gc, fc, fh, ideal_gas_thermo(gc_p, gc_f, "linear", 2, T=float(T), p_bar=0.0004), T=float(T))["dG_ads_kJ"] for T in Ts]
        t_cross = float(Ts[int(np.argmin(np.abs(dgs)))])
        out[f"R{rk}"] = {
            "min_co2_mod_dist_A": round(pairs[0][0], 3),
            "min_co2_mod_pair": pairs[0][1],
            "top3_contacts": [{"pair": lbl, "dist_A": round(d, 3)} for d, lbl in pairs[:3]],
            "T_cross_400ppm_K": round(t_cross, 1),
        }
    return out


def compute_table3_and_nm_and_host_atoms(rev_df: pd.DataFrame):
    ctrl = rev_df[rev_df["Clean_Hamiltonian"]].copy()
    motifs = []
    for mname, sub in ctrl.groupby("co2_class"):
        motifs.append({
            "motif": mname,
            "n": int(len(sub)),
            "mean_angle": round(float(sub["angle_OCO_deg"].mean()), 1),
            "median_angle": round(float(sub["angle_OCO_deg"].median()), 1),
            "mean_dE_CO2": round(float(sub["dE_CO2_Stage4_kJ"].mean()), 2),
            "median_dE_CO2": round(float(sub["dE_CO2_Stage4_kJ"].median()), 2),
            "mean_ddG": round(float(sub["ddG_DAC"].mean()), 2),
            "median_ddG": round(float(sub["ddG_DAC"].median()), 2),
            "iqr_ddG": [round(float(sub["ddG_DAC"].quantile(0.25)), 2), round(float(sub["ddG_DAC"].quantile(0.75)), 2)],
            "mean_q": round(float(sub["q_CO2_e"].mean()), 3),
        })
    carb_no_r07 = ctrl[(ctrl["co2_class"] == "carbamate") & (ctrl.index != 7)]
    carb_note = {
        "carbamate_mean_with_R07": round(float(ctrl[ctrl["co2_class"] == "carbamate"]["ddG_DAC"].mean()), 2),
        "carbamate_mean_without_R07": round(float(carb_no_r07["ddG_DAC"].mean()), 2),
        "carbamate_median_with_R07": round(float(ctrl[ctrl["co2_class"] == "carbamate"]["ddG_DAC"].median()), 2),
        "carbamate_median_without_R07": round(float(carb_no_r07["ddG_DAC"].median()), 2),
    }

    # Exact host_vib shared atoms
    host_atom_audit = {}
    for rk in range(1, 51):
        p = find_rank_dir(S5_DECKS, rk) / "host_vib" / "POSCAR"
        lines = p.read_text().splitlines()
        elems = lines[5].split()
        cnts = [int(x) for x in lines[6].split()]
        syms = [e for e, c in zip(elems, cnts) for _ in range(c)]
        cidx = next(i for i, l in enumerate(lines) if l.strip().lower().startswith(("direct", "cart")))
        free = [f"{s}{i+1}" for i, s in enumerate(syms) if len(lines[cidx + 1 + i].split()) >= 6 and "T" in lines[cidx + 1 + i].split()[3:6]]
        host_atom_audit[f"R{rk:02d}"] = {
            "atoms": free,
            "k": len(free),
            "has_XH": any(a.startswith("H") for a in free),
            "has_N_or_C": any(a.startswith(("N", "C")) for a in free),
        }

    # Exact N-M distances in CO2 and H2O states for Top-5 (R29, R23, R49 [escaped], R50, R12)
    nm_dists = {}
    for rk in (29, 23, 49, 50, 12):
        s4_dir = find_rank_dir(S4, rk)
        res_pair = {}
        for st in ("co2", "h2o"):
            if rk == 49 and st == "co2":
                pos = CRIT / "r49_co2_escape_relax" / "CONTCAR"
            else:
                pos = s4_dir / st / "CONTCAR"
            atoms = read_atoms(str(pos))
            syms = atoms.get_chemical_symbols()
            n_idx = [i for i, s in enumerate(syms) if s == "N"]
            m_idx = [i for i, s in enumerate(syms) if s in ("Zn", "Zr", "Cr")]
            pairs = []
            for ni in n_idx:
                dmin = min((float(atoms.get_distance(ni, mi, mic=True)), f"{syms[ni]}{ni+1}–{syms[mi]}{mi+1}") for mi in m_idx)
                pairs.append({"pair": dmin[1], "dist_A": round(dmin[0], 3)})
            pairs = sorted(pairs, key=lambda x: x["dist_A"])
            res_pair[st] = {"min_dist_A": pairs[0]["dist_A"], "all_N_nearest_M": pairs}
        nm_dists[f"R{rk}"] = res_pair

    # Spearman correlations (n=47 protocol-controlled, using revised AFM + escaped R49)
    specs = {
        "q_CO2_e": "Net q(CO2)",
        "angle_OCO_deg": "Angle OCO",
        "occupied_adsorbate_p_centroid_eV": "p centroid",
        "CO2_minus_host_Fermi_shift_eV": "Delta EF",
    }
    corr_out = {}
    for col, lbl in specs.items():
        r_g, p_g = spearmanr(ctrl[col], ctrl["dG_CO2"])
        r_ddg, p_ddg = spearmanr(ctrl[col], ctrl["ddG_DAC"])
        corr_out[lbl] = {
            "vs_dG_CO2": {"rho": round(float(r_g), 3), "p": round(float(p_g), 4)},
            "vs_ddG": {"rho": round(float(r_ddg), 3), "p": round(float(p_ddg), 4)},
        }

    return {"motifs": motifs, "carbamate_r07_effect": carb_note, "host_atom_audit": host_atom_audit, "nm_distances": nm_dists, "descriptor_spearman_n47": corr_out}


def compute_rank_vs_k(rev_df: pd.DataFrame, r49_ddg_shift: float):
    hs = pd.read_csv(ANALYSIS / "hessian_subspace_by_candidate.csv")
    hits = rev_df[rev_df["meets_DAC_criteria"]].sort_values("ddG_DAC")
    non_cr_hits = [int(r) for r in hits.index if r not in (36, 46, 47, 48)]
    sub = hs[hs["Rank"].isin(non_cr_hits)].copy()
    piv_ddg = sub.pivot(index="Rank", columns="k_host", values="ddG").loc[non_cr_hits]
    # Apply the escaped-R49 CO2 shift consistently across k = 1, 2, 3 so ordering matches Table 4
    if 49 in piv_ddg.index:
        piv_ddg.loc[49] = piv_ddg.loc[49] + r49_ddg_shift
    # Note R03 only has k_host=1,2 (2 shared host atoms); for k<=3 capped ranking, use k=3 if available else max available (k=2 for R03)
    k3_capped = piv_ddg[3].fillna(piv_ddg[2]) if 3 in piv_ddg.columns else piv_ddg[2]
    r_k1 = piv_ddg[1].rank(method="min", ascending=True).astype(int)
    r_k2 = piv_ddg[2].rank(method="min", ascending=True).astype(int)
    r_k3cap = k3_capped.rank(method="min", ascending=True).astype(int)
    rows = []
    for rk in non_cr_hits:
        avail_vals = [float(v) for v in piv_ddg.loc[rk].dropna().values]
        k3_val = piv_ddg.loc[rk, 3] if pd.notna(piv_ddg.loc[rk, 3]) else None
        rows.append({
            "rank_id": f"R{rk:02d}",
            "k1_ddG": round(float(piv_ddg.loc[rk, 1]), 2),
            "k2_ddG": round(float(piv_ddg.loc[rk, 2]), 2),
            "k3_ddG": round(float(k3_val), 2) if k3_val is not None else None,
            "k1_rank": int(r_k1.loc[rk]),
            "k2_rank": int(r_k2.loc[rk]),
            "k3cap_rank": int(r_k3cap.loc[rk]),
            "span_kJ": round(float(max(avail_vals) - min(avail_vals)), 2),
        })
    return rows


def main():
    baseline = pd.read_csv(STORY / "baseline_geometry_and_thermochemistry.csv").set_index("Rank").sort_index()
    edesc = pd.read_csv(AUDIT_DATA / "electronic_descriptors.csv").set_index("Rank")
    for col in ("occupied_adsorbate_p_centroid_eV", "CO2_minus_host_Fermi_shift_eV"):
        if col not in baseline.columns:
            baseline[col] = edesc[col]
    r49_r03 = compute_r49_escaped_and_r03_note(baseline)
    rev_df = build_revised_50_table(baseline, r49_r03["r49"])

    hits_sorted = rev_df[rev_df["meets_DAC_criteria"]].sort_values("ddG_DAC")
    top5_ids = [f"R{int(r):02d}" for r in hits_sorted.index[:5]]
    print("DAC hits:", len(hits_sorted), "Top-5:", top5_ids)
    print("R49 escaped dG_CO2:", r49_r03["r49"]["dG_CO2_esc_kJ"], "ddG:", r49_r03["r49"]["ddG_esc_kJ"])

    cr2o3 = compute_cr2o3_afm_vs_fm()
    lob = extract_lobster_suite()
    boot = compute_bootstrap_cis(rev_df, baseline)
    bare_th = compute_bare_oxide_thermo()
    top5_ct = compute_top5_contacts_and_tcross(rev_df)
    t3_nm_host = compute_table3_and_nm_and_host_atoms(rev_df)
    k_ranks = compute_rank_vs_k(rev_df, r49_r03["r49"]["ddG_shift_kJ"])

    imag_accounting = {
        "total_triplets": 50,
        "clean_initial": 32,
        "initial_with_imag": 18,
        "dac_hits_initial_imag": 5,
        "dac_hits_escaped_to_zero_imag": ["R23 (H2O: 278.48i -> 0 imag; ddG -49.48 -> -26.63 kJ/mol)", "R49 (CO2: 44.05i -> 0 imag; ddG -26.39 -> -29.58 kJ/mol)"],
        "dac_hits_residual_or_baseline": [
            "R03 (H2O: +0.15 A -> 0 imag at +61.12 kJ/mol higher secondary basin; lower baseline retained)",
            "R14 (CO2: 39.52i, 30.10i -> 19.56i cm-1 <50 cm-1 floor; dE = -0.08 kJ/mol)",
            "R13 (CO2: 59.99i -> 47.54i cm-1 <50 cm-1 floor; dE = +0.06 kJ/mol)",
        ],
        "non_hits_with_imag": 13,
    }

    # Save 50-case CSV alongside JSON
    rev_csv = ROOT / "revised_50_afm_and_escaped_r49.csv"
    rev_df.to_csv(rev_csv)

    payload = {
        "r49_escaped_and_r03_control": r49_r03,
        "imaginary_mode_accounting": imag_accounting,
        "bare_oxide_thermochemistry": bare_th,
        "top5_contacts_and_tcross": top5_ct,
        "revised_dac_hits_count": int(len(hits_sorted)),
        "revised_top5_ids": top5_ids,
        "revised_dac_hits": [
            {
                "pos": pos + 1,
                "rank_id": f"R{int(rk):02d}",
                "System_ID": str(row["System_ID"]),
                "co2_class": str(row["co2_class"]),
                "dE_CO2_kJ": round(float(row["dE_CO2_Stage4_kJ"]), 2),
                "dH_CO2_kJ": round(float(row["dH_CO2"]), 2),
                "dG_CO2_kJ": round(float(row["dG_CO2"]), 2),
                "dG_H2O_kJ": round(float(row["dG_H2O"]), 2),
                "ddG_kJ": round(float(row["ddG_DAC"]), 2),
                "q_CO2_e": round(float(row["q_CO2_e"]), 3),
                "angle_OCO_deg": round(float(row["angle_OCO_deg"]), 1),
            }
            for pos, (rk, row) in enumerate(hits_sorted.iterrows())
        ],
        "cr2o3_magnetic_audit": cr2o3,
        "lobster_suite": lob,
        "bootstrap_cis": boot,
        "table3_and_descriptors": t3_nm_host,
        "rank_vs_k_non_cr2o3_hits": k_ranks,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print(f"Saved {OUT_JSON} and {rev_csv}")


if __name__ == "__main__":
    main()
