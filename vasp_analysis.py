"""Local parsers and thermochemistry for deposited VASP and Bader outputs."""
from pathlib import Path
import os
import math
import re
import json

import numpy as np
import pandas as pd

ROOT = str(Path(__file__).resolve().parent)
STAGE4_ARC = os.path.join(ROOT, "v6_top50_stage4_dft_results")
STAGE5_DECKS = os.path.join(ROOT, "v6_top50_stage5_vib_decks")


KB_J = 1.380649e-23


H_J_S = 6.62607015e-34


NA = 6.02214076e23


R_KJ = KB_J * NA / 1000.0


KB_EV = 8.617333262145e-5


C_CM_S = 2.99792458e10


H_EV_S = 4.135667696e-15


HC_EV_CM = H_EV_S * C_CM_S


KJ_PER_EV = 96.48533212


AMU_TO_KG = 1.66053906660e-27


ATOMIC_MASSES = {
    "H": 1.00794,
    "C": 12.0107,
    "N": 14.0067,
    "O": 15.9994,
    "P": 30.973762,
    "S": 32.065,
}


METAL_OR_SEMIMETAL = {"Si", "Ti", "Zr", "Ce", "Mg", "Zn", "Al", "Fe", "Cr", "Ni", "Sn"}


ORGANIC_NON_H = {"C", "N", "P", "S"}


DEFAULT_T_K = 298.15


DAC_P_CO2_BAR = 4.0e-4


DAC_P_H2O_50RH_BAR = 0.5 * 0.03169


LOW_FREQ_FLOOR_CM = 50.0


def parse_poscar(path):
    """Parse VASP 5 POSCAR/CONTCAR preserving exact species order and optional Selective flags."""
    lines = [ln.rstrip("\r\n") for ln in open(path, "r", encoding="utf-8", errors="ignore")]
    comment = lines[0].strip()
    scale = float(lines[1].split()[0])
    cell = np.array([[float(x) for x in lines[i].split()[:3]] for i in (2, 3, 4)], dtype=float) * scale
    elems = lines[5].split()
    counts = [int(x) for x in lines[6].split()]
    n_tot = sum(counts)

    idx = 7
    has_selective = lines[idx].strip().lower().startswith("s")
    if has_selective:
        idx += 1
    coord_mode = lines[idx].strip()
    is_direct = coord_mode.lower().startswith("d")
    idx += 1

    symbols = []
    for el, cnt in zip(elems, counts):
        symbols.extend([el] * cnt)

    coords = np.zeros((n_tot, 3), dtype=float)
    flags = []
    for a in range(n_tot):
        toks = lines[idx + a].split()
        coords[a] = [float(toks[0]), float(toks[1]), float(toks[2])]
        if has_selective and len(toks) >= 6:
            flags.append((toks[3] == "T", toks[4] == "T", toks[5] == "T"))
        else:
            flags.append((True, True, True))

    return {
        "comment": comment,
        "cell": cell,
        "elems": elems,
        "counts": counts,
        "symbols": symbols,
        "is_direct": is_direct,
        "coords": coords,
        "flags": flags,
    }


def mic_distance(cell, is_direct, c_i, c_j):
    """Minimum-image Euclidean distance in Angstrom under 3D periodic boundary conditions."""
    if is_direct:
        df = (c_i - c_j) - np.round(c_i - c_j)
        dv = df @ cell
    else:
        inv_cell = np.linalg.inv(cell)
        df = ((c_i - c_j) @ inv_cell)
        df = df - np.round(df)
        dv = df @ cell
    return float(np.linalg.norm(dv))


def build_host_ads_map(host_poscar, ads_poscar):
    """
    Map every atom in `host_poscar` 1:1 to its counterpart in `ads_poscar` by element-block order,
    returning `(host_to_ads_dict, unmatched_ads_indices)`.
    Stage-4 complex POSCARs append CO2 (C, O, O) or H2O (O, H, H) at the end of each element block.
    """
    h_by_el = {}
    for hi, sym in enumerate(host_poscar["symbols"]):
        h_by_el.setdefault(sym, []).append(hi)
    a_by_el = {}
    for ai, sym in enumerate(ads_poscar["symbols"]):
        a_by_el.setdefault(sym, []).append(ai)

    h_to_a = {}
    used_a = set()
    for el, h_list in h_by_el.items():
        a_list = a_by_el.get(el, [])
        if len(a_list) < len(h_list):
            raise ValueError(f"Element {el} count mismatch: host={len(h_list)} > ads={len(a_list)}")
        for hi, ai in zip(h_list, a_list[: len(h_list)]):
            h_to_a[hi] = ai
            used_a.add(ai)

    ads_only = [ai for ai in range(len(ads_poscar["symbols"])) if ai not in used_a]
    return h_to_a, ads_only


def select_triplet_matched_active_site_mask(host_poscar, co2_poscar, h2o_poscar, k_host=3, allowed_host_indices=None):
    """
    Select a stoichiometry-matched active-site partial Hessian mask across `(host, co2, h2o)`:
      - Guarantees exact 1:1 host-atom identity (`N_free(co2) == N_free(h2o) == N_free(host) + 3`),
        eliminating spurious unmatched-lattice-oxygen modes.
      - From Stage-4-free non-metal host atoms (`allowed_host_indices` if supplied), selects the
        `k_host` reactive binding-pocket atoms closest to CO2 and H2O by alternating closest-to-CO2,
        closest-to-H2O, and then min(d_CO2, d_H2O).
    Returns dict with `selected_host_indices`, `flags_host`, `flags_co2`, `flags_h2o`, and diagnostics.
    """
    h2c, ads_c = build_host_ads_map(host_poscar, co2_poscar)
    h2w, ads_w = build_host_ads_map(host_poscar, h2o_poscar)
    if len(ads_c) != 3 or len(ads_w) != 3:
        raise ValueError(f"Expected 3 adsorbate atoms per complex, got CO2={len(ads_c)} H2O={len(ads_w)}")

    if allowed_host_indices is not None:
        pool = sorted(set(allowed_host_indices))
    else:
        free_host = [hi for hi, fl in enumerate(host_poscar["flags"]) if all(fl)]
        pool = [hi for hi in free_host if host_poscar["symbols"][hi] not in METAL_OR_SEMIMETAL]
        if len(pool) < k_host:
            pool = free_host

    dc_map = {}
    dw_map = {}
    for hi in pool:
        dc_map[hi] = min(
            mic_distance(co2_poscar["cell"], co2_poscar["is_direct"], co2_poscar["coords"][h2c[hi]], co2_poscar["coords"][ai])
            for ai in ads_c
        )
        dw_map[hi] = min(
            mic_distance(h2o_poscar["cell"], h2o_poscar["is_direct"], h2o_poscar["coords"][h2w[hi]], h2o_poscar["coords"][ai])
            for ai in ads_w
        )

    k_eff = min(k_host, len(pool))
    by_co2 = sorted(pool, key=lambda hi: (dc_map[hi], dw_map[hi], hi))
    by_h2o = sorted(pool, key=lambda hi: (dw_map[hi], dc_map[hi], hi))
    by_min = sorted(pool, key=lambda hi: (min(dc_map[hi], dw_map[hi]), dc_map[hi] + dw_map[hi], hi))

    selected = []
    for ordered_list in (by_co2, by_h2o):
        for hi in ordered_list:
            if len(selected) < k_eff and hi not in selected:
                selected.append(hi)
                break
    for hi in by_min:
        if len(selected) >= k_eff:
            break
        if hi not in selected:
            selected.append(hi)
    selected.sort()

    sel_h = set(selected)
    sel_c = {h2c[hi] for hi in selected} | set(ads_c)
    sel_w = {h2w[hi] for hi in selected} | set(ads_w)

    flags_h = [(True, True, True) if i in sel_h else (False, False, False) for i in range(len(host_poscar["symbols"]))]
    flags_c = [(True, True, True) if i in sel_c else (False, False, False) for i in range(len(co2_poscar["symbols"]))]
    flags_w = [(True, True, True) if i in sel_w else (False, False, False) for i in range(len(h2o_poscar["symbols"]))]

    def _elem_counts(pdata, idx_set):
        ec = {}
        for idx in sorted(idx_set):
            s = pdata["symbols"][idx]
            ec[s] = ec.get(s, 0) + 1
        return ec

    return {
        "selected_host_indices": selected,
        "selected_host_labels": [f"{host_poscar['symbols'][hi]}#{hi}" for hi in selected],
        "h_to_co2": h2c,
        "h_to_h2o": h2w,
        "ads_co2_indices": sorted(ads_c),
        "ads_h2o_indices": sorted(ads_w),
        "flags_host": flags_h,
        "flags_co2": flags_c,
        "flags_h2o": flags_w,
        "diag_host": {"n_total": len(host_poscar["symbols"]), "n_free": len(sel_h), "dof": 3 * len(sel_h), "free_elements": _elem_counts(host_poscar, sel_h)},
        "diag_co2": {"n_total": len(co2_poscar["symbols"]), "n_free": len(sel_c), "dof": 3 * len(sel_c), "free_elements": _elem_counts(co2_poscar, sel_c)},
        "diag_h2o": {"n_total": len(h2o_poscar["symbols"]), "n_free": len(sel_w), "dof": 3 * len(sel_w), "free_elements": _elem_counts(h2o_poscar, sel_w)},
    }


def parse_vib_outcar(outcar_path):
    """
    Parse real (`f  =`) and imaginary (`f/i=`) vibrational wavenumbers (cm^-1) and TOTEN
    from a VASP IBRION = 5 OUTCAR. Note VASP repeats unprojected/projected blocks in some
    versions; take the LAST contiguous dynamical-matrix block after `Eigenvectors after division by SQRT(mass)`
    if present, otherwise collect unique mode numbers.
    """
    txt = open(outcar_path, "r", encoding="utf-8", errors="ignore").read()
    if "General timing and accounting" not in txt:
        raise RuntimeError(f"Incomplete OUTCAR (missing General timing and accounting): {outcar_path}")

    toten = None
    for ln in txt.splitlines():
        if "free  energy   TOTEN" in ln:
            toten = float(ln.split()[-2])
            break

    block = txt
    marker = "Eigenvectors after division by SQRT(mass)"
    if marker in txt:
        block = txt.rsplit(marker, 1)[-1]

    pat = re.compile(r"^\s*(\d+)\s+(f/i=|f\s*=)\s+([\d.]+)\s+THz\s+[\d.]+\s+2PiTHz\s+([\d.]+)\s+cm-1")
    modes = {}
    for ln in block.splitlines():
        m = pat.match(ln)
        if m:
            idx = int(m.group(1))
            is_imag = "i" in m.group(2)
            cm1 = float(m.group(4))
            modes[idx] = (is_imag, cm1)

    real_cm = [cm1 for _, (imag, cm1) in sorted(modes.items()) if not imag]
    imag_cm = [cm1 for _, (imag, cm1) in sorted(modes.items()) if imag]
    return {"toten_eV": toten, "real_cm1": real_cm, "imag_cm1": imag_cm}


def parse_outcar_hessian_matrix(outcar_path, poscar_path=None):
    """
    Extract exact `POMASS`, `TOTEN`, and raw `SECOND DERIVATIVES (NOT SYMMETRIZED)` block
    from a completed VASP IBRION = 5 `OUTCAR` for exact sub-block dynamical matrix projection.
    """
    txt = open(outcar_path, "r", encoding="utf-8", errors="ignore").read()
    if "General timing and accounting" not in txt:
        raise RuntimeError(f"Incomplete OUTCAR: {outcar_path}")

    toten = None
    for ln in txt.splitlines():
        if "free  energy   TOTEN" in ln:
            toten = float(ln.split()[-2])
            break

    pos_p = poscar_path or os.path.join(os.path.dirname(outcar_path), "POSCAR")
    pdata = parse_poscar(pos_p)

    head = txt.split("Mass of Ions")[0]
    pomass_species = [float(x) for x in re.findall(r"POMASS\s*=\s*([0-9.]+)\s*;\s*ZVAL", head)]
    if len(pomass_species) == len(pdata["elems"]):
        elem_mass = dict(zip(pdata["elems"], pomass_species))
    else:
        elem_mass = {el: ATOMIC_MASSES[el] for el in pdata["elems"]}
    atom_masses = np.array([elem_mass[s] for s in pdata["symbols"]], dtype=float)

    marker = "SECOND DERIVATIVES (NOT SYMMETRIZED)"
    idx = txt.find(marker)
    if idx < 0:
        raise RuntimeError(f"Missing `{marker}` in {outcar_path}")
    lines = txt[idx:].splitlines()[2:]
    hdr = lines[0].split()
    n_dof = len(hdr)

    free_atoms_0b = []
    seen = set()
    for tok in hdr:
        a0 = int(tok[:-1]) - 1
        if a0 not in seen:
            seen.add(a0)
            free_atoms_0b.append(a0)
    if 3 * len(free_atoms_0b) != n_dof:
        raise RuntimeError(f"DOF/atom count mismatch in {outcar_path}: dof={n_dof}, atoms={len(free_atoms_0b)}")

    hess = np.zeros((n_dof, n_dof), dtype=float)
    for r in range(n_dof):
        parts = lines[1 + r].split()
        if len(parts) < 1 + n_dof:
            raise RuntimeError(f"Short Hessian row {r} in {outcar_path}: len={len(parts)}")
        hess[r, :] = [float(x) for x in parts[1 : 1 + n_dof]]

    return {
        "toten_eV": toten,
        "poscar": pdata,
        "atom_masses": atom_masses,
        "free_atom_indices": free_atoms_0b,
        "hessian": hess,
    }


def parse_outcar_hessian_subblock(hessian_data, keep_atom_indices_0b):
    """
    Project VASP's `SECOND DERIVATIVES` matrix onto `keep_atom_indices_0b`, symmetrize,
    mass-weight using OUTCAR `POMASS`, and diagonalize into exact `(real_cm1, imag_cm1)`.
    """
    free_atoms = hessian_data["free_atom_indices"]
    atom_to_pos = {a: pos for pos, a in enumerate(free_atoms)}
    keep_sorted = sorted(set(keep_atom_indices_0b))
    missing = [a for a in keep_sorted if a not in atom_to_pos]
    if missing:
        raise ValueError(f"Requested sub-block atoms {missing} were frozen in OUTCAR")

    dof_idx = []
    for a in keep_sorted:
        p = atom_to_pos[a]
        dof_idx.extend([3 * p, 3 * p + 1, 3 * p + 2])

    h_sub = hessian_data["hessian"][np.ix_(dof_idx, dof_idx)]
    h_sym = 0.5 * (h_sub + h_sub.T)
    m_vec = np.repeat(hessian_data["atom_masses"][keep_sorted], 3)
    dyn = -h_sym / np.sqrt(np.outer(m_vec, m_vec))
    evals = np.linalg.eigvalsh(dyn)

    sqrt_conv = math.sqrt(1.602176634e-19 / (1.0e-20 * AMU_TO_KG)) / (2.0 * math.pi * C_CM_S)
    real_cm = sorted([float(math.sqrt(ev) * sqrt_conv) for ev in evals if ev >= 0.0], reverse=True)
    imag_cm = sorted([float(math.sqrt(-ev) * sqrt_conv) for ev in evals if ev < 0.0])
    return {"real_cm1": real_cm, "imag_cm1": imag_cm, "n_sub_atoms": len(keep_sorted), "sub_dof": 3 * len(keep_sorted)}


def harmonic_vib_thermo(freq_cm1_list, T=DEFAULT_T_K, floor_cm1=LOW_FREQ_FLOOR_CM):
    """Compute harmonic ZPE, thermal vibrational U_vib(T), and TS_vib(T) in kJ/mol."""
    zpe_kj = 0.0
    u_vib_kj = 0.0
    ts_vib_kj = 0.0
    for f in freq_cm1_list:
        nu_eff = max(float(f), float(floor_cm1))
        hv_kj = nu_eff * HC_EV_CM * KJ_PER_EV
        x = (nu_eff * HC_EV_CM) / (KB_EV * T)
        zpe_kj += 0.5 * hv_kj
        if x < 500.0:
            ex = math.exp(x)
            u_vib_kj += hv_kj / (ex - 1.0)
            ts_vib_kj += (R_KJ * T) * (x / (ex - 1.0) - math.log(1.0 - math.exp(-x)))
    return {
        "zpe_kJ": zpe_kj,
        "u_vib_kJ": u_vib_kj,
        "ts_vib_kJ": ts_vib_kj,
        "h_vib_total_kJ": zpe_kj + u_vib_kj,
        "f_vib_kJ": zpe_kj + u_vib_kj - ts_vib_kj,
    }


def principal_inertias_amu_a2(poscar_data):
    """Compute principal moments of inertia (amu * A^2) around molecular center of mass."""
    coords = poscar_data["coords"]
    cart = (coords @ poscar_data["cell"]) if poscar_data["is_direct"] else coords.copy()
    masses = np.array([ATOMIC_MASSES[s] for s in poscar_data["symbols"]], dtype=float)
    com = np.sum(cart * masses[:, None], axis=0) / np.sum(masses)
    r = cart - com
    inertia = np.zeros((3, 3), dtype=float)
    for m, (x, y, z) in zip(masses, r):
        inertia += m * np.array([
            [y * y + z * z, -x * y, -x * z],
            [-x * y, x * x + z * z, -y * z],
            [-x * z, -y * z, x * x + y * y],
        ])
    evals = np.sort(np.linalg.eigvalsh(inertia))
    return masses.sum(), evals


def ideal_gas_thermo(poscar_data, real_freqs_cm1, geometry, sigma_rot, T=DEFAULT_T_K, p_bar=1.0):
    """
    Compute full ideal-gas H(T,p), S(T,p), and G(T,p) corrections (kJ/mol relative to E_DFT)
    including ZPE, H_vib, H_trans (5/2 RT), H_rot (RT or 3/2 RT), and S_trans + S_rot + S_vib.
    """
    mass_amu, inertia_evals = principal_inertias_amu_a2(poscar_data)
    m_kg = mass_amu * AMU_TO_KG
    p_pa = p_bar * 1.0e5

    # Translational
    q_trans = ((2.0 * math.pi * m_kg * KB_J * T) / (H_J_S ** 2)) ** 1.5 * (KB_J * T / p_pa)
    h_trans_kj = 2.5 * R_KJ * T
    s_trans_j = (R_KJ * 1000.0) * (math.log(q_trans) + 2.5)

    # Rotational
    hbar = H_J_S / (2.0 * math.pi)
    if geometry == "linear":
        vib_freqs = sorted(real_freqs_cm1, reverse=True)[: (3 * len(poscar_data["symbols"]) - 5)]
        i_kg_m2 = 0.5 * (inertia_evals[1] + inertia_evals[2]) * AMU_TO_KG * 1.0e-20
        theta_r = (hbar ** 2) / (2.0 * i_kg_m2 * KB_J)
        q_rot = T / (sigma_rot * theta_r)
        h_rot_kj = 1.0 * R_KJ * T
        s_rot_j = (R_KJ * 1000.0) * (math.log(q_rot) + 1.0)
    elif geometry == "nonlinear":
        vib_freqs = sorted(real_freqs_cm1, reverse=True)[: (3 * len(poscar_data["symbols"]) - 6)]
        i_arr = [iv * AMU_TO_KG * 1.0e-20 for iv in inertia_evals]
        thetas = [(hbar ** 2) / (2.0 * ik * KB_J) for ik in i_arr]
        q_rot = (math.sqrt(math.pi) / sigma_rot) * ((T ** 1.5) / math.sqrt(thetas[0] * thetas[1] * thetas[2]))
        h_rot_kj = 1.5 * R_KJ * T
        s_rot_j = (R_KJ * 1000.0) * (math.log(q_rot) + 1.5)
    else:
        raise ValueError(f"Unsupported geometry: {geometry}")

    vib = harmonic_vib_thermo(vib_freqs, T=T, floor_cm1=0.0)
    ts_trans_kj = T * s_trans_j / 1000.0
    ts_rot_kj = T * s_rot_j / 1000.0
    ts_tot_kj = ts_trans_kj + ts_rot_kj + vib["ts_vib_kJ"]
    h_corr_kj = vib["zpe_kJ"] + vib["u_vib_kJ"] + h_trans_kj + h_rot_kj
    g_corr_kj = h_corr_kj - ts_tot_kj
    return {
        "T_K": T,
        "p_bar": p_bar,
        "geometry": geometry,
        "sigma_rot": sigma_rot,
        "mass_amu": round(float(mass_amu), 5),
        "vib_cm1": [round(float(v), 2) for v in vib_freqs],
        "zpe_kJ": round(vib["zpe_kJ"], 3),
        "h_vib_thermal_kJ": round(vib["u_vib_kJ"], 3),
        "h_trans_rot_kJ": round(h_trans_kj + h_rot_kj, 3),
        "h_corr_total_kJ": round(h_corr_kj, 3),
        "S_trans_J_molK": round(s_trans_j, 3),
        "S_rot_J_molK": round(s_rot_j, 3),
        "S_vib_J_molK": round(vib["ts_vib_kJ"] * 1000.0 / T, 3),
        "S_total_J_molK": round(ts_tot_kj * 1000.0 / T, 3),
        "TS_total_kJ": round(ts_tot_kj, 3),
        "G_corr_total_kJ": round(g_corr_kj, 3),
    }


def compute_dac_free_energy(
    e_elec_ads_complex_ev,
    e_elec_host_ev,
    e_elec_gas_ev,
    complex_vib_freqs_cm1,
    host_vib_freqs_cm1,
    gas_thermo_dict,
    T=DEFAULT_T_K,
):
    """Compute dE_elec, dH_ads(T), and dG_ads(T, p) in kJ/mol from DFT electronic + Stage-5 vib."""
    de_elec_kj = (e_elec_ads_complex_ev - e_elec_host_ev - e_elec_gas_ev) * KJ_PER_EV
    th_comp = harmonic_vib_thermo(complex_vib_freqs_cm1, T=T)
    th_host = harmonic_vib_thermo(host_vib_freqs_cm1, T=T)

    dh_corr_kj = (th_comp["h_vib_total_kJ"] - th_host["h_vib_total_kJ"]) - gas_thermo_dict["h_corr_total_kJ"]
    dg_corr_kj = (th_comp["f_vib_kJ"] - th_host["f_vib_kJ"]) - gas_thermo_dict["G_corr_total_kJ"]

    return {
        "dE_elec_kJ": round(de_elec_kj, 2),
        "dZPE_kJ": round(th_comp["zpe_kJ"] - th_host["zpe_kJ"] - gas_thermo_dict["zpe_kJ"], 2),
        "dH_corr_kJ": round(dh_corr_kj, 2),
        "dH_ads_kJ": round(de_elec_kj + dh_corr_kj, 2),
        "dG_corr_kJ": round(dg_corr_kj, 2),
        "dG_ads_kJ": round(de_elec_kj + dg_corr_kj, 2),
    }

parse_poscar_s5 = parse_poscar


def parse_outcar_zval(outcar_path):
    """Extract ordered (element, ZVAL) list from VASP OUTCAR without needing POTCAR."""
    txt = open(outcar_path, "r", encoding="utf-8", errors="ignore").read()
    vrh_elems = re.findall(r"VRHFIN\s*=\s*([A-Za-z]{1,2})\s*:", txt)
    zvals = [float(z) for z in re.findall(r"ZVAL\s*=\s*([\d.]+)", txt)]
    if len(vrh_elems) >= len(zvals) and zvals:
        vrh_elems = vrh_elems[: len(zvals)]
    return dict(zip(vrh_elems, zvals))


def parse_acf_bader(acf_path, poscar_path, zval_map):
    """
    Parse Henkelman `ACF.dat` and map each atom 1..N to its element and net Bader charge
    q_Bader = ZVAL - CHARGE (positive = electron depleted / cationic, negative = anionic).
    """
    pdata = parse_poscar(poscar_path)
    syms = pdata["symbols"]
    rows = []
    with open(acf_path, "r", encoding="utf-8", errors="ignore") as f:
        for ln in f:
            toks = ln.split()
            if len(toks) >= 7 and toks[0].isdigit():
                idx = int(toks[0])
                elem = syms[idx - 1]
                charge = float(toks[4])
                zval = zval_map.get(elem)
                q_net = (zval - charge) if zval is not None else None
                rows.append({
                    "atom_index": idx,
                    "element": elem,
                    "x": float(toks[1]),
                    "y": float(toks[2]),
                    "z": float(toks[3]),
                    "bader_electrons": charge,
                    "zval": zval,
                    "q_bader_e": q_net,
                    "min_dist_A": float(toks[5]),
                    "atomic_vol_A3": float(toks[6]),
                })
    if len(rows) != len(syms):
        raise ValueError(f"ACF row count {len(rows)} != POSCAR atom count {len(syms)} in {acf_path}")
    return rows


def compute_co2_geom_table(df):
    gpos = parse_poscar_s5(os.path.join(STAGE4_ARC, "Gas_CO2", "CONTCAR"))
    gc = gpos["coords"] @ gpos["cell"] if gpos["is_direct"] else gpos["coords"]
    ci = gpos["symbols"].index("C")
    ois = [i for i, s in enumerate(gpos["symbols"]) if s == "O"]
    d_co_gas = float(np.mean([np.linalg.norm(gc[o] - gc[ci]) for o in ois]))

    rows = []
    for _, r in df.iterrows():
        rk = int(r["Rank"])
        sdir = f"Rank_{rk:02d}_{r['System_ID']}"
        ph = parse_poscar_s5(os.path.join(STAGE4_ARC, sdir, "host", "CONTCAR"))
        pc = parse_poscar_s5(os.path.join(STAGE4_ARC, sdir, "co2", "CONTCAR"))
        _, ads = build_host_ads_map(ph, pc)
        syms = [pc["symbols"][i] for i in ads]
        lat = pc["cell"]
        fr = pc["coords"] if pc["is_direct"] else (pc["coords"] @ np.linalg.inv(lat))
        c_idx = ads[syms.index("C")]
        o_idxs = [ads[k] for k, s in enumerate(syms) if s == "O"]
        vecs = [((fr[oi] - fr[c_idx]) - np.round(fr[oi] - fr[c_idx])) @ lat for oi in o_idxs]
        d1, d2 = float(np.linalg.norm(vecs[0])), float(np.linalg.norm(vecs[1]))
        ang = float(np.degrees(np.arccos(np.clip(np.dot(vecs[0], vecs[1]) / (d1 * d2), -1.0, 1.0))))
        d5b = os.path.join(ROOT, "v6_top50_stage5b_pdos_bader_results", sdir)
        ph_5b = parse_poscar_s5(os.path.join(d5b, "host_pdos", "POSCAR"))
        pc_5b = parse_poscar_s5(os.path.join(d5b, "co2_pdos", "POSCAR"))
        _, ads_c5b = build_host_ads_map(ph_5b, pc_5b)
        zc = parse_outcar_zval(os.path.join(d5b, "co2_pdos", "OUTCAR"))
        ac = parse_acf_bader(os.path.join(d5b, "co2_pdos", "ACF.dat"), os.path.join(d5b, "co2_pdos", "POSCAR"), zc)
        rows.append({
            "Rank": rk,
            "d_CO_mean_A": 0.5 * (d1 + d2),
            "delta_dCO_A": 0.5 * (d1 + d2) - d_co_gas,
            "angle_OCO_deg": ang,
            "q_CO2_e": sum(ac[i]["q_bader_e"] for i in ads_c5b),
        })
    return df.merge(pd.DataFrame(rows), on="Rank"), d_co_gas


def extract_matched_k3_freqs(system_dir_name):
    """Extract real vibrational frequencies for (host, co2, h2o) via exact SM-LPH_matched_k3."""
    hh = parse_outcar_hessian_matrix(os.path.join(STAGE5_DECKS, system_dir_name, "host_vib", "OUTCAR"))
    hc = parse_outcar_hessian_matrix(os.path.join(STAGE5_DECKS, system_dir_name, "co2_vib", "OUTCAR"))
    hw = parse_outcar_hessian_matrix(os.path.join(STAGE5_DECKS, system_dir_name, "h2o_vib", "OUTCAR"))
    # Re-align TOTENs to canonical Stage-4 OUTCARs
    for sub, hobj in (("host", hh), ("co2", hc), ("h2o", hw)):
        txt = open(os.path.join(STAGE4_ARC, system_dir_name, sub, "OUTCAR"), "r", encoding="utf-8", errors="ignore").read()
        for ln in reversed(txt.splitlines()):
            if "free  energy   TOTEN" in ln:
                hobj["toten_eV"] = float(ln.split()[-2])
                break
    ph, pc, pw = hh["poscar"], hc["poscar"], hw["poscar"]
    h2c, ads_c = build_host_ads_map(ph, pc)
    h2w, ads_w = build_host_ads_map(ph, pw)
    mutual = sorted(hi for hi in hh["free_atom_indices"] if h2c.get(hi) in set(hc["free_atom_indices"]) and h2w.get(hi) in set(hw["free_atom_indices"]))
    k3_h = select_triplet_matched_active_site_mask(ph, pc, pw, k_host=3, allowed_host_indices=mutual)["selected_host_indices"]
    k3_c = [h2c[i] for i in k3_h] + ads_c
    k3_w = [h2w[i] for i in k3_h] + ads_w
    return {
        "e_host": hh["toten_eV"],
        "e_co2": hc["toten_eV"],
        "e_h2o": hw["toten_eV"],
        "f_host": parse_outcar_hessian_subblock(hh, k3_h)["real_cm1"],
        "f_co2": parse_outcar_hessian_subblock(hc, k3_c)["real_cm1"],
        "f_h2o": parse_outcar_hessian_subblock(hw, k3_w)["real_cm1"],
    }


def load_all_canonical():
    m1000 = pd.read_csv(os.path.join(ROOT, "v6_master_1000_complete.csv"))
    m253 = pd.read_csv(os.path.join(ROOT, "v6_master_4lab_scored.csv"))
    df2 = pd.read_csv(os.path.join(ROOT, "v6_top50_for_vasp_dft.csv"))
    df4 = pd.read_csv(os.path.join(ROOT, "v6_top50_stage4_live_results.csv"))
    ch = pd.read_csv(os.path.join(ROOT, "audit_v6_final", "chemistry_integrity.csv"))
    j5 = json.load(open(os.path.join(ROOT, "v6_stage5_vib_dac_free_energies.json"), "r", encoding="utf-8"))
    df5b = pd.read_csv(os.path.join(ROOT, "v6_top50_stage5b_pdos_bader_summary.csv"))
    opt1 = json.load(open(os.path.join(ROOT, "v6_option1_reviewer_validation", "option1_validation_summary.json"), "r", encoding="utf-8"))

    # Build clean merged Stage-5A table
    s5_rows = []
    for s in j5["systems"]:
        rk = int(s["System"].split("_")[1])
        mk = s["matched_k3"]
        c, w = mk["co2"], mk["h2o"]
        s5_rows.append({
            "Rank": rk,
            "System": s["System"],
            "dE_CO2_5A": c["dE_elec_kJ"],
            "dZPE_CO2": c["dZPE_kJ"],
            "dH_corr_CO2": c["dH_corr_kJ"],
            "dG_corr_CO2": c["dG_corr_kJ"],
            "dH_CO2": c["dH_ads_kJ"],
            "dG_CO2": c["dG_ads_kJ"],
            "dE_H2O_5A": w["dE_elec_kJ"],
            "dZPE_H2O": w["dZPE_kJ"],
            "dH_corr_H2O": w["dH_corr_kJ"],
            "dG_corr_H2O": w["dG_corr_kJ"],
            "dH_H2O": w["dH_ads_kJ"],
            "dG_H2O": w["dG_ads_kJ"],
            "ddG_DAC": mk["ddG_sel_DAC_kJ"],
            "TS_CO2_corr": round(c["dH_corr_kJ"] - c["dG_corr_kJ"], 2),
            "TS_H2O_corr": round(w["dH_corr_kJ"] - w["dG_corr_kJ"], 2),
        })
    df5a = pd.DataFrame(s5_rows)

    ch_c = ch[ch["sub"] == "co2"][["Rank", "ads_class", "min_ads_dist_A"]].rename(
        columns={"ads_class": "co2_class", "min_ads_dist_A": "co2_dmin_A"}
    )
    ch_w = ch[ch["sub"] == "h2o"][["Rank", "ads_class"]].rename(columns={"ads_class": "h2o_class"})
    merged = (
        df2.merge(df4, on=["Rank", "System_ID"])
        .merge(df5a, on="Rank")
        .merge(ch_c, on="Rank")
        .merge(ch_w, on="Rank")
    )
    merged["Oxide"] = merged["Slab_ID"].str.split("_").str[0]
    merged["Clean_Hamiltonian"] = ~merged["Rank"].isin([20, 37, 46])
    return m1000, m253, merged, ch, j5, df5b, opt1
