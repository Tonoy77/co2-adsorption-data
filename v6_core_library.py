"""Geometry and adsorption-seed helpers for the v6 interface library."""


import os
import math
import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms
from ase.spacegroup import Spacegroup
from ase.geometry import get_distances
from ase.io import write
from rdkit import Chem
from rdkit.Chem import AllChem
from collections import defaultdict

from screening_inputs import read_input, small_molecule, xyz

EV_TO_KJMOL = 96.48533212
R_GAS_KJ = 8.3144626e-3

FORMAL_CHARGES = {row["element"]: float(row["charge_e"]) for row in read_input("formal_charges.csv")}

LARGE_CATION_TAGS = ("CeO2", "ZrO2", "SnO2", "In2O3")


def max_d_anchor_for_slab(slab_key):
    if "SiO2" in slab_key or "-OH" in slab_key:
        return 3.25
    for tag in LARGE_CATION_TAGS:
        if tag in slab_key:
            return 2.95
    return 2.70


def cluster_z_planes(atoms_obj, tol=0.22):
    z = atoms_obj.positions[:, 2]
    order = np.argsort(z)
    planes = []
    cur = [int(order[0])]
    for idx in order[1:]:
        if abs(z[idx] - np.mean(z[cur])) <= tol:
            cur.append(int(idx))
        else:
            planes.append(cur)
            cur = [int(idx)]
    planes.append(cur)
    return planes


def freeze_bottom_planes(slab, n_planes=2, tol=0.22):
    planes = cluster_z_planes(slab, tol=tol)
    frozen = []
    for p in planes[:n_planes]:
        frozen.extend(p)
    slab.set_constraint(FixAtoms(indices=sorted(frozen)))
    return slab


def count_top_metals(slab, n_slab=None):
    if n_slab is None:
        n_slab = len(slab)
    metals = [i for i in range(n_slab) if slab[i].symbol not in ["O", "H", "C", "N", "P", "S"]]
    z_m = np.array([slab.positions[i, 2] for i in metals])
    return [i for i in metals if slab.positions[i, 2] >= z_m.max() - 0.75]


def audit_and_annotate_slab(name, slab):
    slab.pbc = [True, True, True]
    fixed_set = set(slab.constraints[0].get_indices()) if slab.constraints else set()
    assert len(fixed_set) >= 4, f"Slab {name} has too few frozen atoms ({len(fixed_set)})!"

    cell_vecs = slab.cell.array
    la = float(np.linalg.norm(cell_vecs[0]))
    lb = float(np.linalg.norm(cell_vecs[1]))
    area_xy = float(np.linalg.norm(np.cross(cell_vecs[0], cell_vecs[1])))
    assert min(la, lb) >= 5.60, f"Slab {name} too narrow ({la:.2f} x {lb:.2f} A)!"

    local_charges = dict(FORMAL_CHARGES)
    if "Fe2O3" in name:
        local_charges["Fe"] = +3.0

    z_mean = float(np.mean(slab.positions[:, 2]))
    if "-Vo" in name or "-OH_" in name:

        if "-OH_" in name:
            q_arr = np.array([local_charges.get(a.symbol, 0.0) for a in slab], dtype=float)
            assert abs(float(np.sum(q_arr))) < 0.05, f"Non-stoichiometric -OH slab {name}!"
        dipole_z = 0.0
    else:
        q_arr = np.array([local_charges.get(a.symbol, 0.0) for a in slab], dtype=float)
        net_q = float(np.sum(q_arr))
        assert abs(net_q) < 0.05, f"Non-stoichiometric slab {name}: q={net_q}!"
        dipole_z = float(np.sum(q_arr * (slab.positions[:, 2] - z_mean)) / area_xy)
        assert abs(dipole_z) <= 0.08, f"Polar slab {name}: dipole_z={dipole_z:.4f}!"

    d_mat = slab.get_all_distances(mic=True)
    np.fill_diagonal(d_mat, 99.0)
    min_dist = float(d_mat.min())
    assert min_dist > 0.90, f"Atomic overlap in {name}: min_dist={min_dist:.3f} A"

    top_m = count_top_metals(slab, len(slab))
    assert len(top_m) >= 3, f"Slab {name} has <3 top cations ({len(top_m)})!"

    slab.info["slab_name"] = name
    slab.info["n_slab_atoms"] = len(slab)
    slab.info["lat_a_A"] = round(la, 2)
    slab.info["lat_b_A"] = round(lb, 2)
    slab.info["area_xy_A2"] = round(area_xy, 2)
    slab.info["n_top_metals"] = len(top_m)
    slab.info["dipole_eA"] = round(dipole_z, 4)
    return slab


def build_v6_slabs():
    """Load the deposited starting slabs and restore fixed-atom constraints."""
    sites = defaultdict(list)
    for row in read_input("slab_atoms.csv"):
        sites[row["slab_id"]].append(row)

    slabs = {}
    for row in read_input("slab_cells.csv"):
        name = row["slab_id"]
        atoms = sites.pop(name)
        if [int(atom["atom_index"]) for atom in atoms] != list(range(len(atoms))):
            raise ValueError(f"Invalid atom order in {name}")
        cell = [[float(row[f"cell_{i+1}{j+1}_A"]) for j in range(3)] for i in range(3)]
        slab = Atoms([atom["element"] for atom in atoms], positions=[xyz(atom) for atom in atoms], cell=cell, pbc=True)
        slab.set_constraint(FixAtoms(indices=[i for i, atom in enumerate(atoms) if int(atom["fixed"])]))
        if row["spacegroup_number"]:
            slab.info["spacegroup"] = Spacegroup(int(row["spacegroup_number"]), setting=int(row["spacegroup_setting"]))
        if row["unit_cell"]:
            slab.info["unit_cell"] = row["unit_cell"]
        slabs[name] = audit_and_annotate_slab(name, slab)
    if sites or len(slabs) != 20:
        raise ValueError("The v6 slab tables must describe 20 matching slab cells and atom sets")
    return slabs


def _orient_rdkit_modifier(smiles, anchor_smarts_list, seed=42):
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    assert Chem.GetFormalCharge(m) == 0, f"Non-neutral SMILES: {smiles}"
    m = Chem.AddHs(m)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    if AllChem.EmbedMolecule(m, params) != 0:
        AllChem.EmbedMolecule(m, randomSeed=seed, useRandomCoords=True)
    try:
        AllChem.MMFFOptimizeMolecule(m, maxIters=500)
    except Exception:
        pass

    conf = m.GetConformer()
    symbols = [a.GetSymbol() for a in m.GetAtoms()]
    positions = np.array(conf.GetPositions(), dtype=float)
    atoms = Atoms(symbols=symbols, positions=positions)
    assert int(sum(atoms.get_atomic_numbers())) % 2 == 0, f"Radical SMILES {smiles}!"

    anchor_idx = None
    for sma in anchor_smarts_list:
        matches = m.GetSubstructMatches(Chem.MolFromSmarts(sma))
        if matches:
            anchor_idx = int(matches[0][0])
            break
    if anchor_idx is None:
        hetero = [i for i, s in enumerate(symbols) if s in ("O", "N")]
        anchor_idx = hetero[0] if hetero else 0

    order = [anchor_idx] + [i for i in range(len(atoms)) if i != anchor_idx]
    atoms = atoms[order]
    atoms.positions -= atoms.positions[0].copy()

    heavy_pos = np.array([atoms.positions[i] for i in range(1, len(atoms)) if atoms[i].symbol != "H"])
    if len(heavy_pos) > 0:
        vec = heavy_pos.mean(axis=0)
        norm = float(np.linalg.norm(vec))
        if norm > 0.05:
            u = vec / norm
            z_hat = np.array([0.0, 0.0, 1.0])
            axis = np.cross(u, z_hat)
            ax_norm = float(np.linalg.norm(axis))
            dot = float(np.clip(np.dot(u, z_hat), -1.0, 1.0))
            if ax_norm > 1e-6:
                axis /= ax_norm
                ang = math.acos(dot)
                K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
                R = np.eye(3) + math.sin(ang) * K + (1.0 - math.cos(ang)) * (K @ K)
                atoms.positions = atoms.positions @ R.T
            elif dot < 0:
                atoms.positions[:, 2] *= -1.0
    return atoms


def build_v6_modifiers():
    """Build modifier conformers from the deposited SMILES and control seeds."""
    priority = [row["smarts"] for row in read_input("anchor_priority.csv")]
    library = {}
    for row in read_input("modifiers.csv"):
        key, kind = row["modifier_id"], row["kind"]
        first, second = row["smiles_1"], row["smiles_2"]
        mol2 = None
        if kind == "bare":
            mol = None
        elif kind in ("hydroxide", "water"):
            mol = small_molecule(key)
        elif kind in ("single", "pair"):
            mol = _orient_rdkit_modifier(first, priority)
            if second:
                mol2 = small_molecule("F02_M-OH") if second == "__OH__" else _orient_rdkit_modifier(second, priority)
        else:
            raise ValueError(f"Unrecognized modifier kind {kind}")
        library[key] = {"class": row["modifier_class"], "mol": mol, "mol2": mol2,
                        "n_mod": int(mol is not None)+int(mol2 is not None),
                        "smiles": f"{first}.{second}" if second else first}
    if len(library) != 50:
        raise ValueError("The v6 modifier table must contain 50 entries")
    return library


def find_ordered_top_metals(atoms_obj, n_slab):
    metals = [i for i in range(n_slab) if atoms_obj[i].symbol not in ["O", "H", "C", "N", "P", "S"]]
    oxs = [i for i in range(n_slab) if atoms_obj[i].symbol == "O"]
    z_m = np.array([atoms_obj.positions[i, 2] for i in metals])
    top_m = [i for i in metals if atoms_obj.positions[i, 2] >= z_m.max() - 0.75]
    center_xy = atoms_obj.cell[:2, :2].sum(axis=0) * 0.5

    def _key(i):
        cn = int(np.sum(atoms_obj.get_distances(i, oxs, mic=True) < 2.45)) if oxs else 0
        dc = float(np.linalg.norm(atoms_obj.positions[i, :2] - center_xy))
        return (cn, dc)

    top_m.sort(key=_key)
    return top_m


def _tilt_molecule(mod_atoms, tilt_deg):
    w = mod_atoms.copy()
    w.positions -= w.positions[0].copy()
    if abs(tilt_deg) > 1e-3:
        rad = math.radians(tilt_deg)
        ct, st = math.cos(rad), math.sin(rad)
        rx = np.array([[1.0, 0.0, 0.0], [0.0, ct, -st], [0.0, st, ct]])
        w.positions = w.positions @ rx.T
    return w


def build_3tilt_host_candidates(slab_relaxed, m_spec):
    """
    Generate 3 distinct starting host conformers (0 deg upright, 42 deg tilted, 76 deg chelated)
    so relaxing all 3 settles flexible organic chains into their true ground state BEFORE CO2/H2O!
    """
    n_mod = m_spec["n_mod"]
    if m_spec["mol"] is None or n_mod == 0:
        h = slab_relaxed.copy()
        h.info["n_mod_atoms"] = 0
        h.info["n_mod_molecules"] = 0
        return [("Bare", h)]

    n_slab = slab_relaxed.info["n_slab_atoms"]
    top_metals = find_ordered_top_metals(slab_relaxed, n_slab)
    chosen_metals = [top_metals[0]]
    if n_mod >= 2:
        rem = [m for m in top_metals if m not in chosen_metals]
        _, d_mat = get_distances(slab_relaxed.positions[rem], slab_relaxed.positions[chosen_metals], cell=slab_relaxed.cell, pbc=slab_relaxed.pbc)
        min_d = d_mat.min(axis=1)
        scores = [-abs(float(d) - 3.9) for d in min_d]
        chosen_metals.append(rem[int(np.argmax(scores))])

    mol_list = [m_spec["mol"]] + ([m_spec["mol2"]] if n_mod >= 2 else [])
    old_idx = list(slab_relaxed.constraints[0].get_indices())


    tilts = (0.0,) if len(m_spec["mol"]) <= 3 else (0.0, 42.0, 74.0)
    candidates = []

    for t_deg in tilts:
        host = slab_relaxed.copy()
        for idx_m, m_idx in enumerate(chosen_metals):
            mol_cur = mol_list[idx_m]
            t_cur = 0.0 if len(mol_cur) <= 3 else t_deg
            mod_base = _tilt_molecule(mol_cur, t_cur)
            heavy_local = [i for i, a in enumerate(mod_base) if a.symbol != "H"]
            h_local = [i for i, a in enumerate(mod_base) if a.symbol == "H"]
            anchor_pos = host.positions[m_idx].copy()
            existing_pos = host.positions.copy()

            best_mod = None
            best_score = -1e9
            for deg in (0, 45, 90, 135, 180, 225, 270, 315):
                rad = math.radians(deg)
                cz, sz = math.cos(rad), math.sin(rad)
                rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
                cand = mod_base.copy()
                cand.positions = cand.positions @ rz.T
                cand.positions += anchor_pos + np.array([0.0, 0.0, 2.00])
                z_lift = 0.0
                for _ in range(38):
                    _, d_mat = get_distances(existing_pos, cand.positions, cell=host.cell, pbc=host.pbc)
                    d_heavy = float(d_mat[:, heavy_local].min()) if heavy_local else 99.0
                    d_h = float(d_mat[:, h_local].min()) if h_local else 99.0
                    if d_heavy >= 1.88 and d_h >= 1.48:
                        break
                    cand.positions[:, 2] += 0.08
                    z_lift += 0.08
                _, d_all = get_distances(existing_pos, cand.positions, cell=host.cell, pbc=host.pbc)

                score = -z_lift * 10.0 + min(float(d_all.min()), 2.15)
                if score > best_score:
                    best_score = score
                    best_mod = cand
            host.extend(best_mod)

        host.set_constraint(FixAtoms(indices=old_idx))
        host.info["n_mod_atoms"] = len(host) - n_slab
        host.info["n_mod_molecules"] = int(n_mod)
        candidates.append((f"Tilt_{int(t_deg)}deg", host))

    return candidates


def compute_d_anchor(host_atoms):
    n_slab = host_atoms.info["n_slab_atoms"]
    if len(host_atoms) <= n_slab:
        return 0.0
    surf_sites = [i for i in range(n_slab) if host_atoms[i].symbol not in ["C", "N", "P", "S"]]
    metals = [i for i in range(n_slab) if host_atoms[i].symbol not in ["O", "H", "C", "N", "P", "S"]]
    mod_coord = [i for i in range(n_slab, len(host_atoms)) if host_atoms[i].symbol in ["N", "O"]]
    sname = host_atoms.info.get("slab_name", "")
    target = surf_sites if ("SiO2" in sname or "-OH_" in sname) else metals
    _, d_mat = get_distances(host_atoms.positions[target], host_atoms.positions[mod_coord], cell=host_atoms.cell, pbc=host_atoms.pbc)
    return float(d_mat.min())


def ensure_adsorbate_clearance(host_atoms, ads_atoms, min_d=1.55, step_vec=(0.0, 0.0, 0.14)):
    host_pos = host_atoms.positions
    ads_work = ads_atoms.copy()
    step_arr = np.array(step_vec, dtype=float)
    for _ in range(70):
        vecs, d_mat = get_distances(host_pos, ads_work.positions, cell=host_atoms.cell, pbc=host_atoms.pbc)
        if float(d_mat.min()) >= min_d:
            break
        i_h, i_a = np.unravel_index(np.argmin(d_mat), d_mat.shape)
        rep_vec = vecs[i_h, i_a].copy()
        rep_xy_norm = float(np.linalg.norm(rep_vec[:2]))
        lat_push = (rep_vec[:2] / rep_xy_norm) * 0.18 if rep_xy_norm > 0.05 else step_arr[:2]
        ads_work.positions += np.array([lat_push[0], lat_push[1], max(0.12, float(step_arr[2]))])
    return ads_work


def build_covalent_co2_product_poses(host_rel):
    """
    Construct valence-preserving covalent chemisorption product isomers directly on `host_rel`
    (preserving exact atom count & element order: host[0:N_host] + [C, O, O]):
      1. Carbamic-Acid / H-Bonded Carbamate (`R-NH-C(=O)OH` -> H-bonded to 2nd amine or surface O!)
         when a protic amine (`N-H`) exists on the modifier;
      2. Inserted Bicarbonate (`R/M-O-C(=O)OH`) when a nucleophilic/surface `-OH` exists!
    """
    n_slab = host_rel.info["n_slab_atoms"]
    n_host = len(host_rel)
    if n_host <= n_slab:
        return []

    old_idx = list(host_rel.constraints[0].get_indices())
    h_indices = [i for i in range(n_slab, n_host) if host_rel[i].symbol == "H"]
    n_indices = [i for i in range(n_slab, n_host) if host_rel[i].symbol == "N"]
    o_indices = [i for i in range(n_slab, n_host) if host_rel[i].symbol == "O"]

    products = []

    def _try_insert_into_xh_bond(x_idx, h_idx, bond_len_xc, tag_prefix):
        """Insert -C(=O)O- cleanly into X-H bond along exact u_XH valence vector + azimuthal clash search."""
        px = host_rel.positions[x_idx].copy()
        vec_xh, d_xh = get_distances([px], [host_rel.positions[h_idx]], cell=host_rel.cell, pbc=host_rel.pbc)
        u_xh = vec_xh[0, 0] / max(float(d_xh[0, 0]), 1e-4)

        if u_xh[2] < -0.25:
            u_xh = np.array([u_xh[0], u_xh[1], 0.45])
            u_xh /= np.linalg.norm(u_xh)

        other_host = [i for i in range(n_host) if i not in (x_idx, h_idx)]
        ref_perp = np.cross(u_xh, np.array([0.0, 0.0, 1.0]))
        if np.linalg.norm(ref_perp) < 0.1:
            ref_perp = np.cross(u_xh, np.array([1.0, 0.0, 0.0]))
        ref_perp /= np.linalg.norm(ref_perp)
        ref_perp2 = np.cross(u_xh, ref_perp)

        best_at = None
        best_min_d = -1.0

        for phi_deg in (0, 45, 90, 135, 180, 225, 270, 315):
            phi = math.radians(phi_deg)
            p_dir = math.cos(phi) * ref_perp + math.sin(phi) * ref_perp2
            pc = px + bond_len_xc * u_xh
            v_o1 = 0.54 * u_xh + 0.84 * p_dir; v_o1 /= np.linalg.norm(v_o1)
            v_o2 = 0.45 * u_xh - 0.89 * p_dir; v_o2 /= np.linalg.norm(v_o2)
            v_oh = 0.65 * u_xh - 0.35 * p_dir; v_oh /= np.linalg.norm(v_oh)
            po1 = pc + 1.22 * v_o1
            po2 = pc + 1.34 * v_o2
            ph_new = po2 + 0.98 * v_oh

            new_pts = np.array([ph_new, pc, po1, po2])
            _, d_mat = get_distances(host_rel.positions[other_host], new_pts, cell=host_rel.cell, pbc=host_rel.pbc)
            min_d = float(d_mat.min())
            if min_d > best_min_d:
                best_min_d = min_d
                cand = host_rel.copy()
                cand.positions[h_idx] = ph_new
                cand.extend(Atoms(["C", "O", "O"], positions=[pc, po1, po2]))
                cand.set_constraint(FixAtoms(indices=old_idx))
                best_at = cand

        if best_at is not None and best_min_d >= 1.32:
            products.append((tag_prefix, best_at, True))


    protic_nh = []
    for ni in sorted(n_indices, key=lambda i: host_rel.positions[i, 2], reverse=True):
        if h_indices:
            dists = host_rel.get_distances(ni, h_indices, mic=True)
            near_h = [h_indices[k] for k, d in enumerate(dists) if d <= 1.15]
            if near_h:

                best_h = max(near_h, key=lambda hi: host_rel.positions[hi, 2])
                protic_nh.append((ni, best_h))

    if protic_nh:
        ni, hi = protic_nh[0]
        _try_insert_into_xh_bond(ni, hi, 1.36, "Cov_CarbamicAcid")


    if not products and o_indices and h_indices:
        for oi in sorted(o_indices, key=lambda i: host_rel.positions[i, 2], reverse=True):
            dists = host_rel.get_distances(oi, h_indices, mic=True)
            near_h = [h_indices[k] for k, d in enumerate(dists) if d <= 1.10]
            if near_h:
                _try_insert_into_xh_bond(oi, near_h[0], 1.36, "Cov_Bicarbonate")
                break

    return products


def build_v6_co2_and_h2o_seeds(host_rel):
    """
    Build BOTH intact docking seeds (Mod_Proximal & Distal_Terrace) AND explicit covalent
    carbamate / bicarbonate product seeds for CO2, plus symmetric 2-basin H2O seeds!
    """
    n_slab = host_rel.info["n_slab_atoms"]
    n_host = len(host_rel)
    old_idx = list(host_rel.constraints[0].get_indices())
    top_metals = find_ordered_top_metals(host_rel, n_slab)

    if n_host > n_slab:
        mod_indices = list(range(n_slab, n_host))
        _, d_m_mod = get_distances(host_rel.positions[top_metals], host_rel.positions[mod_indices], cell=host_rel.cell, pbc=host_rel.pbc)
        distal_m = top_metals[int(np.argmax(d_m_mod.min(axis=1)))]
    else:
        distal_m = top_metals[0]

    slab_ox = [i for i in range(n_slab) if host_rel[i].symbol == "O"]
    z_o = np.array([host_rel.positions[i, 2] for i in slab_ox])
    top_ox = [i for i in slab_ox if host_rel.positions[i, 2] >= z_o.max() - 0.75]
    distal_o = min(top_ox, key=lambda oi: host_rel.get_distance(oi, distal_m, mic=True))

    m_pos = host_rel.positions[distal_m].copy()
    o_pos = host_rel.positions[distal_o].copy()

    def _pack(ads):
        c = host_rel.copy()
        c.extend(ads)
        c.set_constraint(FixAtoms(indices=old_idx))
        return c


    c_carb_pos = o_pos + np.array([0.0, 0.0, 1.48])
    vec_om, _ = get_distances([o_pos], [m_pos], cell=host_rel.cell, pbc=host_rel.pbc)
    ang = float(math.atan2(vec_om[0, 0, 1], vec_om[0, 0, 0]))
    ax = np.array([math.cos(ang), math.sin(ang)])
    co2_d1 = ensure_adsorbate_clearance(
        host_rel,
        Atoms(["C", "O", "O"], positions=[c_carb_pos, c_carb_pos + [1.14 * ax[0], 1.14 * ax[1], 0.51], c_carb_pos + [-1.14 * ax[0], -1.14 * ax[1], 0.51]]),
        min_d=1.45,
    )
    c_d2 = m_pos + np.array([0.0, 0.0, 2.48])
    co2_d2 = ensure_adsorbate_clearance(
        host_rel, Atoms(["C", "O", "O"], positions=[c_d2, c_d2 + [1.16, 0, 0], c_d2 - [1.16, 0, 0]]), min_d=1.65
    )
    co2_distal = [("Distal_Carbonate", _pack(co2_d1), True), ("Distal_Linear", _pack(co2_d2), False)]


    w_d1_o = m_pos + np.array([0.0, 0.0, 2.12])
    w_d1 = ensure_adsorbate_clearance(
        host_rel, Atoms(["O", "H", "H"], positions=[w_d1_o, w_d1_o + [0.76, 0.59, 0.15], w_d1_o + [-0.76, 0.59, 0.15]]), min_d=1.60
    )
    w_d2_o = 0.5 * (m_pos + o_pos) + np.array([0.2, 0.2, 2.18])
    w_d2 = ensure_adsorbate_clearance(
        host_rel, Atoms(["O", "H", "H"], positions=[w_d2_o, w_d2_o + [0.76, -0.59, -0.10], w_d2_o + [-0.76, -0.59, 0.20]]), min_d=1.58
    )
    h2o_distal = [("Distal_Metal_Top", _pack(w_d1), False), ("Distal_Bridge_HB", _pack(w_d2), False)]

    co2_mod_intact = []
    co2_covalent = []
    h2o_mod = []

    if n_host > n_slab:
        mod_n = [i for i in range(n_slab, n_host) if host_rel[i].symbol == "N"]
        mod_polar = [i for i in range(n_slab, n_host) if host_rel[i].symbol in ["N", "O"]]
        mod_polar.sort(key=lambda i: host_rel.positions[i, 2])
        top_polar = mod_polar[-1]
        t_idx = mod_n[-1] if mod_n else top_polar
        t_pos = host_rel.positions[t_idx].copy()
        cent_xy = host_rel.positions[n_slab:n_host, :2].mean(axis=0)
        out_xy = t_pos[:2] - cent_xy
        out_n = float(np.linalg.norm(out_xy))
        out_u = (out_xy / out_n) if out_n > 0.15 else np.array([1.0, 0.0])

        c_m1 = t_pos + np.array([0.65 * out_u[0], 0.65 * out_u[1], 1.85])
        co2_m1 = ensure_adsorbate_clearance(
            host_rel,
            Atoms(["C", "O", "O"], positions=[c_m1, c_m1 + [1.14, 0, 0.42], c_m1 + [-1.14, 0, 0.42]]),
            min_d=1.52,
            step_vec=(0.20 * out_u[0], 0.20 * out_u[1], 0.14),
        )
        co2_mod_intact = [("Mod_Intact_Pocket", _pack(co2_m1), False)]
        co2_covalent = build_covalent_co2_product_poses(host_rel)

        w_m1_o = t_pos + np.array([0.95 * out_u[0], 0.95 * out_u[1], 1.95])
        w_m1 = ensure_adsorbate_clearance(
            host_rel,
            Atoms(["O", "H", "H"], positions=[w_m1_o, w_m1_o + [0.76, 0.59, 0.10], w_m1_o + [-0.76, 0.59, 0.10]]),
            min_d=1.58,
            step_vec=(0.20 * out_u[0], 0.20 * out_u[1], 0.14),
        )
        h2o_mod = [("Mod_HB_Pocket", _pack(w_m1), False)]

    return co2_distal, co2_mod_intact, co2_covalent, h2o_distal, h2o_mod


def classify_v6_co2_mode(atoms_complex):
    n_total = len(atoms_complex)
    n_slab = atoms_complex.info["n_slab_atoms"]
    c_idx, o1_idx, o2_idx = n_total - 3, n_total - 2, n_total - 1
    d_co1 = atoms_complex.get_distance(c_idx, o1_idx, mic=True)
    d_co2 = atoms_complex.get_distance(c_idx, o2_idx, mic=True)
    ang = atoms_complex.get_angle(o1_idx, c_idx, o2_idx, mic=True)

    host_indices = list(range(c_idx))
    min_d_c = float(atoms_complex.get_distances(c_idx, host_indices, mic=True).min())
    if min_d_c > 4.05 or max(d_co1, d_co2) > 1.48 or min(d_co1, d_co2) < 0.92:
        return "Class5_Desorbed_Or_Broken", float(ang), min_d_c

    mod_n = [i for i in range(n_slab, c_idx) if atoms_complex[i].symbol == "N"]
    if mod_n:
        d_cn = float(atoms_complex.get_distances(c_idx, mod_n, mic=True).min())
        if d_cn <= 1.65 and ang <= 145.0:
            return "Class3_Covalent_Carbamate", float(ang), d_cn

    mod_o = [i for i in range(n_slab, c_idx) if atoms_complex[i].symbol == "O"]
    if mod_o:
        d_co_m = float(atoms_complex.get_distances(c_idx, mod_o, mic=True).min())
        if d_co_m <= 1.60 and ang <= 145.0:
            return "Class3_Covalent_Bicarbonate", float(ang), d_co_m

    surf_o = [i for i in range(n_slab) if atoms_complex[i].symbol == "O"]
    d_cs = float(atoms_complex.get_distances(c_idx, surf_o, mic=True).min())
    if d_cs <= 1.62 and ang <= 148.0:
        return "Class4_Terrace_Carbonate", float(ang), d_cs

    if ang < 162.0 and min_d_c <= 2.45:
        return "Class2_Bent_Lewis", float(ang), min_d_c

    return "Class1_Physisorbed", float(ang), min_d_c


def write_vasp5_selective_poscar(path, atoms_obj):
    fixed_orig = set()
    for c in atoms_obj.constraints:
        if isinstance(c, FixAtoms):
            fixed_orig.update(int(i) for i in c.get_indices())

    unique_syms = []
    for s in atoms_obj.get_chemical_symbols():
        if s not in unique_syms:
            unique_syms.append(s)

    order = []
    for s in unique_syms:
        order.extend([i for i, sym in enumerate(atoms_obj.get_chemical_symbols()) if sym == s])

    grouped = atoms_obj[order]
    new_fixed = [new_i for new_i, old_i in enumerate(order) if old_i in fixed_orig]
    if new_fixed:
        grouped.set_constraint(FixAtoms(indices=new_fixed))
    else:
        grouped.set_constraint()

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    write(path, grouped, format="vasp", direct=True, vasp5=True)
    return unique_syms
