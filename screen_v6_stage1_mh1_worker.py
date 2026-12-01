"""Run one v6 MACE-MH-1 screening partition."""


import os
import sys
import time
import math
import argparse
from pathlib import Path

from screening_inputs import DEFAULT_REFERENCE_CSV, load_reference_energies, small_molecule, write_reference_energies
import warnings
import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"

from ase import Atoms
from ase.io import read as ase_read
from ase.constraints import FixAtoms
from ase.optimize import FIRE, LBFGS

from v6_core_library import (
    EV_TO_KJMOL,
    build_v6_slabs,
    build_v6_modifiers,
    max_d_anchor_for_slab,
    build_3tilt_host_candidates,
    compute_d_anchor,
    build_v6_co2_and_h2o_seeds,
    classify_v6_co2_mode,
    write_vasp5_selective_poscar,
)


def get_size_sorted_slab_keys(slabs_dict):
    return sorted(slabs_dict.keys(), key=lambda k: (len(slabs_dict[k]), k))


def load_mh1_suite(model_path, device="cpu"):
    from mace.calculators import mace_mp
    from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator

    t0 = time.time()
    return {
        "r2s_f32": mace_mp(model=model_path, default_dtype="float32", device=device, head="matpes_r2scan"),
        "omol_f32": mace_mp(model=model_path, default_dtype="float32", device=device, head="omol"),
        "r2s_f64": mace_mp(model=model_path, default_dtype="float64", device=device, head="matpes_r2scan"),
        "omat_f64": mace_mp(model=model_path, default_dtype="float64", device=device, head="omat_pbe"),
        "omol_f64": mace_mp(model=model_path, default_dtype="float64", device=device, head="omol"),
        "d3": TorchDFTD3Calculator(device=device, damping="bj", xc="pbe"),
        "load_s": round(time.time() - t0, 1),
    }


def eval_mh1_heads(atoms_obj, suite):
    a = atoms_obj.copy()
    a.pbc = [True, True, True]
    out = {}
    try:
        bd = a.copy(); bd.calc = suite["d3"]
        out["D3"] = float(bd.get_potential_energy())
    except Exception:
        out["D3"] = np.nan

    for k, c in (("r2s", suite["r2s_f64"]), ("omat", suite["omat_f64"]), ("omol", suite["omol_f64"])):
        try:
            b = a.copy(); b.calc = c
            v = float(b.get_potential_energy())
            out[k] = v if math.isfinite(v) and abs(v) < 1e6 else np.nan
        except Exception:
            out[k] = np.nan
    return out


def relax_mh1(atoms_obj, calc_f32, calc_f64=None, fmax=0.045, steps=75):
    work = atoms_obj.copy()
    work.pbc = [True, True, True]
    work.calc = calc_f32
    t0 = time.perf_counter()

    f_init = float(np.max(np.linalg.norm(work.get_forces(), axis=1)))
    st = 0
    if f_init > 1.50 and steps > 10:
        opt_f = FIRE(work, maxstep=0.10, logfile=None)
        opt_f.run(fmax=0.45, steps=min(22, max(8, steps // 3)))
        st += opt_f.get_number_of_steps()

    rem = max(4, steps - st)
    opt = LBFGS(work, maxstep=0.08, memory=15, logfile=None)
    opt.run(fmax=fmax, steps=rem)
    st += opt.get_number_of_steps()

    if calc_f64 is not None:
        work.calc = calc_f64
        f_fin = float(np.max(np.linalg.norm(work.get_forces(), axis=1)))
        if f_fin > fmax and st < steps + 12:
            opt64 = LBFGS(work, maxstep=0.06, memory=12, logfile=None)
            opt64.run(fmax=fmax, steps=min(15, max(4, steps + 12 - st)))
            st += opt64.get_number_of_steps()
            f_fin = float(np.max(np.linalg.norm(work.get_forces(), axis=1)))
    else:
        f_fin = float(np.max(np.linalg.norm(work.get_forces(), axis=1)))

    e_fin = float(work.get_potential_energy())
    return work, e_fin, f_fin, st, time.perf_counter() - t0


def ensure_v6_refs(mods_dict, suite, cache_path, log_fn):
    if os.path.isfile(cache_path):
        data = load_reference_energies(cache_path)
        if "CO2" in data and "H2O" in data and len(data.get("mods", {})) == len(mods_dict) - 1:
            log_fn(f"Loaded cached v6 gas & {len(data['mods'])} modifier refs from {cache_path}")
            return data

    log_fn("Computing v6 gas (CO2, H2O) & 49 modifier references in MACE-MH-1...")
    co2 = small_molecule("CO2")
    co2.cell = [18, 18, 18]
    co2.pbc = True
    co2.center()
    co2_r, _, _, _, _ = relax_mh1(co2, suite["omol_f32"], suite["r2s_f64"], fmax=0.015, steps=40)

    h2o = small_molecule("H2O")
    h2o.cell = [18, 18, 18]
    h2o.pbc = True
    h2o.center()
    h2o_r, _, _, _, _ = relax_mh1(h2o, suite["omol_f32"], suite["r2s_f64"], fmax=0.015, steps=40)

    refs = {"CO2": eval_mh1_heads(co2_r, suite), "H2O": eval_mh1_heads(h2o_r, suite), "mods": {}}
    for mk, mspec in mods_dict.items():
        if mspec["mol"] is None:
            continue

        ev_sum = {"r2s": 0.0, "omat": 0.0, "omol": 0.0, "D3": 0.0}
        m_list = [mspec["mol"]] + ([mspec["mol2"]] if mspec["n_mod"] >= 2 else [])
        for m_at in m_list:
            mb = m_at.copy(); mb.cell = [20.0, 20.0, 20.0]; mb.pbc = [True, True, True]; mb.center()
            mr, _, _, _, _ = relax_mh1(mb, suite["omol_f32"], suite["r2s_f64"], fmax=0.030, steps=60)
            em = eval_mh1_heads(mr, suite)
            for k in ev_sum:
                ev_sum[k] += em[k]
        refs["mods"][mk] = ev_sum

    write_reference_energies(cache_path, refs)
    log_fn(f"Saved v6 references to {cache_path}")
    return refs


def condition_v6_slab(slab_key, raw_slab, suite, slab_poscar_dir, slab_csv_path, log_fn):
    poscar_path = os.path.join(slab_poscar_dir, f"POSCAR_slab_{slab_key}")
    if os.path.isfile(poscar_path) and os.path.getsize(poscar_path) > 100:
        best_slab = ase_read(poscar_path, format="vasp")
        best_slab.info.update(raw_slab.info)
        ev_slab = eval_mh1_heads(best_slab, suite)
        log_fn(f"Loaded pre-conditioned v6 slab {slab_key}")
        return {"atoms": best_slab, "ev": ev_slab, "fmax": 0.018}

    fixed_idx = list(raw_slab.constraints[0].get_indices())
    free_idx = [i for i in range(len(raw_slab)) if i not in set(fixed_idx)]
    trajs = [(0.00, None), (0.04, 20261111), (0.06, 20261112), (0.08, 20261113)]
    results = []
    t0 = time.perf_counter()

    for sigma, seed in trajs:
        cand = raw_slab.copy()
        if sigma > 0.0 and seed is not None:
            rng = np.random.default_rng(seed)
            cand.positions[free_idx] += rng.normal(0.0, sigma, size=(len(free_idx), 3))
        cand.set_constraint(FixAtoms(indices=fixed_idx))
        rel, e_val, f_val, st, _ = relax_mh1(cand, suite["r2s_f32"], suite["r2s_f64"], fmax=0.020, steps=130)
        results.append((e_val, f_val, st, sigma, rel))

    e_unpert = results[0][0]
    results.sort(key=lambda x: x[0])
    e_best, f_best, st_best, win_sigma, best_slab = results[0]
    rattle_drop_kj = max(0.0, (e_unpert - e_best) * EV_TO_KJMOL)
    ev_slab = eval_mh1_heads(best_slab, suite)
    write_vasp5_selective_poscar(poscar_path, best_slab)

    row = {
        "Slab_ID": slab_key, "N_Slab": len(best_slab),
        "Lat_a_A": best_slab.info["lat_a_A"], "Lat_b_A": best_slab.info["lat_b_A"],
        "Win_Sigma_A": win_sigma, "Rattle_Drop_kJ": round(rattle_drop_kj, 2),
        "fmax_Slab_eVA": round(f_best, 4), "Cond_Time_s": round(time.perf_counter() - t0, 1),
    }
    pd.DataFrame([row]).to_csv(slab_csv_path, mode="a", header=not os.path.exists(slab_csv_path), index=False)
    log_fn(f"Conditioned {slab_key}: fmax={f_best:.4f}, rattle_drop={rattle_drop_kj:.1f} kJ ({row['Cond_Time_s']}s)")
    return {"atoms": best_slab, "ev": ev_slab, "fmax": f_best}


def settle_host_3tilts(base_slab, m_spec, suite):
    """Coarse-relax all 3 tilt angles (20 steps) and fully relax the ground-state host conformer!"""
    tilt_cands = build_3tilt_host_candidates(base_slab, m_spec)
    if len(tilt_cands) == 1:
        tag, h0 = tilt_cands[0]
        if m_spec["n_mod"] == 0:
            return h0, 0.018, tag
        rel, _, f_val, _, _ = relax_mh1(h0, suite["r2s_f32"], suite["r2s_f64"], fmax=0.042, steps=75)
        return rel, f_val, tag

    coarse = []
    for tag, h_init in tilt_cands:
        c_rel, e_c, _, _, _ = relax_mh1(h_init, suite["r2s_f32"], None, fmax=0.07, steps=20)
        coarse.append((e_c, tag, c_rel))
    coarse.sort(key=lambda x: x[0])
    _, win_tilt, win_coarse = coarse[0]
    full_h, _, f_h, _, _ = relax_mh1(win_coarse, suite["r2s_f32"], suite["r2s_f64"], fmax=0.042, steps=75)
    return full_h, f_h, win_tilt


def relax_seed_group(seeds, old_idx, suite, is_covalent=False, full_steps=72):
    if not seeds:
        return None
    coarse = []
    for tag, comb, precond in seeds:
        w = comb.copy()
        w.set_constraint(FixAtoms(indices=old_idx))
        if is_covalent:

            p_rel, _, _, _, _ = relax_mh1(w, suite["omol_f32"], None, fmax=0.12, steps=16)
            c_rel, e_c, _, _, _ = relax_mh1(p_rel, suite["r2s_f32"], None, fmax=0.07, steps=20)
        else:
            c_rel, e_c, _, _, _ = relax_mh1(w, suite["r2s_f32"], None, fmax=0.07, steps=22)
        coarse.append((e_c, tag, c_rel))
    coarse.sort(key=lambda x: x[0])
    _, win_tag, win_c = coarse[0]
    full_rel, e_f, f_f, st_f, _ = relax_mh1(win_c, suite["r2s_f32"], suite["r2s_f64"], fmax=0.042, steps=full_steps)
    return {"atoms": full_rel, "e_r2s": e_f, "fmax": f_f, "steps": st_f, "tag": win_tag}


def calc_mh1_de(ev_c, ev_h, ev_g):
    d3_v = (ev_c["D3"] - ev_h["D3"] - ev_g["D3"]) * EV_TO_KJMOL
    r2s = (ev_c["r2s"] - ev_h["r2s"] - ev_g["r2s"]) * EV_TO_KJMOL
    omat_d3 = (ev_c["omat"] - ev_h["omat"] - ev_g["omat"]) * EV_TO_KJMOL + d3_v
    omol = (ev_c["omol"] - ev_h["omol"] - ev_g["omol"]) * EV_TO_KJMOL
    mean3 = float(np.nanmean([r2s, omat_d3, omol]))
    return {"r2s": r2s, "omat_d3": omat_d3, "omol": omol, "mean3": mean3}


def evaluate_v6_system(sys_id, s_key, m_key, slab_entry, m_spec, refs, suite, bare_cache, poscar_root):
    t0 = time.perf_counter()
    base_slab = slab_entry["atoms"]
    ev_slab = slab_entry["ev"]
    n_slab = len(base_slab)
    n_mod = m_spec["n_mod"]
    d_cut = max_d_anchor_for_slab(s_key)


    host_1a, f_host, win_tilt = settle_host_3tilts(base_slab, m_spec, suite)
    n_host = len(host_1a)
    old_idx = list(host_1a.constraints[0].get_indices())

    if n_mod == 0:
        ev_host = ev_slab
        d_anchor = 0.0
        e_graft_r2s = 0.0
    else:
        ev_host = eval_mh1_heads(host_1a, suite)
        d_anchor = compute_d_anchor(host_1a)
        ev_mod = refs["mods"][m_key]
        e_graft_r2s = ((ev_host["r2s"] - ev_slab["r2s"] - ev_mod["r2s"]) / float(n_mod)) * EV_TO_KJMOL


    c_dist_s, c_mod_s, c_cov_s, w_dist_s, w_mod_s = build_v6_co2_and_h2o_seeds(host_1a)

    res_dist = relax_seed_group(c_dist_s, old_idx, suite, is_covalent=False, full_steps=68)
    res_mod = relax_seed_group(c_mod_s, old_idx, suite, is_covalent=False, full_steps=68) if n_mod > 0 else None
    res_cov = relax_seed_group(c_cov_s, old_idx, suite, is_covalent=True, full_steps=75) if (n_mod > 0 and c_cov_s) else None

    ch_list = [("Distal_Terrace", res_dist)]
    if res_mod is not None:
        ch_list.append(("Mod_Intact", res_mod))
    if res_cov is not None:
        ch_list.append(("Covalent_Product", res_cov))

    scored_channels = []
    for ch_name, r_obj in ch_list:
        ev_c = eval_mh1_heads(r_obj["atoms"], suite)
        de_d = calc_mh1_de(ev_c, ev_host, refs["CO2"])
        rxn_cls, ang_v, dc_v = classify_v6_co2_mode(r_obj["atoms"])
        scored_channels.append((de_d["r2s"], ch_name, r_obj, de_d, rxn_cls, ang_v, dc_v, ev_c))

    scored_channels.sort(key=lambda x: x[0])
    _, win_ch, co2_win_res, c_glob, rxn_glob, ang_glob, dc_glob, ev_co2_win = scored_channels[0]


    mod_chs = [x for x in scored_channels if x[1] in ("Covalent_Product", "Mod_Intact")]
    de_co2_mod_best = mod_chs[0][3]["r2s"] if mod_chs else c_glob["r2s"]
    rxn_mod_best = mod_chs[0][4] if mod_chs else rxn_glob


    graft_ok = (n_mod == 0) or (d_anchor <= d_cut and math.isfinite(e_graft_r2s) and e_graft_r2s <= -12.0)
    co2_viable = any(
        math.isfinite(v) and (-130.0 <= v <= -20.0)
        for v in (c_glob["r2s"], c_glob["omat_d3"], c_glob["omol"], de_co2_mod_best)
    )
    run_h2o = bool((n_mod == 0) or (graft_ok and co2_viable and ("Class5" not in rxn_glob)))

    fold_kj = 0.0
    host_ref = host_1a
    if run_h2o:
        w_dist_res = relax_seed_group(w_dist_s, old_idx, suite, is_covalent=False, full_steps=65)
        w_mod_res = relax_seed_group(w_mod_s, old_idx, suite, is_covalent=False, full_steps=65) if (n_mod > 0 and w_mod_s) else w_dist_res
        h2o_win_res = w_dist_res if w_dist_res["e_r2s"] <= w_mod_res["e_r2s"] else w_mod_res
        win_h2o_ch = "Distal_Terrace" if w_dist_res["e_r2s"] <= w_mod_res["e_r2s"] else "Mod_Pocket"


        if n_mod > 0 and win_ch != "Covalent_Product":
            hs = co2_win_res["atoms"][:-3].copy()
            hs.set_constraint(FixAtoms(indices=old_idx))
            hp, e_hp, f_hp, _, _ = relax_mh1(hs, suite["r2s_f32"], suite["r2s_f64"], fmax=0.042, steps=45)
            fold_kj = max(0.0, (ev_host["r2s"] - e_hp) * EV_TO_KJMOL)
            if fold_kj > 1.0:
                host_ref, f_host = hp, f_hp
                ev_host = eval_mh1_heads(host_ref, suite)
                c_glob = calc_mh1_de(ev_co2_win, ev_host, refs["CO2"])

        ev_h2o_win = eval_mh1_heads(h2o_win_res["atoms"], suite)
        w_glob = calc_mh1_de(ev_h2o_win, ev_host, refs["H2O"])
        fmax_h2o = h2o_win_res["fmax"]

        if n_mod == 0:
            bare_cache[s_key] = {"co2_r2s": c_glob["r2s"], "h2o_r2s": w_glob["r2s"]}


        s_dir = os.path.join(poscar_root, sys_id)
        write_vasp5_selective_poscar(os.path.join(s_dir, "POSCAR_host"), host_ref)
        write_vasp5_selective_poscar(os.path.join(s_dir, "POSCAR_co2_win"), co2_win_res["atoms"])
        write_vasp5_selective_poscar(os.path.join(s_dir, "POSCAR_h2o_win"), h2o_win_res["atoms"])
        if res_cov is not None:
            write_vasp5_selective_poscar(os.path.join(s_dir, "POSCAR_co2_covalent"), res_cov["atoms"])
    else:
        w_glob = {"r2s": np.nan, "omat_d3": np.nan, "omol": np.nan, "mean3": np.nan}
        win_h2o_ch = "Skipped"
        fmax_h2o = np.nan

    bare_c = bare_cache.get(s_key, {}).get("co2_r2s", np.nan)
    shift_vs_bare = (c_glob["r2s"] - bare_c) if (n_mod > 0 and math.isfinite(bare_c)) else 0.0


    not_bare_clone = (n_mod == 0) or (win_ch != "Distal_Terrace") or (abs(shift_vs_bare) >= 8.0)
    ready_for_4lab = bool(
        run_h2o
        and graft_ok
        and not_bare_clone
        and (co2_win_res["fmax"] <= 0.048)
        and (math.isfinite(fmax_h2o) and fmax_h2o <= 0.048)
        and (fold_kj <= 15.0)
    )

    def _r(v, nd=2):
        return round(float(v), nd) if (v is not None and math.isfinite(v)) else np.nan

    return {
        "System_ID": sys_id,
        "Slab_ID": s_key,
        "Modifier_ID": m_key,
        "Mod_Class": m_spec["class"],
        "N_Mod": n_mod,
        "N_Slab": n_slab,
        "N_Total_CO2": n_host + 3,
        "Win_Host_Tilt": win_tilt,
        "d_Anchor_A": _r(d_anchor, 3),
        "E_Graft_MH1_r2s_kJ": _r(e_graft_r2s, 2),
        "Win_CO2_Channel": win_ch,
        "Win_CO2_Pose": co2_win_res["tag"],
        "Rxn_Class_Win": rxn_glob,
        "Rxn_Class_ModBest": rxn_mod_best,
        "Angle_OCO_deg": _r(ang_glob, 1),
        "d_C_Site_A": _r(dc_glob, 3),
        "dE_CO2_MH1_r2scan_kJ": _r(c_glob["r2s"], 2),
        "dE_CO2_MH1_omatD3_kJ": _r(c_glob["omat_d3"], 2),
        "dE_CO2_MH1_omol_kJ": _r(c_glob["omol"], 2),
        "dE_CO2_ModBest_r2s_kJ": _r(de_co2_mod_best, 2),
        "Shift_CO2_vs_Bare_kJ": _r(shift_vs_bare, 2),
        "dE_H2O_MH1_r2scan_kJ": _r(w_glob["r2s"], 2),
        "dE_H2O_MH1_omatD3_kJ": _r(w_glob["omat_d3"], 2),
        "ddE_MH1_r2scan_kJ": _r(c_glob["r2s"] - w_glob["r2s"], 2) if run_h2o else np.nan,
        "Win_H2O_Channel": win_h2o_ch,
        "fmax_Host_eVA": _r(f_host, 4),
        "fmax_CO2_eVA": _r(co2_win_res["fmax"], 4),
        "fmax_H2O_eVA": _r(fmax_h2o, 4),
        "Fold_Host_kJ": _r(fold_kj, 2),
        "H2O_Evaluated": run_h2o,
        "Ready_For_4Lab_Score": ready_for_4lab,
        "Wall_Time_s": round(time.perf_counter() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--node-id", required=True)
    ap.add_argument("--slab-indices", required=True)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--reverse-mods", action="store_true")
    ap.add_argument("--reference-csv", type=Path, default=DEFAULT_REFERENCE_CSV)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    os.makedirs(args.work_dir, exist_ok=True)
    poscar_root = os.path.join(args.work_dir, "poscars_v6")
    slab_poscar_dir = os.path.join(poscar_root, "conditioned_slabs")
    os.makedirs(slab_poscar_dir, exist_ok=True)

    out_csv = os.path.join(args.work_dir, f"results_v6_{args.node_id}.csv")
    slab_csv = os.path.join(args.work_dir, f"slabs_v6_{args.node_id}.csv")
    reference_csv = args.reference_csv
    log_path = os.path.join(args.work_dir, "run_v6.log")

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [{args.node_id.upper()}] {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(line + "\n")

    slabs_all = build_v6_slabs()
    mods_all = build_v6_modifiers()
    ordered_slabs = get_size_sorted_slab_keys(slabs_all)
    idx_list = [int(x.strip()) for x in args.slab_indices.split(",") if x.strip()]
    my_slabs = [ordered_slabs[i] for i in idx_list]
    non_bare = [k for k in mods_all.keys() if k != "F01_Bare"]
    if args.reverse_mods:
        non_bare = list(reversed(non_bare))
    mod_keys = ["F01_Bare"] + non_bare
    total_assigned = len(my_slabs) * len(mod_keys)

    log(f"Starting v6.0 Stage-1 MACE-MH-1 Worker | threads={args.threads} | slabs={len(my_slabs)} | systems={total_assigned}")
    suite = load_mh1_suite(args.model_path, device="cpu")
    log(f"Loaded MACE-MH-1 multi-head suite in {suite['load_s']}s")

    refs = ensure_v6_refs(mods_all, suite, reference_csv, log)

    done_ids = set()
    if os.path.isfile(out_csv):
        try:
            done_ids.update(pd.read_csv(out_csv)["System_ID"].dropna().tolist())
            log(f"Resuming: {len(done_ids)} completed systems found in {out_csv}")
        except Exception as e:
            log(f"Resume read note: {e}")

    bare_cache = {}
    cnt = 0
    for s_key in my_slabs:
        rem_mods = [mk for mk in mod_keys if f"{s_key}__{mk}" not in done_ids]
        if not rem_mods:
            cnt += len(mod_keys)
            continue

        slab_entry = condition_v6_slab(s_key, slabs_all[s_key], suite, slab_poscar_dir, slab_csv, log)
        if f"{s_key}__F01_Bare" in done_ids and s_key not in bare_cache:
            _ = evaluate_v6_system(
                f"{s_key}__F01_Bare", s_key, "F01_Bare", slab_entry, mods_all["F01_Bare"], refs, suite, bare_cache, poscar_root
            )

        done_ids = set()
        for sib_csv in sorted(os.listdir(args.work_dir)):
            if sib_csv.startswith("results_v6_") and sib_csv.endswith(".csv"):
                try:
                    done_ids.update(pd.read_csv(os.path.join(args.work_dir, sib_csv))["System_ID"].dropna().tolist())
                except Exception:
                    pass
        for m_key in mod_keys:
            sys_id = f"{s_key}__{m_key}"
            cnt += 1
            if sys_id in done_ids:
                continue

            already_claimed = False
            for sib_csv in os.listdir(args.work_dir):
                if sib_csv.startswith("results_v6_") and sib_csv.endswith(".csv"):
                    try:
                        with open(os.path.join(args.work_dir, sib_csv), "r", encoding="utf-8") as cf:
                            if sys_id + "," in cf.read():
                                already_claimed = True
                                break
                    except Exception:
                        pass
            if already_claimed:
                done_ids.add(sys_id)
                continue
            try:
                row = evaluate_v6_system(
                    sys_id, s_key, m_key, slab_entry, mods_all[m_key], refs, suite, bare_cache, poscar_root
                )
                pd.DataFrame([row]).to_csv(out_csv, mode="a", header=not os.path.exists(out_csv), index=False)
                done_ids.add(sys_id)
                log(
                    f"[{cnt}/{total_assigned}] {sys_id} ({row['Wall_Time_s']}s) | Tilt={row['Win_Host_Tilt']} | "
                    f"Ch={row['Win_CO2_Channel']} ({row['Rxn_Class_Win']}) | "
                    f"CO2_r2s={row['dE_CO2_MH1_r2scan_kJ']} | H2O_r2s={row['dE_H2O_MH1_r2scan_kJ']} | "
                    f"Fold={row['Fold_Host_kJ']} | 4LabReady={row['Ready_For_4Lab_Score']}"
                )
            except Exception as exc:
                log(f"[ERROR] {sys_id} failed: {exc}")

    log(f"COMPLETED ALL {total_assigned} SYSTEMS ON {args.node_id.upper()}!")


if __name__ == "__main__":
    main()
