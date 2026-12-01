"""Evaluate archived v6 structures with SevenNet, Orb-v3, and UMA."""


import os
import sys
import json
import time
import math
import argparse
import warnings
import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"

from ase import Atoms
from ase.io import read as ase_read

EV2KJ = 96.48533212


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poscar-dirs", nargs="+", required=True, help="One or more poscars_v6 directories")
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--only-ids-file", default="", help="Optional text file of System_IDs to score")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)

    allow_ids = None
    if args.only_ids_file and os.path.isfile(args.only_ids_file):
        with open(args.only_ids_file, "r", encoding="utf-8") as f:
            allow_ids = set(l.strip() for l in f if l.strip())

    done_ids = set()
    if os.path.isfile(args.out_csv):
        try:
            done_ids.update(pd.read_csv(args.out_csv)["System_ID"].dropna().tolist())
        except Exception:
            pass


    todo = []
    seen_todo = set()
    for pdir in args.poscar_dirs:
        if not os.path.isdir(pdir):
            continue
        for entry in sorted(os.listdir(pdir)):
            if "__" not in entry or entry in done_ids or entry in seen_todo:
                continue
            if allow_ids is not None and entry not in allow_ids:
                continue
            sdir = os.path.join(pdir, entry)
            f_h = os.path.join(sdir, "POSCAR_host")
            f_c = os.path.join(sdir, "POSCAR_co2_win")
            f_w = os.path.join(sdir, "POSCAR_h2o_win")
            if all(os.path.isfile(x) and os.path.getsize(x) > 100 for x in (f_h, f_c, f_w)):
                todo.append((entry, f_h, f_c, f_w))
                seen_todo.add(entry)

    if not todo:
        print(f"[4Lab-Scorer] 0 new systems to score ({len(done_ids)} already scored).")
        return

    print(f"[4Lab-Scorer] Scoring {len(todo)} new candidate sets across SevenNet-i12 + UMA-1.2.1 + Orb-v3...", flush=True)
    t0 = time.perf_counter()

    from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator
    from sevenn.calculator import SevenNetCalculator
    from orb_models.forcefield import pretrained
    from orb_models.forcefield.inference.calculator import ORBCalculator
    from fairchem.core import FAIRChemCalculator, pretrained_mlip

    d3 = TorchDFTD3Calculator(device="cpu", damping="bj", xc="pbe")
    s7_odac = SevenNetCalculator("7net-omni-i12", modal="odac23", device="cpu", enable_cueq=False, enable_flash=False)
    off1, adap1 = pretrained.orb_v3_conservative_inf_omat(device="cpu", precision="float32-highest", compile=False)
    orb_omat = ORBCalculator(off1, atoms_adapter=adap1, device="cpu")
    pu_uma = pretrained_mlip.get_predict_unit("uma-s-1p2p1", device="cpu")

    co2 = Atoms("CO2", positions=[[0, 0, 0], [0, 0, 1.162], [0, 0, -1.162]], cell=[18, 18, 18], pbc=True); co2.center()
    h2o = Atoms("OH2", positions=[[0, 0, 0], [0.757, 0.586, 0], [-0.757, 0.586, 0]], cell=[18, 18, 18], pbc=True); h2o.center()

    structs = {"__CO2__": co2, "__H2O__": h2o}
    for sid, fh, fc, fw in todo:
        structs[f"{sid}::h"] = ase_read(fh, format="vasp")
        structs[f"{sid}::c"] = ase_read(fc, format="vasp")
        structs[f"{sid}::w"] = ase_read(fw, format="vasp")

    e_d3, e_s7, e_orb, e_uma_omat, e_uma_omol = {}, {}, {}, {}, {}
    for k, at in structs.items():
        b = at.copy(); b.pbc = True; b.calc = d3; e_d3[k] = float(b.get_potential_energy())
        a1 = at.copy(); a1.pbc = True; a1.calc = s7_odac; e_s7[k] = float(a1.get_potential_energy())
        a2 = at.copy(); a2.pbc = True; a2.calc = orb_omat; e_orb[k] = float(a2.get_potential_energy())


    tc_omat = FAIRChemCalculator(pu_uma, task_name="omat")
    for k, at in structs.items():
        a = at.copy(); a.pbc = True; a.info["charge"] = 0; a.info["spin"] = 1; a.calc = tc_omat
        e_uma_omat[k] = float(a.get_potential_energy())


    tc_omol = FAIRChemCalculator(pu_uma, task_name="omol")
    for k, at in structs.items():
        if k == "__CO2__" or k.endswith("::h") or k.endswith("::c"):
            a = at.copy(); a.pbc = True; a.info["charge"] = 0; a.info["spin"] = 1; a.calc = tc_omol
            e_uma_omol[k] = float(a.get_potential_energy())

    rows = []
    for sid, _, _, _ in todo:
        kh, kc, kw = f"{sid}::h", f"{sid}::c", f"{sid}::w"
        d3_c = (e_d3[kc] - e_d3[kh] - e_d3["__CO2__"]) * EV2KJ
        d3_w = (e_d3[kw] - e_d3[kh] - e_d3["__H2O__"]) * EV2KJ

        s7_c = (e_s7[kc] - e_s7[kh] - e_s7["__CO2__"]) * EV2KJ
        s7_w = (e_s7[kw] - e_s7[kh] - e_s7["__H2O__"]) * EV2KJ

        uma_c = (e_uma_omat[kc] - e_uma_omat[kh] - e_uma_omat["__CO2__"]) * EV2KJ
        uma_w = (e_uma_omat[kw] - e_uma_omat[kh] - e_uma_omat["__H2O__"]) * EV2KJ
        uma_c_d3 = uma_c + d3_c
        uma_w_d3 = uma_w + d3_w
        uma_omol_c = (e_uma_omol[kc] - e_uma_omol[kh] - e_uma_omol["__CO2__"]) * EV2KJ

        orb_c_d3 = (e_orb[kc] - e_orb[kh] - e_orb["__CO2__"]) * EV2KJ + d3_c
        orb_w_nod3 = (e_orb[kw] - e_orb[kh] - e_orb["__H2O__"]) * EV2KJ

        rows.append({
            "System_ID": sid,
            "dE_CO2_7Net_i12_odac23_kJ": round(s7_c, 2),
            "dE_H2O_7Net_i12_odac23_kJ": round(s7_w, 2),
            "dE_CO2_UMA_omat_kJ": round(uma_c, 2),
            "dE_H2O_UMA_omat_kJ": round(uma_w, 2),
            "ddE_UMA_omatD3_kJ": round(uma_c_d3 - uma_w_d3, 2),
            "dE_CO2_UMA_omol_kJ": round(uma_omol_c, 2),
            "dE_CO2_Orb_v3_D3_kJ": round(orb_c_d3, 2),
            "dE_H2O_Orb_v3_noD3_kJ": round(orb_w_nod3, 2),
            "dE_CO2_Top2_7Net_UMA_kJ": round(0.5 * (s7_c + uma_c), 2),
            "dE_H2O_Top2_7Net_UMA_kJ": round(0.5 * (s7_w + uma_w), 2),
        })

    pd.DataFrame(rows).to_csv(args.out_csv, mode="a", header=not os.path.exists(args.out_csv), index=False)
    print(f"[4Lab-Scorer] Scored {len(rows)} systems in {time.perf_counter()-t0:.1f}s -> {args.out_csv}", flush=True)


if __name__ == "__main__":
    main()
