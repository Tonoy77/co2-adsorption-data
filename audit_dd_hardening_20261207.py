"""Compute verified zero-cost Digital Discovery manuscript hardening metrics from converged DFT outputs & CSVs."""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from ase.io import read as ase_read

ROOT = Path(r"e:\research\CO2_adsorption")
REV_RESULTS = ROOT / "v6_dd_revision_dft" / "results"
S4_DIR = ROOT / "v6_top50_stage4_dft_results"
SLAB20_POSCAR = (
    ROOT
    / "co2-adsorption-data"
    / "kaggle_v6_700_unpacked"
    / "poscars_v6"
    / "Al2O3-a(0001)-OH_t33__F01_Bare"
    / "POSCAR_host"
)
REV50_CSV = ROOT / "revised_50_afm_and_escaped_r49.csv"
MASTER1000_CSV = ROOT / "co2-adsorption-data" / "v6_master_1000_complete.csv"
AFM_METRICS_JSON = ROOT / "afm_revision_metrics_20261206.json"
OUT_JSON = ROOT / "dd_hardening_metrics_20261207.json"

EV_TO_KJ = 96.48533212


def parse_vasp_dir(d: Path, is_gas: bool = False) -> dict:
    incar = (d / "INCAR").read_text(encoding="utf-8", errors="ignore")
    outcar = (d / "OUTCAR").read_text(encoding="utf-8", errors="ignore")
    pos_path = d / "CONTCAR" if (d / "CONTCAR").exists() else d / "POSCAR"
    atoms = ase_read(pos_path, format="vasp")

    if not is_gas:
        kpts = (d / "KPOINTS").read_text(encoding="utf-8", errors="ignore").splitlines()[3].strip()
        kpts_norm = "x".join(kpts.split())
    else:
        kpts = "1  1  1"
        kpts_norm = "1x1x1"

    converged = "reached required accuracy" in outcar
    encut_matches = re.findall(r"ENCUT\s*=\s*([\d.]+)", outcar)
    encut = float(encut_matches[0]) if encut_matches else None
    ivdw_matches = re.findall(r"IVDW\s*=\s*(\d+)", incar)
    ivdw = int(ivdw_matches[0]) if ivdw_matches else None
    e_matches = re.findall(r"energy  without entropy=\s*([-\d.]+)", outcar)
    energy_eV = float(e_matches[-1]) if e_matches else None

    assert converged, f"OUTCAR not converged: {d}"
    assert encut == 500.0, f"Unexpected ENCUT={encut} in {d}"
    assert ivdw == 12, f"Unexpected IVDW={ivdw} in {d}"
    assert energy_eV is not None, f"Missing energy in {d}"

    return {
        "dir": str(d.relative_to(ROOT)),
        "energy_eV": energy_eV,
        "converged": converged,
        "encut_eV": encut,
        "ivdw": ivdw,
        "kpts": kpts_norm,
        "cell_A": [round(float(x), 4) for x in atoms.cell.lengths()],
        "counts": dict(Counter(atoms.get_chemical_symbols())),
        "formula": atoms.get_chemical_formula(),
        "n_atoms": len(atoms),
    }


def compute_modifier_anchoring() -> dict:
    bare_zno = parse_vasp_dir(REV_RESULTS / "bare_zno_host")
    bare_zro2 = parse_vasp_dir(REV_RESULTS / "bare_zro2_host")

    specs = [
        ("R29", "ZnO(10-10)/DBN", "Rank_29_ZnO(10-10)_s48__F46_DBN_Amidine", bare_zno, "gas_mod_dbn"),
        ("R49", "t-ZrO2(101)/MEA", "Rank_49_ZrO2-t(101)_s48__F21_MEA", bare_zro2, "gas_mod_mea"),
        ("R23", "ZnO(10-10)/Piperazine", "Rank_23_ZnO(10-10)_s48__F16_Piperazine", bare_zno, "gas_mod_pip"),
        ("R50", "t-ZrO2(101)/DETA", "Rank_50_ZrO2-t(101)_s48__F15_DETA", bare_zro2, "gas_mod_deta"),
        ("R12", "t-ZrO2(101)/EDA", "Rank_12_ZrO2-t(101)_s48__F12_EDA", bare_zro2, "gas_mod_eda"),
    ]

    out = {}
    for rk, label, host_dirname, bare_info, gas_dirname in specs:
        host_info = parse_vasp_dir(S4_DIR / host_dirname / "host")
        gas_info = parse_vasp_dir(REV_RESULTS / gas_dirname, is_gas=True)

        assert host_info["kpts"] == bare_info["kpts"], (
            f"KPOINTS mismatch for {rk}: host={host_info['kpts']} vs bare={bare_info['kpts']}"
        )
        for a, b in zip(host_info["cell_A"], bare_info["cell_A"]):
            assert abs(a - b) < 1e-3, f"Cell mismatch for {rk}: {host_info['cell_A']} vs {bare_info['cell_A']}"

        expected_counts = Counter(bare_info["counts"]) + Counter(gas_info["counts"])
        assert dict(expected_counts) == host_info["counts"], (
            f"Stoichiometry mismatch for {rk}: bare+gas={dict(expected_counts)} vs host={host_info['counts']}"
        )

        e_bind_eV = host_info["energy_eV"] - bare_info["energy_eV"] - gas_info["energy_eV"]
        e_bind_kJ = e_bind_eV * EV_TO_KJ

        out[rk] = {
            "label": label,
            "E_host_eV": round(host_info["energy_eV"], 8),
            "E_bare_eV": round(bare_info["energy_eV"], 8),
            "E_gas_mod_eV": round(gas_info["energy_eV"], 8),
            "E_bind_mod_eV": round(e_bind_eV, 6),
            "E_bind_mod_kJ": round(e_bind_kJ, 2),
            "kpts": host_info["kpts"],
            "cell_A": [round(x, 2) for x in host_info["cell_A"]],
            "converged": True,
        }
    return out


def compute_slab_geometries(rev50: pd.DataFrame) -> dict:
    # Map Slab_ID -> N_Slab from rev50 (exact count of slab atoms vs modifier atoms)
    nslab_map = rev50.groupby("Slab_ID")["N_Slab"].first().to_dict()
    grouped: dict[str, list[dict]] = {}

    for d in sorted(S4_DIR.glob("Rank_*")):
        h_dir = d / "host"
        rk = int(d.name.split("_")[1])
        row = rev50[rev50["Rank"] == rk].iloc[0]
        slab_id = str(row["Slab_ID"])
        n_slab = int(row["N_Slab"])

        atoms = ase_read(h_dir / "CONTCAR", format="vasp")
        kpts_raw = (h_dir / "KPOINTS").read_text(encoding="utf-8", errors="ignore").splitlines()[3].strip()
        kpts = "x".join(kpts_raw.split())
        fix_idx = atoms.constraints[0].get_indices() if atoms.constraints else []
        n_fix = int(len(fix_idx))

        # Compute slab-only z span (using first N_Slab atoms, unwrapped across z only if needed)
        z_slab = atoms.positions[:n_slab, 2]
        c_len = float(atoms.cell.lengths()[2])
        # Handle any periodic wrapping across z=0/c boundary by checking spread
        z_sorted = np.sort(np.mod(z_slab, c_len))
        diffs = np.diff(np.concatenate([z_sorted, [z_sorted[0] + c_len]]))
        max_gap = float(np.max(diffs))  # vacuum thickness in A
        z_span_slab = c_len - max_gap

        grouped.setdefault(slab_id, []).append({
            "rank": rk,
            "a": float(atoms.cell.lengths()[0]),
            "b": float(atoms.cell.lengths()[1]),
            "c": c_len,
            "n_slab": n_slab,
            "n_fix": n_fix,
            "z_span_slab": z_span_slab,
            "vacuum_A": max_gap,
            "kpts": kpts,
        })

    # Add 20th slab (Al2O3-a(0001)-OH_t33) from Stage-1 host POSCAR
    a20 = ase_read(SLAB20_POSCAR, format="vasp")
    fix20 = a20.constraints[0].get_indices() if a20.constraints else []
    c20 = float(a20.cell.lengths()[2])
    z20 = np.sort(np.mod(a20.positions[:, 2], c20))
    gap20 = float(np.max(np.diff(np.concatenate([z20, [z20[0] + c20]]))))

    slabs_out = []
    for slab_id, items in grouped.items():
        kset = sorted({it["kpts"] for it in items})
        assert len(kset) == 1, f"Inconsistent kpts for {slab_id}: {kset}"
        fixset = sorted({it["n_fix"] for it in items})
        assert len(fixset) == 1, f"Inconsistent n_fix for {slab_id}: {fixset}"
        slabs_out.append({
            "Slab_ID": slab_id,
            "short_name": slab_id.rsplit("_", 1)[0] if re.search(r"_[st]\d+$", slab_id) else slab_id,
            "n_in_top50": len(items),
            "a_A": round(items[0]["a"], 2),
            "b_A": round(items[0]["b"], 2),
            "c_A": round(items[0]["c"], 2),
            "n_slab_atoms": items[0]["n_slab"],
            "n_fixed_atoms": items[0]["n_fix"],
            "slab_z_span_A": round(float(np.mean([it["z_span_slab"] for it in items])), 2),
            "vacuum_A": round(float(np.mean([it["vacuum_A"] for it in items])), 2),
            "kpts": kset[0],
        })

    slabs_out.append({
        "Slab_ID": "Al2O3-a(0001)-OH_t33",
        "short_name": "Al2O3-a(0001)-OH",
        "n_in_top50": 0,
        "a_A": round(float(a20.cell.lengths()[0]), 2),
        "b_A": round(float(a20.cell.lengths()[1]), 2),
        "c_A": round(c20, 2),
        "n_slab_atoms": len(a20),
        "n_fixed_atoms": int(len(fix20)),
        "slab_z_span_A": round(c20 - gap20, 2),
        "vacuum_A": round(gap20, 2),
        "kpts": "— (not in Top-50)",
    })

    slabs_out.sort(key=lambda x: x["Slab_ID"])
    assert len(slabs_out) == 20, f"Expected 20 slabs, got {len(slabs_out)}"
    assert sum(s["n_in_top50"] for s in slabs_out) == 50

    return {
        "n_slabs_total": len(slabs_out),
        "n_slabs_in_top50": sum(1 for s in slabs_out if s["n_in_top50"] > 0),
        "kpts_unique_top50": sorted({s["kpts"] for s in slabs_out if s["n_in_top50"] > 0}),
        "slabs": slabs_out,
    }


def eval_clf_subset(df: pd.DataFrame) -> dict:
    y_true = (df["ddE_Selectivity_Stage4_kJ"] < 0).to_numpy()
    y_dac = df["meets_DAC_criteria"].astype(bool).to_numpy()

    preds = {
        "Selection consensus": df["ddE_Selectivity_SuperCons4_kJ"].to_numpy(),
        "3-model mean": (
            (df["dE_CO2_MH1_r2scan_kJ"] + df["dE_CO2_7Net_i12_odac23_kJ"] + df["dE_CO2_Orb_v3_D3_kJ"]) / 3.0
            - (df["dE_H2O_MH1_r2scan_kJ"] + df["dE_H2O_7Net_i12_odac23_kJ"] + df["dE_H2O_Orb_v3_noD3_kJ"]) / 3.0
        ).to_numpy(),
        "MACE r2SCAN": df["ddE_MH1_r2scan_kJ"].to_numpy(),
        "SevenNet ODAC23": (df["dE_CO2_7Net_i12_odac23_kJ"] - df["dE_H2O_7Net_i12_odac23_kJ"]).to_numpy(),
        "Orb-v3": (df["dE_CO2_Orb_v3_D3_kJ"] - df["dE_H2O_Orb_v3_noD3_kJ"]).to_numpy(),
        "UMA OMat24": df["ddE_UMA_omatD3_kJ"].to_numpy(),
    }

    res = {}
    for name, val in preds.items():
        yp = val < 0.0
        tp = int((yp & y_true).sum())
        fp = int((yp & ~y_true).sum())
        tn = int((~yp & ~y_true).sum())
        fn = int((~yp & y_true).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        fpr = fp / (fp + tn) if (fp + tn) else 0.0
        fnr = fn / (fn + tp) if (fn + tp) else 0.0
        dac_rec = int((yp & y_dac).sum())
        res[name] = {
            "n": len(df),
            "positives": int(y_true.sum()),
            "dac_total": int(y_dac.sum()),
            "TP": tp,
            "FP": fp,
            "TN": tn,
            "FN": fn,
            "precision": round(prec, 3),
            "recall": round(rec, 3),
            "fpr": round(fpr, 3),
            "fnr": round(fnr, 3),
            "dac_hits_recovered": dac_rec,
        }
    return res


def run_arithmetic_audit(rev50: pd.DataFrame, afm_metrics: dict) -> dict:
    # 1. Verify ddG == dG_CO2 - dG_H2O across all 16 DAC hits and bare controls
    max_ddg_err = 0.0
    for h in afm_metrics["revised_dac_hits"]:
        err = abs(h["ddG_kJ"] - (h["dG_CO2_kJ"] - h["dG_H2O_kJ"]))
        max_ddg_err = max(max_ddg_err, err)
        assert err <= 0.015, f"ddG mismatch for {h['rank_id']}: err={err}"

    for key in ("bare_zno", "bare_zro2"):
        b = afm_metrics["bare_oxide_thermochemistry"][key]
        err = abs(b["ddG_kJ"] - (b["dG_CO2_kJ"] - b["dG_H2O_kJ"]))
        max_ddg_err = max(max_ddg_err, err)
        assert err <= 0.015, f"ddG mismatch for {key}: err={err}"

    for _, row in rev50.iterrows():
        err = abs(float(row["ddG_DAC"]) - (float(row["dG_CO2"]) - float(row["dG_H2O"])))
        max_ddg_err = max(max_ddg_err, err)
        assert err <= 0.015, f"ddG mismatch in rev50 Rank {row['Rank']}: err={err}"

    # 2. Verify LOBSTER Table 6 net |ICOHP| balance
    lob = afm_metrics["lobster_suite"]
    gas_sum = sum(abs(b["ICOHP_eV"]) for b in lob["gas_co2"]["bonds"])
    assert abs(gas_sum - 36.72) <= 0.02
    max_icohp_err = 0.0
    for rk in ("R29", "R49", "R23", "R50", "R12"):
        cb = lob["co2_bound"][rk]
        formed = abs(cb["C_Osurf"]["ICOHP"]) + sum(abs(m["ICOHP"]) for m in cb["M_Oads"])
        lost = gas_sum - (abs(cb["C_Oads_1"]["ICOHP"]) + abs(cb["C_Oads_2"]["ICOHP"]))
        net = formed - lost
        reported_net = lob["net_icohp_balance"][rk]["co2_net_balance_eV"]
        err = abs(net - reported_net)
        max_icohp_err = max(max_icohp_err, err)
        assert err <= 0.02, f"LOBSTER net mismatch for {rk}: calc={net:.3f} vs reported={reported_net}"

    # 3. Verify Buck (1996) Eq. 4 at T_C = 25.0 and 50% RH
    tc = 25.0
    p_sat = 6.1121e-3 * math.exp((18.678 - tc / 234.5) * (tc / (257.14 + tc)))
    p_h2o_50 = 0.5 * p_sat
    assert abs(p_h2o_50 - 0.015845) <= 1e-5, f"Buck Eq.4 mismatch: {p_h2o_50}"

    # 4. Verify integer partition sums
    assert 337 + 262 + 385 + 16 == 1000
    assert 409 + 591 == 1000
    assert 16 + 34 + 950 == 1000
    assert 32 + 2 + 3 + 13 == 50
    motifs = {m["motif"]: m["n"] for m in afm_metrics["table3_and_descriptors"]["motifs"]}
    assert sum(motifs.values()) == 48

    return {
        "all_passed": True,
        "max_ddG_consistency_err_kJ": round(max_ddg_err, 5),
        "max_lobster_net_err_eV": round(max_icohp_err, 5),
        "buck1996_50pctRH_298K_bar": round(p_h2o_50, 6),
        "gas_co2_icohp_sum_eV": round(gas_sum, 4),
    }


def compute_exclusion_breakdown() -> dict:
    df = pd.read_csv(MASTER1000_CSV)
    scored4 = df["dE_CO2_SuperCons4_kJ"].notna()
    base = (df["N_Mod"] > 0) & df["Ready_For_4Lab_Score"].eq(True) & scored4
    wide = (
        base
        & df["dE_CO2_SuperCons4_kJ"].between(-108, -32)
        & df["ddE_Selectivity_SuperCons4_kJ"].le(22)
        & df["Spread_4Lab_CO2_kJ"].le(35)
    )
    excl = df[~wide]
    r_bare = excl["N_Mod"] == 0
    r_no_h2o = (~r_bare) & excl["dE_H2O_MH1_r2scan_kJ"].isna()
    r_weak = (~r_bare) & (~r_no_h2o) & (excl["dE_CO2_MH1_r2scan_kJ"] > -32)
    r_over = (~r_bare) & (~r_no_h2o) & (~r_weak) & (excl["dE_CO2_MH1_r2scan_kJ"] < -108)
    r_h2o = (~r_bare) & (~r_no_h2o) & (~r_weak) & (~r_over) & (excl["ddE_MH1_r2scan_kJ"] > 22)
    r_rest = (~r_bare) & (~r_no_h2o) & (~r_weak) & (~r_over) & (~r_h2o)

    out = {
        "total_library": int(len(df)),
        "eligible_widened": int(wide.sum()),
        "excluded_total": int(len(excl)),
        "bare_refs": int(r_bare.sum()),
        "omitted_before_h2o": int(r_no_h2o.sum()),
        "weak_co2_gt_m32": int(r_weak.sum()),
        "overbound_co2_lt_m108": int(r_over.sum()),
        "strongly_h2o_selective_gt_p22": int(r_h2o.sum()),
        "remaining_readiness_or_4mlip_window": int(r_rest.sum()),
    }
    parts_sum = (
        out["bare_refs"]
        + out["omitted_before_h2o"]
        + out["weak_co2_gt_m32"]
        + out["overbound_co2_lt_m108"]
        + out["strongly_h2o_selective_gt_p22"]
        + out["remaining_readiness_or_4mlip_window"]
    )
    assert out["eligible_widened"] == 59
    assert out["excluded_total"] == 941
    assert parts_sum == 941, f"Parts sum={parts_sum} != 941"
    assert out["eligible_widened"] + out["excluded_total"] == 1000
    return out


def main():
    rev50 = pd.read_csv(REV50_CSV)
    afm_metrics = json.loads(AFM_METRICS_JSON.read_text(encoding="utf-8"))

    mod_anch = compute_modifier_anchoring()
    slab_geom = compute_slab_geometries(rev50)
    clf_n50 = eval_clf_subset(rev50)
    clean_mask = ~rev50["Rank"].isin([20, 37])
    clf_n48 = eval_clf_subset(rev50[clean_mask])
    arith = run_arithmetic_audit(rev50, afm_metrics)
    excl_941 = compute_exclusion_breakdown()

    payload = {
        "modifier_anchoring_top5": mod_anch,
        "slab_geometries_20": slab_geom,
        "classification_metrics": {
            "threshold": "ddE_ML < 0 vs ddE_DFT < 0",
            "n50": clf_n50,
            "n48_clean": clf_n48,
        },
        "exclusion_breakdown_941": excl_941,
        "arithmetic_audit": arith,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    print("Modifier anchoring (kJ/mol):", {k: v["E_bind_mod_kJ"] for k, v in mod_anch.items()})
    print("Slab kpts unique (Top-50):", slab_geom["kpts_unique_top50"])
    print("Sel. cons. (n=50):", clf_n50["Selection consensus"])
    print("Arithmetic audit:", arith)
    print("Exclusion breakdown (941):", excl_941)


if __name__ == "__main__":
    main()
