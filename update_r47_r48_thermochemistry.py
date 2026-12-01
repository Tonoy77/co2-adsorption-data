from pathlib import Path
from hashlib import sha256
import json, re

import numpy as np

from vasp_analysis import (
    compute_dac_free_energy, ideal_gas_thermo, parse_poscar, parse_vib_outcar,
)

ROOT = Path(__file__).resolve().parent
REV = ROOT / "v6_dd_revision_dft"
OLD = REV / "afm_vibrations_20261129"
REPAIRS = REV / "afm_fullmask_convergence_20261201"
THERMO = json.loads((OLD / "afm_vibrational_corrections.json").read_text())
MANIFEST = json.loads((OLD / "manifest.json").read_text())
RECEIPT = json.loads((REPAIRS / "completion.json").read_text())
RESULTS = {item["node"]: item for item in RECEIPT["results"]}
STATES = ("host", "co2", "h2o")
REPLACEMENTS = {(47, "h2o"): "azure_southindia_8c", (48, "host"): "azure_eastus2_8c"}
OUT = ROOT / "afm_thermochemistry_R47_R48.json"


def hash_of(path):
    return sha256(path.read_bytes()).hexdigest()


def final_energy(path):
    text = path.read_text(encoding="utf8", errors="replace")
    assert "General timing and accounting" in text, path
    return float(re.findall(r"free\s+energy\s+TOTEN\s*=\s*([+-]?[\d.Ee+-]+)", text)[-1])


def read_state(rank, entity):
    name = f"r{rank}_afm_{entity}"
    job = MANIFEST["jobs"][name]
    original = OLD / "results" / job["node"] / "runs" / name
    expected = 9 if entity == "host" else 18
    node = REPLACEMENTS.get((rank, entity))
    if node:
        receipt = RESULTS[node]
        assert receipt["accepted_locally"] and receipt["remote_status"] == "complete"
        runs = ROOT / receipt["local_results_directory"] / "runs"
        folder = runs / "vib"
        quality = receipt["local_audits"]["vib"]
        check = receipt["local_audits"]["verify_01"]
        electronic = runs / "verify_01" / "OUTCAR"
        assert check["accepted"] and hash_of(electronic) == check["OUTCAR_sha256"]
        assert final_energy(electronic) == check["final_TOTEN_eV"]
        equilibrium_force = quality["equilibrium_movable_Fmax_eV_A"]
        assert equilibrium_force <= .03
        new, old = [parse_poscar(p / "POSCAR") for p in (folder, original)]
        assert new["symbols"] == old["symbols"] and new["flags"] == old["flags"]
        np.testing.assert_allclose(new["cell"], old["cell"], atol=1e-8, rtol=0)
    else:
        folder = original
        quality = THERMO["blocked"][str(rank)][entity]
        electronic = ROOT / job["source"].replace(chr(92), "/") / "OUTCAR"
        assert hash_of(electronic)==job["source_OUTCAR_sha256"]
        assert final_energy(electronic)==job["parent_TOTEN_eV"]
        equilibrium_force = job["parent_force_eV_A"]
    vib_path = folder / "OUTCAR"
    assert quality["accepted_for_free_energy"]
    assert hash_of(vib_path)==quality["OUTCAR_sha256"]
    assert len(quality["steps"]) == 2*expected+1 and all(step["converged"] for step in quality["steps"])
    vibrations = parse_vib_outcar(vib_path)
    assert len(vibrations["real_cm1"]) == expected and not vibrations["imag_cm1"]
    recorded = [mode["cm1"] for mode in quality["modes"].values()]
    np.testing.assert_allclose(sorted(recorded),sorted(vibrations["real_cm1"]),rtol=0,atol=1e-8)
    return {
        "electronic_eV": final_energy(electronic), "real_cm1": vibrations["real_cm1"],
        "imaginary_modes": 0, "force_evaluations": len(quality["steps"]),
        "equilibrium_movable_Fmax_eV_A": equilibrium_force, "source_type": "repair" if node else "prior accepted state",
        "vibrational_OUTCAR": vib_path.relative_to(ROOT).as_posix(), "vibrational_sha256": hash_of(vib_path),
        "electronic_OUTCAR": electronic.relative_to(ROOT).as_posix(), "electronic_sha256": hash_of(electronic),
        "selected_host_indices": job["selected_host_indices"],
    }


def gas_references():
    out = {}
    for entity, geometry, pressure in (("co2", "linear", .0004), ("h2o", "nonlinear", .015845)):
        gas = "Gas_"+entity.upper()
        geom = ROOT / "v6_top50_stage4_dft_results" / gas
        vibration = ROOT / "v6_top50_stage5_vib_decks" / (gas+"_vib") / "OUTCAR"
        out[entity] = (final_energy(geom/"OUTCAR"), ideal_gas_thermo(parse_poscar(geom/"CONTCAR"),
                       parse_vib_outcar(vibration)["real_cm1"], geometry, 2, p_bar=pressure))
    return out


def main():
    gases = gas_references()
    systems = {}
    for rank in (47,48):
        states={entity:read_state(rank,entity) for entity in STATES}
        assert all(states[entity]["selected_host_indices"]==states["host"]["selected_host_indices"] for entity in STATES)
        thermo={entity:compute_dac_free_energy(
            states[entity]["electronic_eV"], states["host"]["electronic_eV"], gases[entity][0],
            states[entity]["real_cm1"], states["host"]["real_cm1"], gases[entity][1])
            for entity in ("co2","h2o")}
        selectivity=round(thermo["co2"]["dG_ads_kJ"]-thermo["h2o"]["dG_ads_kJ"],2)
        systems[f"R{rank}"]={"states":states, "adsorption":thermo,"ddG_kJ_mol":selectivity,
                            "meets_both_DAC_criteria":thermo["co2"]["dG_ads_kJ"]<0 and selectivity<0}
        print(rank,thermo,selectivity)
    result={"basis":"AFM-initialized, 298.15 K, 400 ppm CO2, p(H2O) 0.015845 bar, 50 cm^-1 retained-real-mode floor",
            "scope":"R47 and R48 matched partial Hessians; separate from the original baseline cohort",
            "systems":systems}
    OUT.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
