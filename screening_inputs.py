"""CSV inputs for the archived v6 screening workflow."""
import csv
from pathlib import Path

from ase import Atoms

INPUT_DIR = Path(__file__).resolve().parent / "data" / "screening_inputs"
ENERGY_COLUMNS = ("r2s", "omat", "omol", "D3")
DEFAULT_REFERENCE_CSV = INPUT_DIR / "mace_reference_energies.csv"


def read_input(name):
    with (INPUT_DIR / name).open(encoding="utf8", newline="") as handle:
        return list(csv.DictReader(handle))


def xyz(row):
    return tuple(float(row[f"{axis}_A"]) for axis in "xyz")


def small_molecule(seed_id):
    rows = [row for row in read_input("small_molecule_seeds.csv") if row["seed_id"] == seed_id]
    if not rows:
        raise KeyError(f"No seed geometry for {seed_id}")
    return Atoms([row["element"] for row in rows], positions=[xyz(row) for row in rows])


def load_reference_energies(path=DEFAULT_REFERENCE_CSV):
    refs = {"mods": {}}
    with Path(path).open(encoding="utf8", newline="") as handle:
        for row in csv.DictReader(handle):
            numbers = {head: float(row[head]) for head in ENERGY_COLUMNS}
            if row["reference_type"] == "gas":
                group = refs
            elif row["reference_type"] == "modifier":
                group = refs["mods"]
            else:
                raise ValueError(f"Unexpected reference type {row['reference_type']}")
            if row["id"] in group:
                raise ValueError(f"Duplicate reference {row['id']}")
            group[row["id"]] = numbers
    if set(refs) != {"CO2", "H2O", "mods"}:
        raise ValueError("Reference CSV must contain CO2 and H2O")
    return refs


def write_reference_energies(path, refs):
    with Path(path).open("w", encoding="utf8", newline="") as handle:
        out = csv.writer(handle)
        out.writerow(("reference_type", "id", *ENERGY_COLUMNS))
        for kind, group in (("gas", {k: refs[k] for k in ("CO2", "H2O")}), ("modifier", refs["mods"])):
            for name, row in group.items():
                out.writerow((kind, name, *(row[k] for k in ENERGY_COLUMNS)))
