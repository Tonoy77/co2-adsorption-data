"""Reproduce the original 50 identities from saved CSVs without remote access."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "v6_dd_revision_dft" / "followup_12h_20261129" / "analysis"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source = ROOT / "v6_master_1000_complete.csv"
    master = pd.read_csv(source)
    actual = pd.read_csv(ROOT / "v6_top50_for_vasp_dft.csv").sort_values("Rank")
    readiness = pd.read_csv(ROOT / "v6_master_4lab_scored.csv")
    scored = master.dE_CO2_SuperCons4_kJ.notna()
    base = (master.N_Mod > 0) & (master.Ready_For_4Lab_Score == True) & scored
    strict = base & master.dE_CO2_SuperCons4_kJ.between(-105, -34) & (master.ddE_Selectivity_SuperCons4_kJ <= 18) & (master.Spread_4Lab_CO2_kJ <= 28)
    wide = base & master.dE_CO2_SuperCons4_kJ.between(-108, -32) & (master.ddE_Selectivity_SuperCons4_kJ <= 22) & (master.Spread_4Lab_CO2_kJ <= 35)
    candidates = master[strict if strict.sum() >= 60 else wide].copy()
    candidates["Final_Rank_Score"] = -abs(candidates.dE_CO2_SuperCons4_kJ + 65) - .45 * candidates.ddE_Selectivity_SuperCons4_kJ.fillna(20) - .35 * candidates.Spread_4Lab_CO2_kJ.fillna(20) + np.where(candidates.Win_CO2_Channel == "Covalent_Product", 8, 0)
    candidates = candidates.sort_values("Final_Rank_Score", ascending=False)
    selected = []; counts = {}; seen = set()
    for cap in (4, 6):
        for _, row in candidates.iterrows():
            if len(selected) >= 50: break
            if row.System_ID in seen or counts.get(row.Slab_ID, 0) >= cap: continue
            selected.append(row); seen.add(row.System_ID); counts[row.Slab_ID] = counts.get(row.Slab_ID, 0) + 1
    replay = pd.DataFrame(selected).reset_index(drop=True)
    replay.insert(0, "Rank", np.arange(1, len(replay) + 1))
    assert replay.System_ID.tolist() == actual.System_ID.tolist(), "Selection does not reproduce saved identities/order"
    np.testing.assert_allclose(replay.Final_Rank_Score, actual.Final_Rank_Score, atol=1e-10, rtol=0)
    replay.to_csv(OUT / "replayed_original_top50.csv", index=False)
    target = set((ROOT / "v6_target_4lab_ids.txt").read_text().splitlines())
    readiness_ids = set(readiness.System_ID); scored_ids = set(master.loc[scored, "System_ID"])
    fields = ["System_ID", "Slab_ID", "Modifier_ID", "N_Mod", "Ready_For_4Lab_Score", "Win_CO2_Channel", "dE_CO2_SuperCons4_kJ", "ddE_Selectivity_SuperCons4_kJ", "Spread_4Lab_CO2_kJ"]
    manifest = master[fields].copy()
    manifest["consensus_score_recorded"] = scored
    manifest["in_historical_readiness_record"] = master.System_ID.isin(readiness_ids)
    manifest["in_final_target_file"] = master.System_ID.isin(target)
    manifest["strict_eligible"] = strict; manifest["wide_eligible"] = wide
    manifest["selected_for_original_DFT"] = master.System_ID.isin(seen)
    manifest.to_csv(OUT / "library_scoring_selection_manifest.csv", index=False)
    record = {"offline_replay_passed": True, "exact_order_reproduced": True, "strict_pool": int(strict.sum()), "wide_pool": int(wide.sum()),
        "selected_count": len(replay), "actual_second_pass_cap": 6, "scored_count": len(scored_ids),
        "historical_readiness_count": len(readiness_ids), "overlap_scored_historical_readiness": len(scored_ids & readiness_ids),
        "final_target_count": len(target), "scored_outside_final_target": len(scored_ids - target),
        "source_master_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "qualification": "Reconstructs the original 50 from a saved scoring snapshot; does not reconstruct unlogged historical export timing for the 409 scored rows or establish whole-library recall."}
    (OUT / "selection_replay_verification.json").write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
