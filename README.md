# CO₂ adsorption screening (`v2.0.0`)

Data and reproducibility code for the multi-fidelity MLIP-to-DFT screening study of selective CO₂ capture from humid air (`400 ppm` CO₂, `50% RH`, `298.15 K`) on amine- and heteroatom-functionalized metal oxides.

Release **`v2.0.0`** updates the `v1.0.0` deposit to include:
- Complete **uniform AFM-initialized α-Cr₂O₃(0001) (`U_eff = 3.5 eV`) thermochemistry** across all four Cr₂O₃ interfaces (`R36`, `R46`, `R47`, `R48`) and spin-resolved PDOS (`r47_afm_pdos_host` / `r47_afm_pdos_co2`), resolving the prior ferromagnetic artifact on `R47` and expanding the clean protocol-controlled DFT cohort to `n = 48` (excluding `R20` host proton rearrangement and `R37` `U = 0`).
- Completed **eigenspace saddle-escape DFT controls** (`R49` CO₂ escaped to `0` imaginary modes with `ΔΔG = −29.58 kJ mol⁻¹`; `R03` H₂O `+0.15 Å` escaped to a `+61.12 kJ mol⁻¹` higher secondary basin; `R14` and `R13` CO₂ escapes remaining within `|ΔE| < 0.1 kJ mol⁻¹` and softening below the `50 cm⁻¹` RRHO floor), yielding **16 total DAC candidates** and an all-non-magnetic, zero-imaginary-mode **Top-5 shortlist**: `R29` (`−32.53`), `R49` (`−29.58`), `R23` (`−26.63`), `R50` (`−25.55`), and `R12` (`−22.90 kJ mol⁻¹`).
- Complete **LOBSTER 6.0.0 (`useRecommendedBasisFunctions`, spilling `0.98%–1.74%`) COOP/ICOHP** bonding validation across gas-phase CO₂, all five CO₂-bound Top-5 complexes, and all five H₂O-bound Top-5 complexes.
- **10,000-resample paired bootstrap confidence intervals** on MLIP benchmark MAE and Precision–Recall Average Precision (`AP`), plus all revised publication figures (`Scheme 1`, `Figures 1–7`, `Figures S1–S2`).

## Data and code

| What | Location |
| --- | --- |
| Screening results, readiness record, and DFT selection | [1,000-interface table](v6_master_1000_complete.csv), [readiness record](v6_master_4lab_scored.csv), [50 selected interfaces](v6_top50_for_vasp_dft.csv) |
| Revised AFM + escaped-R49 cohort table and metrics | [Revised 50-case CSV](revised_50_afm_and_escaped_r49.csv), [Verified revision metrics JSON](afm_revision_metrics_20261206.json) |
| Screening inputs | [CSV inputs](data/screening_inputs/) (20 slab geometries and constraints, 50 modifiers, control seeds, reference energies, and worker assignments) |
| Baseline DFT, RRHO thermochemistry, and AFM updates | [50 DFT triplets](v6_top50_stage4_live_results.csv), [finite-difference thermochemistry](v6_stage5_vib_dac_free_energies.json), [thermochemistry settings](v6_stage5_vib_thermochemistry_spec.json), [R36/R46 AFM corrections](v6_dd_revision_dft/remaining_completion_20261130/afm_vibrational_corrections.json), [R47/R48 AFM state provenance](afm_thermochemistry_R47_R48.json) |
| Electronic structure and COOP/ICOHP | [PDOS and Bader summary](v6_top50_stage5b_pdos_bader_summary.csv), [COOP bond table](figures/individual_reference_style/data/bond_resolved_coop.csv) |
| Consensus benchmark and numerical sensitivity | [Model benchmark and predictions](v6_dd_revision_dft/consensus_development_20261130/), [selection replay and sensitivity tables](v6_dd_revision_dft/followup_12h_20261129/analysis/) |
| Raw calculations and structures (`v1.0.0` + `v2.0.0`) | [Release v2.0.0](https://github.com/Tonoy77/co2-adsorption-data/releases/tag/v2.0.0), [Release v1.0.0](https://github.com/Tonoy77/co2-adsorption-data/releases/tag/v1.0.0), and [SHA-256 manifest](raw_data_manifest.json) |
| Revised publication figures & scripts | [Revised 300-DPI figure set](figures/afm_revision_20261206/), [metrics pipeline](compute_afm_revision_metrics.py), [figure generator](generate_afm_revision_figures.py) |

Energies in the screening-input reference tables are in eV; adsorption energies and thermochemistry tables use the units indicated by their column names (`kJ mol⁻¹` for DFT/MLIP ΔE, ΔH, ΔG, and ΔΔG). Bare `F01` entries and missing calculated values retain their original identifiers and null markers.

## Reproduce the analysis and figures

Use Python 3.12 or later and install [requirements-analysis.txt](requirements-analysis.txt):

```sh
python -m pip install -r requirements-analysis.txt
python restore_raw_data.py --download
python replay_v6_selection_offline.py
python build_three_model_consensus.py
python update_r47_r48_thermochemistry.py
python compute_afm_revision_metrics.py
python generate_afm_revision_figures.py
```

`restore_raw_data.py --download` fetches all release archives from `v1.0.0` and `v2.0.0` (`13` archives total, `6,224` raw files) and verifies SHA-256 checksums for every archive and restored file before extracting. If archives are already cached locally in `release-assets/`, omit `--download`.

## Rerun the screening workers

[screen_v6_stage1_mh1_worker.py](screen_v6_stage1_mh1_worker.py) accepts a local MACE-MH-1 checkpoint and reads the CSV inputs. [kaggle_v6_700_dual_t4.py](kaggle_v6_700_dual_t4.py) runs the two-worker GPU partition, and [score_v6_stage2_4lab.py](score_v6_stage2_4lab.py) evaluates the four-MLIP consensus over exported `POSCAR` directories. Licensed VASP executables, PAW pseudopotential (`POTCAR`) files, wavefunction/charge binaries (`WAVECAR`/`CHGCAR`), third-party model weights, and infrastructure credentials are excluded from this deposit.

## Data availability

- **Repository:** https://github.com/Tonoy77/co2-adsorption-data
- **Current Release (`v2.0.0`):** https://github.com/Tonoy77/co2-adsorption-data/releases/tag/v2.0.0
- **Initial Release (`v1.0.0`):** https://github.com/Tonoy77/co2-adsorption-data/releases/tag/v1.0.0
