# CO₂ Adsorption Screening on Functionalized Metal Oxides (`v2.0.2`)

Public dataset, raw first-principles outputs, and reproducibility code for the multi-fidelity universal MLIP-to-DFT screening study of selective direct air capture (DAC: `400 ppm` CO₂, `50% RH`, `298.15 K`) on functionalized metal oxides.

- **License:** Dual-licensed — software and scripts under **MIT License**; computational datasets, structures, and figures under **CC-BY-4.0** (see [LICENSE](LICENSE)).
- **Zenodo Archive:** Persistent archival DOI will be minted from Release `v2.0.2` via the GitHub–Zenodo integration upon submission.

## Key Scientific Summary (`v2.0.2`)
- **Uniform AFM DFT cohort (`n = 50`; clean protocol `n = 48` excluding `R20` and `R37`):** All four α-Cr₂O₃(0001) interfaces (`R36`, `R46`, `R47`, `R48`) evaluated under uniform AFM initialization (`U_eff = 3.50 eV`), accompanied by completed bare-oxide vibrational controls (`bare ZnO(10-10)`: `ΔΔG = −12.76 kJ mol⁻¹`; `bare t-ZrO₂(101)`: `ΔΔG = +0.84 kJ mol⁻¹`).
- **Non-magnetic, zero-imaginary-mode Top-5 shortlist (`16` DAC candidates total):** `R29` (`ZnO/DBN`, `−32.53`), `R49` (`t-ZrO₂/MEA`, escaped `0` imag, `−29.58`), `R23` (`ZnO/piperazine`, escaped `0` imag, `−26.63`), `R50` (`t-ZrO₂/DETA`, `−25.55`), and `R12` (`t-ZrO₂/EDA`, `−22.90 kJ mol⁻¹`), with `400 ppm` equilibrium crossings of `418–487 K` and converged modifier anchoring energies of `−74.86` to `−159.70 kJ mol⁻¹`.
- **Uniform-AFM uMLIP benchmark:** Selection consensus (`Joint MAE = 13.67 kJ mol⁻¹`, `AP = 0.954`, `FPR = 0.120`, `FNR = 0.080`, `16/16` DAC hit recovery) vs MACE r²SCAN alone (`13.77 kJ mol⁻¹`, `0.953`, `FNR = 0.200`, `14/16` DAC hits) and retrospective 3-model mean (`12.37 kJ mol⁻¹`, `0.962`; paired `Sel − 3-mod`: `ΔJoint MAE = +1.30 [+0.32, +2.32] kJ mol⁻¹`, `ΔAP = −0.009 [−0.039, +0.016]`).
- **LOBSTER 6.0.0 chemical bonding (`spilling 0.98%–1.74%`):** Spin-summed per-bond `ICOHP(E_F)` and `COOP` across gas-phase CO₂ (`36.72 eV` total), all five CO₂-bound Top-5 complexes (net `Δ|ICOHP| = +2.70` to `+5.50 eV` after subtracting `9.19–9.67 eV` internal C–O weakening), and all five H₂O-bound Top-5 complexes (`1.96–2.98 eV` surface channels).

## Pinned uMLIP Models and Checkpoints

| Model Family | Python Package / Calculator | Exact Checkpoint / Task Head | Dispersion |
| --- | --- | --- | --- |
| **MACE-MH-1** | `mace-torch` | `MACE-MH-1` (`matpes_r2scan`; `omat`/`omol` cross-checked) | Native r²SCAN |
| **SevenNet** | `sevenn` (`SevenNetCalculator`) | `7net-omni-i12` (`modal="odac23"`) | Native ODAC23 |
| **Orb-v3** | `orb_models` (`ORBCalculator`) | `orb_v3_conservative_inf_omat` (`float32-highest`) | +D3(BJ) on CO₂; bare on H₂O |
| **UMA** | `fairchem.core` (`FAIRChemCalculator`) | `uma-s-1p2p1` (`task_name="omat"` / `"omol"`) | +D3(BJ) on ΔΔE head |

## Repository Structure and Data Map

| Category | Location |
| --- | --- |
| Screening tables & DFT selection | [v6_master_1000_complete.csv](v6_master_1000_complete.csv), [v6_master_4lab_scored.csv](v6_master_4lab_scored.csv), [v6_top50_for_vasp_dft.csv](v6_top50_for_vasp_dft.csv), [data/screening_inputs/](data/screening_inputs/) |
| Uniform-AFM 50-case table & verified metrics | [revised_50_afm_and_escaped_r49.csv](revised_50_afm_and_escaped_r49.csv), [afm_revision_metrics_20261206.json](afm_revision_metrics_20261206.json) |
| DFT energetics, RRHO thermochemistry & AFM controls | [v6_top50_stage4_live_results.csv](v6_top50_stage4_live_results.csv), [v6_stage5_vib_dac_free_energies.json](v6_stage5_vib_dac_free_energies.json), [v6_dd_revision_dft/remaining_completion_20261130/afm_vibrational_corrections.json](v6_dd_revision_dft/remaining_completion_20261130/afm_vibrational_corrections.json), [afm_thermochemistry_R47_R48.json](afm_thermochemistry_R47_R48.json), [v6_dd_revision_dft/scientific_review.json](v6_dd_revision_dft/scientific_review.json) |
| Publication figures (`12 × 17 cm` Digital Discovery format: Scheme 1, Fig. 1–7, Fig. S1–S4), hardening audit & scripts | [figures/dd_v9_20261207/](figures/dd_v9_20261207/), [compute_afm_revision_metrics.py](compute_afm_revision_metrics.py), [audit_dd_hardening_20261207.py](audit_dd_hardening_20261207.py), [dd_hardening_metrics_20261207.json](dd_hardening_metrics_20261207.json), [generate_dd_v9_figures.py](generate_dd_v9_figures.py), [build_dd_v9_manuscript.py](build_dd_v9_manuscript.py) |
| Top-5 isolated modifier anchoring DFT outputs (`500 eV`, PBE-D3(BJ)) | [v6_dd_revision_dft/results/](v6_dd_revision_dft/results/) (`gas_mod_dbn`, `gas_mod_deta`, `gas_mod_eda`, `gas_mod_mea`, `gas_mod_pip`) |
| Raw archive manifest & verified restorer | [raw_data_manifest.json](raw_data_manifest.json), [restore_raw_data.py](restore_raw_data.py) |
| Legacy replay directories (retained for `v1.0.0` SHA-256 compatibility) | `kaggle_v6_700_unpacked/` (Stage-1 GPU shard CSVs), `v6_live_sync/` (Stage-4 sync logs), `audit_v6_final/` (selection replay receipts) |

## Contents of Verified Release Archives (`13` archives, `6,224` files)

All relaxed geometries (`CONTCAR`), VASP outputs (`OUTCAR`, `OSZICAR`, `INCAR`, `KPOINTS`), finite-difference Hessians (`IBRION = 5`, `DYNMAT`), PDOS/Bader outputs (`DOSCAR`, `ACF.dat`), and LOBSTER 6.0.0 files (`ICOHPLIST.lobster`, `ICOOPLIST.lobster`, `COHPCAR.lobster`, `COOPCAR.lobster`, `lobsterout`) are deposited in the GitHub Release archives and checksummed in [raw_data_manifest.json](raw_data_manifest.json):

| Archive | Release | Files | Contents |
| --- | :---: | ---: | --- |
| `dft-relaxations-01.zip` | `v1.0.0` | 913 | All 150 relaxed DFT slab geometries (`CONTCAR`, `OUTCAR`, `OSZICAR`, `INCAR`, `KPOINTS`) + gas CO₂/H₂O |
| `vibrational-calculations-01.zip` | `v1.0.0` | 765 | All 50 Stage-5 `IBRION = 5` local Hessian triplets (`host_vib`, `co2_vib`, `h2o_vib`) + gas vibs |
| `pdos-and-bader-01..06.zip` | `v1.0.0` | 1,056 | Stage-5B `DOSCAR`, `ACF.dat`, `OUTCAR`, and `CONTCAR` for all 50 triplets |
| `model-geometries-01.zip` | `v1.0.0` | 2,628 | Pre-DFT uMLIP-relaxed `POSCAR` geometries for the screening cohort |
| `validation-and-afm-01.zip` | `v1.0.0` | 546 | Bare ZnO/ZrO₂/Cr₂O₃ controls (relaxations + vibrations), AFM `R36/R46/R47/R48` vibs, cutoff/k-mesh/vacuum checks |
| `bond-projections-01.zip` | `v1.0.0` | 64 | LOBSTER 6.0.0 `COOPCAR`/`COHPCAR`/`ICOHPLIST`/`ICOOPLIST` for `R29`, `R23`, `R50`, `R49`, and `R47` CO₂ |
| `afm-reference-outs-01.zip` | `v1.0.0` | 2 | Reference AFM `R47` / `R48` verification `OUTCAR`s |
| `critical-revision-20261206-01.zip` | `v2.0.0` | 250 | Gas CO₂ LOBSTER, `R12` & escaped `R49` CO₂ LOBSTER, all 5 Top-5 H₂O LOBSTER, `R49`/`R03`/`R13`/`R14` saddle-escape relaxations & Hessians, `r47_afm_pdos_host`/`h2o`, equilibrium `R36`/`R46`/`R48` AFM relaxations |

Licensed VASP executables, PAW pseudopotentials (`POTCAR`), binary charge/wavefunction grids (`WAVECAR`/`CHGCAR`), third-party model weights, and credentials are excluded.

## Reproduce Analysis and Figures

```sh
python -m pip install -r requirements-analysis.txt
python restore_raw_data.py --download
python replay_v6_selection_offline.py
python build_three_model_consensus.py
python update_r47_r48_thermochemistry.py
python compute_afm_revision_metrics.py
python audit_dd_hardening_20261207.py
python generate_dd_v9_figures.py
python build_dd_v9_manuscript.py
```

## Releases
- **Current (`v2.0.2`):** https://github.com/Tonoy77/co2-adsorption-data/releases/tag/v2.0.2
- **Prior figures archive (`v2.0.1`):** https://github.com/Tonoy77/co2-adsorption-data/releases/tag/v2.0.1
- **Raw revision archive (`v2.0.0`):** https://github.com/Tonoy77/co2-adsorption-data/releases/tag/v2.0.0
- **Initial raw archive (`v1.0.0`):** https://github.com/Tonoy77/co2-adsorption-data/releases/tag/v1.0.0
