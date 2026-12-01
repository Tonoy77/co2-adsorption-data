# CO₂ adsorption screening

Data and code for the v6 computational study of CO₂ adsorption on functionalized metal oxides. The repository includes the 1,000-interface screening table, archived model predictions, 50 DFT benchmark triplets, thermochemistry, Bader and PDOS data, COOP projections, numeric controls, and the R47/R48 AFM-initialized updates.

## Data and code

| What | Location |
| --- | --- |
| Screening results, readiness record and DFT selection | [1,000-interface table](v6_master_1000_complete.csv), [readiness record](v6_master_4lab_scored.csv), [50 selected interfaces](v6_top50_for_vasp_dft.csv) |
| Screening inputs | [CSV inputs](data/screening_inputs/) for 20 slab geometries and constraints, 50 modifiers, control seeds, reference energies and worker assignments |
| DFT results and thermochemistry | [50 DFT triplets](v6_top50_stage4_live_results.csv), [finite-difference thermochemistry](v6_stage5_vib_dac_free_energies.json), [thermochemistry settings](v6_stage5_vib_thermochemistry_spec.json) |
| Electronic structure | [PDOS and Bader summary](v6_top50_stage5b_pdos_bader_summary.csv), [COOP bond table](figures/individual_reference_style/data/bond_resolved_coop.csv) |
| Consensus benchmark and numerical sensitivity | [Model benchmark and predictions](v6_dd_revision_dft/consensus_development_20261130/), [selection replay and sensitivity tables](v6_dd_revision_dft/followup_12h_20261129/analysis/) |
| Updated AFM states | [R47 and R48 thermochemistry and state provenance](afm_thermochemistry_R47_R48.json) |
| Raw calculations and structures | [Release v1.0.0](https://github.com/Tonoy77/co2-adsorption-data/releases/tag/v1.0.0) and [SHA-256 manifest](raw_data_manifest.json) |
| Figures and audit | [Composite panel map](figures/individual_reference_style/composites/Panel_Map.md), [figure descriptions](figures/individual_reference_style/Figure_Descriptions.txt), [data provenance audit](figures/individual_reference_style/DATA_PROVENANCE_AUDIT.md) |

Energies in the screening-input reference tables are in eV. Adsorption energies and thermochemistry tables use the units indicated by their column names. Bare entries and missing calculated values retain their original identities and missing-value markers. The AFM-initialized R47/R48 calculations are a separate comparison from the baseline ranking.

## Reproduce the archived analysis

Use Python 3.12 or later and install [requirements-analysis.txt](requirements-analysis.txt). Figure rendering also needs Arial installed. Set `CO2_BOLD_FONT` to the path of an Arial Bold font if Pillow cannot find it.

```sh
python -m pip install -r requirements-analysis.txt
python replay_v6_selection_offline.py
python build_three_model_consensus.py
python restore_raw_data.py --download
python plot_full_figure_plan.py
python compose_reference_figures.py
python update_r47_r48_thermochemistry.py
python audit_reference_figure_data.py
```

The selection replay verifies the original 50 identities and their ranking. The raw-data restore step verifies each archive and each file before use. If the archives have already been downloaded, use `python restore_raw_data.py --archive-dir /path/to/archives`. The plotting and audit routines operate on local outputs and do not start compute jobs. Byte comparisons of PNGs can depend on platform, fonts and package versions.

## Rerun the screening workers

[screen_v6_stage1_mh1_worker.py](screen_v6_stage1_mh1_worker.py) accepts a local MACE-MH-1 checkpoint and reads the CSV inputs. [kaggle_v6_700_dual_t4.py](kaggle_v6_700_dual_t4.py) uses the same science routines for the original two-worker partition. [score_v6_stage2_4lab.py](score_v6_stage2_4lab.py) reads the archived or newly exported POSCAR directories and uses the archived model heads. Run the stage scripts from a checkout with compatible PyTorch, MACE, torch-dftd, SevenNet, Orb and FAIR-Chem installations as appropriate. Availability and terms for third-party checkpoint downloads are controlled by the checkpoint providers.

The release contains the study data and the raw outputs used to check the results. Licensed VASP executables, PAW potential files, model checkpoints, infrastructure credentials, superseded campaigns and unrelated logs are outside the deposit. VASP reruns require an authorized installation and the potential sets specified by the archived inputs.

## Data availability

Repository URL: https://github.com/Tonoy77/co2-adsorption-data

Release URL: https://github.com/Tonoy77/co2-adsorption-data/releases/tag/v1.0.0

Use the release URL for the reviewed version. Follow the [Digital Discovery author guidelines](https://www.rsc.org/publishing/publish-with-us/publish-a-journal-article/digital-discovery) for the Data Availability Statement and add the persistent archive DOI once assigned.
