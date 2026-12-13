# Measurement and timing boundaries in cold-climate heat pump defrost

Analysis code, frozen audit tables, figure generators, and automated verification tests for *How measurement and timing boundaries shape observed heating performance during reverse-cycle defrost in cold-climate air-source heat pumps*.

[Changwei Li](https://orcid.org/0009-0009-3046-1469) · School of New Energy and Materials, China University of Petroleum-Beijing at Karamay

**How strongly do sensor placement, thermal inertia, and timestamp alignment shape observed defrost losses?** When residential field telemetry lacks direct refrigerant mass-flow metering and reversing-valve telemetry, electric backup heat can keep supply delivery positive while the indoor coil cools air. This repository lets readers independently verify all 54 frozen audit tables, all statistical invariants, and all six manuscript figures offline without downloading raw 4 GB DOE archives.

[Reproduction guide](REPRODUCIBILITY.md) · [Field data and reuse](DATA_LICENSE.md) · [Citation](CITATION.cff)

![Reverse-cycle defrost instrumentation, dual-logger boundaries, and forecasting protocol](docs/framework_overview.png)

## Quick offline verification

From the repository root using Python 3.12, the first command uses only the Python standard library and verifies every release checksum offline:

```sh
python verify_release.py
```

To run the full offline test suite (all baseline release checks plus measurement-boundary invariant tests) and regenerate all six manuscript figures:

```sh
python -m pip install -r requirements.txt
python -m pytest -q
python figures_code/plot_measurement_schematic.py
python figures_code/plot_ijr_measurement_figs.py
```

Generated PDF/PNG figures are written to `figures_code/figures/`. Neither raw DOE downloads nor PyTorch are required for the offline checks and figure regeneration above.

## Summary of audited field findings

The [DOE/NREL 2021–2023 field archive](https://heatpumpdata.energy.gov/data/studies/nrel-field-validation-air-source-heat-pumps-cold-climates-2021-2023) provides 12 public 30 s residential site archives (20,471,266 raw rows; Site 09 unreleased). Ten all-electric sites contribute **11,266 verified defrost cycles**; Site 03 (natural-gas dual-fuel, 2,414 cycles) and Site 13 (indoor meter anomaly, 434 cycles) are isolated separately. See [site audit](results/site_audit.csv) and [event screening](results/attrition.csv).

| Question | Key audited result | Frozen table |
|---|---|---|
| How strongly does supply-duct stratification amplify under electric defrost? | Median 3-thermocouple spread rises from **0.12–0.63 K** (8/10 sites, Mode 3) to **2.15–15.35 K** under active auxiliary defrost (Mode 6), exceeding 10× on 6/10 sites. | [Amplification ratios](measurement_boundaries/results_p05/qc_probe_amplification_ratios.csv) |
| How sensitive is resistance masking across probe choice and thermal lag? | Across the exact 20-cell grid (4 probe subsets × 5 lag constants 0–90 s), only **44.50%** (5,013) stay masked across every cell, **15.70%** are probe-only sensitive, **0.61%** are lag-only sensitive, and **19.48%** exhibit dual-factor threshold coupling. | [20-cell decomposition](measurement_boundaries/results_p05/e04b_full_grid_decomposition.csv) |
| Do independent indoor-coil thermocouples confirm cooling potential? | Dynamically verified indoor-coil thermocouples at Sites 01 and 02 confirm simultaneous cooling potential, positive supply rise, airflow, and resistance heat in **100.00%** / **92.01%** of masked cycles ($\ge 1$ sample), declining to **93.52%** / **46.28%** for $\ge 2$ consecutive samples; mid-coil stays above return dew point in **100.0%** of cycles. | [Persistence ladder](measurement_boundaries/results_p05/e02b_persistence_summary.csv) |
| Can single-channel outdoor refrigerant drops serve as online valve detectors? | No: scanning 45,280 non-defrost winter hours yields **3.12–3.19** strict conditional in-heat false alarms (**10.79–54.88** total burden) per 100 active heating hours. | [36-cell negative controls](measurement_boundaries/results_p05/e05b_factorial_36_grid.csv) |
| Are indoor and outdoor datalogger clocks stationary across winters? | Multi-channel falsification controls reveal **20–65 s** season-dependent cross-logger timing shifts while within-logger internal controls remain stationary. | [Monthly falsification](measurement_boundaries/results_p05/e05d_falsification_monthly.csv) |
| How do timing boundaries affect zero-overlap conditional forecasting? | With strictly verified **0 target-window overlaps**, stepping back from $t_L - 30$ s to $t_L - 180$ s changes zero-shot GBDT delivery MAE by **−420.3 kJ** (95% cluster CI crosses zero); event-specific proxies do not reliably beat 3-seed matched-random placebos; calibrated GBDT + projection removes all cutoff-bound violations; imposed $\pm 90$ s indoor shifts move cross-winter MAE from **444.8 kJ** to **353.5** or **595.9 kJ**. | [Forecasting benchmarks](measurement_boundaries/results_p1_e07/e07_all_metrics.csv) |

## Repository layout

- `measurement_boundaries/` — Complete measurement, spatial stratification, indoor refrigerant, timing falsification, and zero-overlap forecasting scripts (`src/`, `experiments/`), 54 SHA-256 frozen audit CSVs (`results/`, `results_p05/`, `results_p1_e06_1/`, `results_p1_e07/`), and `SHA256SUMS_AUDIT`.
- `data/`, `src/`, `experiments/`, `results/`, `provenance/` — Preserved baseline event cohort (`defrost_events.csv`, 11,266 verified cycles), baseline forecasting archives, and original SHA-256 provenance manifests (52 historical products reconciled unmodified).
- `figures_code/` — Standalone offline figure scripts regenerating all six manuscript figures (`plot_measurement_schematic.py`, `plot_ijr_measurement_figs.py`) alongside archived baseline plotters.
- `tests/` — Automated offline pytest suite covering release integrity, baseline scoring, and measurement-boundary mathematical invariants.
- `verify_release.py` & `SHA256SUMS_RELEASE` — Offline standard-library integrity verifier covering every tracked file in this release.

## Citation and reuse

Please cite the [software](CITATION.cff), the underlying [DOE field study](https://heatpumpdata.energy.gov/data/studies/nrel-field-validation-air-source-heat-pumps-cold-climates-2021-2023), and the [NREL report](https://doi.org/10.2172/1973090). The [MIT license](LICENSE) applies to the software. See [DATA_LICENSE.md](DATA_LICENSE.md) for field-data provenance and reuse terms.
