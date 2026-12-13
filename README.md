# Auxiliary heat and reverse-cycle defrost

Analysis code, event summaries and held-out predictions for *Electric auxiliary heat masks transient losses during reverse-cycle defrost in cold-climate air-source heat pumps*.

[Changwei Li](https://orcid.org/0009-0009-3046-1469) · China University of Petroleum-Beijing at Karamay

**What does the supply duct tell us during defrost?** Resistance heating can keep delivered heat positive while the estimated air-side contribution remaining after auxiliary heat is removed falls below zero. The repository lets readers check both the sign change and the forecast errors from the published tables, without training models.

[Reproduction guide](REPRODUCIBILITY.md) · [Field data and reuse](DATA_LICENSE.md) · [Citation](CITATION.cff)

![Air-side measurement boundary, auxiliary heat estimate and event forecasting](docs/framework_overview.png)

## Start with the archived results

From the repository root, use Python 3.12. The first command needs only the standard library and works offline.

```sh
python verify_release.py
```

For the statistical checks and all seven manuscript figures, activate a fresh Python 3.12 environment and run

```sh
python -m pip install -r requirements.txt
python -m pytest -q
python figures_code/plot_schematic.py
python figures_code/plot_ijr_figs.py
```

The figures go to `figures_code/figures/`. The default test run selects 46 checks, including independent scoring of the archived predictions. Another 20 tests need the [full reconstruction](REPRODUCIBILITY.md#rebuild-from-doe-archives). Neither raw downloads nor PyTorch are required for the commands above.

## What the field records show

The [DOE/NREL study](https://heatpumpdata.energy.gov/data/studies/nrel-field-validation-air-source-heat-pumps-cold-climates-2021-2023) provides 12 site archives. Ten all-electric sites contributed 11,266 eligible defrost events. Site 03 is a dual-fuel reference and Site 13 is retained for meter review only. The source has no Site 09 file. See the [site audit](results/site_audit.csv) and [event exclusions](results/attrition.csv).

| Question | Finding | Evidence |
|---|---|---|
| How often does the sign change after subtracting auxiliary heat? | 7,862 of 11,266 events (69.79%) using instantaneous power, or 68.33% with a 20 s lag. | [Lag sensitivity](results/sprint2_lag.csv) |
| How sensitive is the lagged estimate to measurement error? | 65.85–71.71% spans the two standby-bound simulation intervals under site-constant ±10% flow and ±0.5 K temperature-difference perturbations. | [Uncertainty scenarios](results/sprint3_uncertainty.csv) |
| Can a nonnegative event average hide cold intervals? | 1,830 of 8,237 such events (22.22%) had at least one negative delivery interval. | [Event summaries](data/processed/defrost_events.csv) |
| Does a simple site offset explain early adaptation? | At 20 calibration events on the common test pool, PG output offset minus branch calibration gave −2.4 kJ in delivery MAE (95% paired interval −28.4 to 10.2 kJ). | [Calibration contrasts](results/sprint3_attribution.csv) |

The residual is an air-side estimate. Refrigerant heat transfer was not measured. Weather matching at Site 06 leaves pre-onset differences, so the paired contrast cannot establish a causal effect.

## Forecasting limits

The forecast assumes a known defrost onset and uses observations through 30 s before the label. It does not predict when defrost will start. The [strict results](results/sprint3_strict_pretrigger.csv) cover seven primary models and an exploratory duration branch. Stage 2 retains the onset bin for sensitivity analysis.

| Ten-minute delivery MAE (kJ) | PG-Decomp | GBDT-Direct |
|---|---:|---:|
| Winter 1 → winter 2, event-weighted | 456.8 | 482.2 |
| New sites after 20 calibration events, event-weighted | 957.2 | 1,007.3 |
| Same calibrated predictions, equal weight per site | 1,222.0 | 1,167.1 |

The cross-winter [paired interval](results/sprint3_paired_deltas.csv) for GBDT minus PG spans −3.5 to 71.3 kJ. Weighting sites equally reverses the calibrated delivery ranking. The [projection comparison](results/sprint3_pareto.csv) separates aggregate energy consistency from accuracy.

## Citation and reuse

Please cite the [software](CITATION.cff), the underlying [DOE field study](https://heatpumpdata.energy.gov/data/studies/nrel-field-validation-air-source-heat-pumps-cold-climates-2021-2023) and the [NREL report](https://doi.org/10.2172/1973090) as appropriate. The accompanying manuscript is identified above by title. The [MIT license](LICENSE) applies to the software. See [data provenance and reuse](DATA_LICENSE.md) for the scope of the accompanying tables.
