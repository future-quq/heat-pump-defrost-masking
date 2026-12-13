# Reproducing the analysis

Use a 64-bit Python 3.12 environment. The release pins the direct packages used for the local checks. Use a new virtual environment for a clean installation. Run commands from the repository root.

## Check the included results

```sh
python verify_release.py
python -m pip install -r requirements.txt
python -m pytest -q
```

1. The standard-library verifier checks every entry in [SHA256SUMS_RELEASE](SHA256SUMS_RELEASE), reconciles the 52 historical data products with their archived digests and independently counts events and masking outcomes. An inventory checks integrity relative to this copy. It supplies no independent signature or proof of authorship.
2. The default suite runs 40 original tests that work from these files and six public-release tests. It explicitly deselects 20 reconstruction tests, identified in [conftest.py](tests/conftest.py). The three original test modules are unchanged.
3. [The public scoring test](tests/test_release.py) joins [strict predictions](results/sprint3_predictions.csv.gz) to [event labels](data/processed/defrost_events.csv) by unique event ID within each protocol and model. It recomputes MAE, RMSE and the 95th percentile of absolute error for each target, plus F1 and AUROC. It checks the test sets against the chronological ledger. Full feature-tensor checks and regeneration of the hierarchical bootstrap require the reconstruction workflow.

## Reading the results

- **Stage 1** contains the audit, event selection, sign checks and engineering baselines. Defrost-average delivered heat is in kW. A negative residual with nonnegative delivery defines instantaneous masking. Negative-duration checks use the delivered heat itself.
- **Stage 2** contains the lag analysis, paired observations and onset-bin models. It uses the onset grid cell for the forecast sensitivity comparison.
- **Stage 3** excludes the onset cell. See [features](results/sprint3_features.csv), [strict scores](results/sprint3_strict_pretrigger.csv) and [split ledger](results/sprint3_temporal_ledger.csv). The four protocols are leave-one-site-out, all first-winter sites to second winter, paired first-winter sites to second winter, and leave-one-site-out with the first 20 events reserved for calibration. A test onset must be more than 80 minutes after the last calibration onset. The common learning-curve pool holds the test set fixed at the 80-event split.
- Ten-minute delivered heat and positive-part deficit are in kJ. The auxiliary peak is for the defrost interval in kW. Recovery-time errors use uncensored observations in seconds. The binary outcome is recovery by 600 s from onset. The classification threshold is 0.5. For site-equal MAE, average absolute errors within sites first, then average the site means.
- The [measurement simulations](results/sprint3_uncertainty.csv) combine two error structures, two flow ranges and two temperature-difference ranges. Each of the eight scenarios uses 256 draws, shared between the two standby limits. The displayed envelope combines the lower and upper quantiles across these limits for one specified scenario. It is distinct from the site/event bootstrap intervals.

## Render the manuscript figures

```sh
python figures_code/plot_measurement_schematic.py
python figures_code/plot_ijr_measurement_figs.py
```

All six PDF and PNG manuscript figures (`Fig1_schematic` through `Fig6_forecasting`) are written to `figures_code/figures/` directly from the frozen audit tables in `measurement_boundaries/` and the 20-row Site 02 reference waveform (`measurement_boundaries/results/fig2a_site02_case_waveform.csv`). Neither raw DOE downloads nor trained model weights are required.

To also regenerate the archived baseline figures:

```sh
python figures_code/plot_schematic.py
python figures_code/plot_ijr_figs.py
```

The baseline PDF and PNG pairs are written to `figures_code/figures/`. Two panels also have SVG outputs. File stems are zero-based. Fig0 is the schematic and Fig5 is the three-case illustration. The [60 plot coordinates](results/figure6_series.csv) come from existing held-out predictions and event tensors. The [exporter](figures_code/export_cases.py) checks their integrals against the Stage 2 case table. No trained weights are needed to draw these curves. Font substitution may change rendering on other machines.

## Rebuild from DOE archives

This optional path uses network access, several GB of disk space beyond the 4.03 GB of source ZIPs, and substantial model-fitting time. Use a new directory outside the checkout and outside sync folders. First inspect the plan.

```sh
python reproduce.py --plan
python -m pip install -r requirements-full.txt
python reproduce.py --work-dir ../defrost-work
```

The example assumes the parent directory is local and unsynced. On Windows a local path such as `python reproduce.py --work-dir "$env:LOCALAPPDATA/defrost-work"` works in PowerShell. Use `--through 1` for extraction and baselines only, or `--through 2` for the onset-bin experiments as well. Each execution starts a new workspace. Existing directories are refused. The optional PowerShell wrappers take `-WorkDir` and run through the indicated stage.

The runner verifies the release, copies the source, original test modules and raw-file inventory, and creates an empty result tree. The download step checks all 12 archive hashes before processing. A missing or changed source stops reconstruction. The workspace keeps raw files, cleaned arrays and fitted folds under its own `cache/`. PyTorch uses the active interpreter by default. An optional `HP_TORCH_PY` may point to another compatible interpreter. GPU availability, numerical libraries and fonts can affect fitted or rendered outputs.

The final stage seals its local outputs and runs all 60 original tests. The historical tests include reference-value assertions, so inspect deviations before interpreting a new fit. For a completed work directory, rerun these checks from inside that directory in PowerShell.

```powershell
$env:HP_DATA_DIR = (Resolve-Path ./cache).Path
$env:HP_S3_CACHE = (Resolve-Path ./cache/sprint3).Path
python experiments/verify_sprint3.py --cache
python -m pytest -q tests
```

## Integrity and scope

[provenance](provenance/) contains the three unmodified original experiment inventories. They describe a larger research archive including tensors, historical scripts, intermediate figures and reports. They are provenance records, not the checksum list for this distribution. Similarly, `results/sprint3_cache.sha256` records private cache digests only. The release inventory covers the portable scripts, public products and documentation. Git preserves the archived bytes across checkouts.

In the release root, `experiments/verify_sprint3.py` dispatches to the public verifier and rejects private-cache options. Reproduction writes fresh workspace inventories. A successful public check verifies archived results and scoring, without implying an independent refit from raw data.
