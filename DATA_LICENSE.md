# Data provenance and reuse

The [MIT license](LICENSE) covers the original software in this repository. It does not grant rights in third-party data, the NREL report or the accompanying manuscript. No separate open-data license is asserted here for the derived tables or illustrations.

## Field measurements

The source is the U.S. Department of Energy Heat Pump Database study [NREL Field Validation of Air-Source Heat Pumps for Cold Climates (2021–2023)](https://heatpumpdata.energy.gov/data/studies/nrel-field-validation-air-source-heat-pumps-cold-climates-2021-2023). See also J. Winkler and S. Ramaraj, *Field Validation of Air-Source Heat Pumps for Cold Climates*, NREL/TP-5500-84745 (2023), [doi:10.2172/1973090](https://doi.org/10.2172/1973090).

The [archive manifest](data/raw_manifest.csv) records the original file locations, sizes and SHA-256 digests. Obtain the original archives from the provider and consult the applicable terms there. A public download link alone does not establish redistribution rights.

## Contents

- Event summaries include source site numbers, timestamps, equipment descriptors, weather and calculated quantities. Candidate, pairing and calibration tables retain identifiers and times for audit.
- Prediction files contain model outputs keyed to these events. The additional [case-series table](results/figure6_series.csv) contains 20 derived delivered-heat rates and model predictions for each of three manuscript examples.
- The original DOE ZIP files, full 30 s event tensors, trained models and manuscript files are excluded.

Acknowledge the source study and this analysis when using the results. Check the provider’s terms and any applicable permissions before redistribution. No DOE or NREL endorsement is implied.
