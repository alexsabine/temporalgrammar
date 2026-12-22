# The Speaking Edge

A reproducible test of whether Alexander Sabine's **Surplus** (total variation minus net
change of a trajectory) adds information about the physics of breaking waves to what
conventional acoustic measures already give, using the synchronous hydrophone and wave-gauge
records of Zou (2021).

**Result: it does not, on these data.** Read [`REPORT.md`](REPORT.md).

| | |
|---|---|
| [`REPORT.md`](REPORT.md) | Research report; proved / computed / empirical / interpretive claims kept apart |
| [`docs/ANALYSIS_PLAN.md`](docs/ANALYSIS_PLAN.md) | Plan, dated 2026-12-22 and committed (`a292dc8`) before any analysis |
| [`docs/DEVIATIONS.md`](docs/DEVIATIONS.md) | Every departure from the plan and every exploratory addition |
| [`docs/MATHEMATICS.md`](docs/MATHEMATICS.md) | Derivations, relation to known mathematics, identity tests |
| [`docs/DATA_PROVENANCE_AND_QUALITY.md`](docs/DATA_PROVENANCE_AND_QUALITY.md) | Source, checksums, formats, verified properties, problems |
| [`docs/LITERATURE.md`](docs/LITERATURE.md) | Literature review with verified DOIs |
| `speaking_edge/` | Library: `surplus.py` (definitions and identities), `dsp.py`, `events.py`, `features.py`, `surrogates.py`, `models.py`, `tracking.py`, `synthetic.py`, `io.py` |
| `scripts/` | Numbered analysis scripts, one per section of the report |
| `tests/` | 28 automated tests of the identities, surrogates and tracker lemmas |
| `results/` | CSV outputs of every script; `run_log.json` holds seeds, settings and versions |
| `figures/` | 11 figures as SVG and PDF (PNG previews) |

## Install and run

Python 3.13 was used; 3.10+ should work.

```bash
pip install -r requirements.txt
```

```bash
python3 -m pytest -q tests
```

```bash
SPEAKING_EDGE_DATA=/path/with/2GB ./run_all.sh
```

`run_all.sh` downloads the two archives (484 MB) from Zenodo, verifies them against the
SHA-256 hashes published by Mendeley Data, extracts them and runs every analysis. It takes
about 1.5 hours on four cores, most of it in the surrogate tests (`06`) and the field
features (`11`). The data are not stored in this repository (CC BY 4.0, Zou 2021,
doi:10.17632/ymwfns96jr.1, doi:10.5281/zenodo.5778384).

| Script | Report section | Main outputs |
|---|---|---|
| `00_fetch_data.py` | 1 | verified archives |
| `01_data_quality.py` | 1 | `dataset_manifest.csv`, `data_quality.csv` |
| `02_targets_and_features.py` | 1, 2 | `lab_records.csv`, `lab_waves.csv`, `lab_event_features_{F,R}.csv` |
| `03_identities.py` | 2 | `identity_tests*.csv` |
| `04_retention.py` | 3 | `retention_curves.csv`, `retention_summary.csv` |
| `05_synchrony.py` | 4 | `synchrony*.csv` |
| `06_surrogates.py` | 5 | `surrogate_*.csv`, `lab_event_surplus_features_surrogates.csv` |
| `07_zou_reproduction.py` | 6 | `zou_*.csv` |
| `08_prediction.py F` | 6, 7 | `prediction_*.csv`, `surplus_redundancy.csv`, `record_level_descriptive.csv` |
| `02b…`, `08_prediction.py F2` | 7 (exploratory) | `*_F2.csv` |
| `09_tracking.py` | 8 | `tracking_*.csv`, `forecast_horizons.csv`, `transfer_entropy.csv` |
| `10_echo.py` | 9 | `echo.csv`, `echo_real_summary.csv` |
| `11_field.py` | 10 | `field_*.csv`, `retention_lab_vs_field_8k.csv`, `lab_to_field_transfer.csv` |
| `13_relations.py` | 11 | `exponent_relations.csv` |
| `12_figures.py` | all | `figures/` |

All randomness derives from the master seed 20261222 with per-script offsets
(`results/run_log.json`).

## Known limits

- 12 laboratory records; no field breaking-severity measurement.
- Full text of Zou et al. (2022) was not obtainable when this was run; the bubble analysis
  follows its abstract and Manasseh et al. (2006).
- The manuscript title cited in the brief was not found in the working directory; the
  mathematics was taken from `eagle-mole-mathematics/MATHEMATICS.md` (see
  `docs/MATHEMATICS.md` §0).

Licence: not yet set for this folder (the sibling `eagle-mole-mathematics` archive uses MIT for code and CC BY 4.0 for text and figures).
