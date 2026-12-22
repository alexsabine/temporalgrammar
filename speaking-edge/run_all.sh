#!/usr/bin/env bash
# Reproduce everything. About 1.5 h on 4 cores; 06 (surrogates) and 11 (field) dominate.
# Data location: $SPEAKING_EDGE_DATA (default /home/user/speaking-edge-data), ~1.3 GB after extraction.
set -euo pipefail
cd "$(dirname "$0")"
python3 -m pytest -q tests
python3 scripts/00_fetch_data.py
python3 scripts/01_data_quality.py
python3 scripts/02_targets_and_features.py
python3 scripts/03_identities.py
python3 scripts/04_retention.py
python3 scripts/05_synchrony.py
python3 scripts/06_surrogates.py
python3 scripts/07_zou_reproduction.py
python3 scripts/08_prediction.py F
python3 scripts/02b_features_w2_centred.py     # exploratory
python3 scripts/08_prediction.py F2            # exploratory
python3 scripts/09_tracking.py
python3 scripts/10_echo.py
python3 scripts/11_field.py
python3 scripts/13_relations.py
python3 scripts/12_figures.py
