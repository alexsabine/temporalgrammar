# Averaging Journeys in a Self-Sorting Array

Code and data for "Averaging Journeys in a Self-Sorting Array: Exact Results on Setbacks,
Cancellation and What Pooled Records Hide" (Alexander Sabine, 28 December 2026), the mathematical
companion to "A Path No One Walks: Does the Eagle Know What Is in the Pit?".

Python 3.9 or later. Standard library only, except `make_figs.py`, which needs matplotlib.
All counts over routes are exact (integers and fractions).

| Claim in the paper | Script | Time |
|---|---|---|
| Theorem 13 (i) for every line of up to 8 elements; monotone mean up to 9 | `code/check1.py` | a few minutes |
| Theorems 19 and 21 for every line of up to 9; Corollary 22; Proposition 23 | `code/check2.py` | under a minute |
| Table 1 for n = 4..7, and the 361542 figures | `code/census.py` | a few minutes |
| Table 1, column n = 8 | `code/census.py 8` | under an hour |
| Proposition 15 (n up to 7), Proposition 18 and the examples of Proposition 27 (b) to (d) | `code/check4.py` | under 1 min |
| First-move peak criterion (n up to 9), full-state snapshot example, almost-every-start proposition (n up to 8), element ruler, upper snapshot bound | `code/check5.py` | under a minute |
| Numbers behind Figs 1 to 8 | `code/make_data.py` | under a minute |
| Figs 2 to 9 (Fig. 1 is reproduced from the companion paper's bundle) | `code/make_figs.py` | seconds |

`data/companion_results.json` is the output of `make_data.py`. `data/census_n8_log.txt` is the
output of `census.py 8`. Lemmas 33 to 35 (the tracker) and the two restated results at the end of
Section 9 are checked by `checks_layers.py` in the code bundle of the companion paper.

Licence: MIT for the code, CC BY 4.0 for the text and figures.
