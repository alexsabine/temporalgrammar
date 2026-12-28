# Averaging Journeys in a Self-Sorting Array

Code and data for "Averaging Journeys in a Self-Sorting Array: Exact Results on Setbacks,
Cancellation and What Pooled Records Hide" (Alexander Sabine, 28 December 2026).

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
| Empirical illustration of Section 3 (1,600 recorded runs, three choosers, hand example) | `code/check6.py` | seconds |
| Numbers behind Figs 2 to 9 | `code/make_data.py` | under a minute |
| Fig. 1 | `code/make_fig1.py` (needs numpy) | seconds |
| Figs 2 to 9 | `code/make_figs.py` | seconds |

`data/results.json` is the output of `make_data.py`. `data/census_n8_log.txt` is the output of
`census.py 8`. `data/raw_*.json` are the per-run records of the 1,600 runs used in Section 3
(cv = cell-view, cl = textbook bubble sort; immovable = frozen cells that cannot move, movable =
frozen cells that can be pushed).

Licence: MIT for the code, CC BY 4.0 for the text and figures.
