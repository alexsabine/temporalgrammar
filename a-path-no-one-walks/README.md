# A Path No One Walks: Does the Eagle Know What Is in the Pit?

Alexander Sabine, 28 December 2026. Paper, LaTeX source, code and data.

Sort a short line of numbers by exchanging neighbours that stand in the wrong order, and count
the neighbouring pairs still out of order after each exchange. From the line 361542 there are
432 ways to finish, and on every one the count goes up at least once. Average the 432 journeys
step by step and the average never goes up at all. It is exact, and no route walks it.

The paper proves that averaging journeys with common endpoints never adds Surplus (travel
beyond the direct distance) and removes it only where journeys move in opposite directions at
the same step. It reads the published "delayed gratification" score of Zhang, Goldstein and
Levin's self-sorting arrays with two rulers, and draws out what follows for weight averaging,
pooled human feedback and learning.

## What is here

| Path | What it is |
|---|---|
| `paper/A_Path_No_One_Walks.pdf` | The paper, 47 pages. |
| `paper/main.tex`, `paper/figs/` | LaTeX source and figures. Compile with `pdflatex main.tex`, three times. |
| `CODE.md` | Guide to the code: what each script does and which claim in the paper it checks. |
| `code/` | Python scripts. Standard library only, except `make_figs.py`, which needs matplotlib. |
| `data/` | Per-run records of the October 2026 study, 1,600 runs. |
| `october_study/` | The study's protocol, runner, scorer and controls. |
| `results*.json`, `figs/` | Outputs of the scripts, as produced from a fresh copy of this folder. |
| `LICENSE` | Text, data and figures CC BY 4.0. Code MIT. |

## Check every number

With Python 3.10 or later, from this folder:

    python3 code/reproduce.py
    python3 code/checks_layers.py
    python3 code/checks_seat.py
    python3 code/checks_cancellation.py
    python3 code/reproduce_essay1.py
    python3 code/make_figs.py

About three minutes on a laptop. Every random component uses a fixed seed. `CODE.md` has a
table that maps each lemma, result, table and figure to the script that checks it.

## Earlier work

The code grew from two essays on Zenodo, doi:10.5281/zenodo.25388808 and
doi:10.5281/zenodo.25421250. The folder `../eagle-mole-mathematics/` holds the code as it was
published with them.
