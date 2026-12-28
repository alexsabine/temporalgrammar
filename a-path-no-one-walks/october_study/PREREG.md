# DG-RULER (2026-10-20): delayed gratification in self-sorting arrays, ruler and reproduction, frozen and anchored

**Parents.**
- P23-ALGOTYPES-2026-10-16 (sweet-gauss; exploratory, not frozen).
- MP-REBUS-PLATONIC-CHECKS-2026-10-14, C7 (busy-franklin; declared, not frozen).

Both found that the published delayed-gratification (DG) trend does not reproduce on the authors' code, that DG depends on the ruler, and that `avg_wandering_range` returns a sum instead of a mean on one exit. This study turns those exploratory results into one frozen, externally anchored test on fresh trajectories. It also reconciles the two analyses: C7 reported a flat trend with the official statistic, while ALGOTYPES attributed part of a trend to the sum-versus-mean bug. Owner instruction: OD-29 and the owner's message of 2026-10-20 (notebook/PROMPT_LOG.md).

**Paper under test.** Zhang T., Goldstein A., Levin M., "Classical sorting algorithms as a model of morphogenesis: self-sorting arrays reveal unexpected competencies in a minimal model of basal intelligence", *Adaptive Behavior* 33(1) (2025), doi 10.1177/10597123241269740; arXiv 2401.05375.
- **Published DG** for cell-view bubble sort with 0, 1, 2 and 3 frozen cells: 0.24 / 0.29 / 0.32 / 0.37.
- **Code:** github.com/Zhangtaining/cell_research @ 1fd2bd5. It is imported by path from a clone outside Phoenix and never copied; the file sha256 values are recorded by the runner.

## Design (`run_dg.py`, `score_dg.py`)
- **Conditions.** All have 100 cells with values 0..99 and 100 experiments for each count of 0, 1, 2 and 3 frozen cells. Frozen cells are placed with replacement, as in the authors' driver, with the driver's 1 s stopping-rule poll.
  - `cv_movable`: the committed code. Frozen cells can be swapped by active neighbours; this is the condition the code implements.
  - `cv_immovable`: Phoenix's documented one-line variant, in which a frozen target is never swapped.
  - `cl_movable` and `cl_immovable`: Phoenix's textbook left-to-right bubble passes, with frozen cells that never initiate a swap.
- **Draw rule** (no held-out trajectory exists at freeze). The seed for (condition c, frozen count k, experiment e) is `int(sha256(f"{BLOCK_HASH}|{c}|{k}|{e}")[:16], 16)`. BLOCK_HASH is the hash of the Bitcoin block at height H_draw = (height of the first block attesting this study's FREEZE.json) + 6, read from blockstream.info and mempool.space, which must agree.
- **Seen before the freeze, and therefore excluded:**
  - every seed of MP-REBUS C5–C8 (`10000·k + e`);
  - ALGOTYPES' seeds;
  - the development smoke run with BLOCK_HASH = "DEVELOPMENT-ONLY" (1 experiment per cell).

  None can coincide with the draw except by a 64-bit collision.
- **Statistics, fixed now.**
  - The official DG is the authors' `avg_wandering_range` on their `get_monotonicity` trace (adjacent descents), executed from their file.
  - The corrected DG is the same function with both early exits returning the mean.
  - The rulers are inversions (Kendall distance) and adjacent descents.
  - Surplus on a trace e is S = Σ|Δe| − |e_end − e_0|, and B is the total of the rises.

## Predictions and verdict (scorer `score_dg.py`; all thresholds fixed here)
- **MP-a (must-pass):** at least 95 % of `cv_movable` runs with 0 frozen cells end sorted.
- **MP-b (must-pass):** in every classical run with 0 frozen cells, the number of swaps equals the initial inversion count.
- **P1, the ruler theorem:**
  - in every experiment of every condition, S_inv = 0 and every swap removes exactly one inversion;
  - S_adj > 0 in every experiment;
  - S_adj = 2·B_adj wherever the trace does not end above its start.
- **P2, the published movable trend does not reproduce (official statistic):**
  - the upper 95 % bound of the OLS slope of DG on frozen count in `cv_movable` is below 0.0215, half the published slope of 0.043; **and**
  - the lower 95 % bound of mean DG with 0 frozen cells exceeds 0.29, the published 0.24 plus 0.05.
- **P3, the same with the corrected statistic (secondary).** It is reported with the number of runs in which the two statistics differ.
- **P4, a textbook sort with immovable obstacles shows the rise without any cell-level policy:** the lower 95 % bound of the slope in `cl_immovable` exceeds 0.0215.
- **D1 (descriptive):** the `cv_immovable` slope.
- **Verdict word:**
  - VOID if MP-a or MP-b fails;
  - RESULT if P1, P2 and P4 all hold;
  - otherwise FAIL, naming the parts that failed.

Intervals use the normal approximation (z = 1.96).

## What the outcomes mean
- **RESULT** means three things, all of them domain claims about a published result:
  - On the committed code, the published DG trend and level for frozen cells are not reproduced.
  - DG is a property of the adjacent-descent ruler, since on inversions nothing ever goes backward.
  - A plain textbook sort with immovable obstacles produces a rising DG.
- **Rung.** At most R6 / PASS-0. The ceiling is "PASS-0; weak anchor" unless a Bitcoin attestation precedes exposure **and** the owner's signed tag is verified before the draw.
- **The CRR-specific content** is the exact identity S = 2B: DG-style backtracking is the surplus of the path on the chosen ruler. That is R0/R1 and not evidence for CRR (P-G4).
- **FAIL on P2** would mean the published trend does reproduce on fresh trajectories. That would correct the parent studies and be reported first.

## Rival with no CRR content
The ordinary reading needs nothing from CRR:
- an adjacent bubble swap removes exactly one inversion (Knuth, TAOCP vol. 3, §5.2.2);
- DG is a statistic of a non-monotone proxy for disorder;
- obstacles change the trace through a ratio statistic's denominator.

This study tests that ordinary reading against the published claim. It does not test CRR.
