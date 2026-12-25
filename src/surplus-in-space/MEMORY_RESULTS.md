# Results: memory or trace (bets in MEMORY_BETS.md were committed before `memory.py` was run; nothing changed afterwards)

All four species read cleanly. Trays with frames on days 1, 2, 4 and 8: Rb 33, Pv 32, Hf 15, Pi 28. Grazed trays used:
81 in 17 species-and-grazer groups. Control trays: 25 in 5 groups. Output in `memory_output.txt`.

| Day-1 measure | Outcome | Grazed: slope, p | Control: slope, p |
|---|---|---|---|
| Surplus (route factor - 1) | regrowth | -0.11, 0.30 | +0.09, 0.55 |
| Surplus (route factor - 1) | net change in length | -0.24, 0.052 | +0.16, 0.33 |
| Surplus (route factor - 1) | loss | -0.04, 0.80 | -0.21, 0.43 |
| X / L (loops) | regrowth | **+0.45, under 0.001** | +0.33, 0.030 |
| X / L (loops) | net change in length | **+0.52, under 0.001** | +0.34, 0.062 |
| X / L (loops) | loss | -0.01, 0.96 | +0.08, 0.66 |

- **M1: no memory in the Surplus as I defined it.** Trays whose routes were more roundabout on day 1 did not regrow
  more (slope -0.11, p 0.30). My guess of nothing was right. If anything they ended with less (net -0.24, p 0.052).
- **M2: my guess was wrong. Loops do go with what follows.** Trays with a larger share of their length in loops on day 1
  regrew more and ended longer, at equal starting length and within the same species and grazer (+0.45 and +0.52).
  It does not come from losing less: loops made no difference to loss.
- **M3: it is not about being grazed.** The same holds in the control trays, somewhat weaker (+0.33, p 0.03, 25 trays).
- By species, Surplus against regrowth in grazed trays: Rb +0.06, Hf -0.15, Pi -0.34, Pv +0.52 (p 0.03). One of four,
  with nothing allowed for making four comparisons; not to be leaned on.

## What it says

The two things I had been treating as one "Surplus in space" behave differently. The detour, how much further the
network goes than the crow flies, is a trace: it is kept, and it predicts nothing here. The loops, the length beyond a
tree, go with more growth afterwards in every setting tried.

## What it does not say

That loops cause the growth, or that they are a memory. A tray with many loops on day 1 may simply be a vigorous colony
already growing fast, and fast growth then continues. These data cannot separate "loops help it grow" from "a
growing colony makes loops". Separating them needs an intervention (cut loops and not trees, at equal length removed)
or a measure of how fast each tray was already growing before day 1, which this dataset does not hold.
Thickness of strands, where published fungal memory has been found, is still unused.
