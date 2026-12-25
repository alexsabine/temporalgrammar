# Is the Surplus a memory or only a trace? Bets written before this check was run

A trace is something left behind. A memory is a trace that changes what happens next. RESULTS.md showed the fungus keeps
its Surplus in place. This asks whether having more of it changes how the network fares when it is grazed.

**Already seen, from the earlier work:** medians by treatment and day of length, mean Surplus, route factor and loops for
Rb and Pv (the tables in `output_Rb.txt`, `output_Pv.txt`). Not seen: any tray-by-tray relation between a day-1 measure
and what follows. Hf and Pi have not been opened at all; they are being downloaded as this is written and are included
if their tables read cleanly.

**Trays.** Grazed trays (coll, mill, nema, wl1, wl2) with frames on days 1, 2, 4 and 8. Grazers are already present on
day 1, so "day 1" is the network one day into grazing, not before it.

**What is measured.**
- Surplus on day 1 (the one that decides the bet): mean route factor over nodes, minus 1. That is Surplus per unit of
  direct distance, so it does not depend on the size of the network.
- Second measure, reported beside it: X / L on day 1, the share of strand length a tree would not need (loops).
- Regrowth (decides the bet): strand length that appears between successive frames, summed over 5 mm rings and days 1 to 8,
  as a share of day-1 length.
- Also reported: net change log(L8 / L1), and loss counted the same way as regrowth.

**The test.** Trays differ by species and grazer, so everything is compared within a species-and-grazer group: subtract
the group's mean from the Surplus, from the regrowth, and from log day-1 length. Then fit regrowth on Surplus and log
day-1 length together ("at equal starting length"). The figure is the standardised slope for Surplus. Its p-value comes
from shuffling Surplus among trays of the same group 5,000 times.

M1 A memory would show as a slope clearly above zero: standardised slope at least 0.3 with p under 0.05.
   My guess, which can fail: it does not show. Slope between -0.3 and 0.3, p above 0.05.
M2 The same test with X / L. My guess: also nothing.
M3 The same two tests on the control trays (ctrl1, ctrl2), as a comparison: if Surplus goes with later growth there too,
   it is not about being grazed. No guess.

**What a null would and would not mean.** With about 45 grazed trays for two species (about 90 for four), only a strong
relation, a correlation of roughly 0.3 to 0.4 or more, could be seen. A weaker one would be missed.
And the route factor ignores how thick strands are, which is where published fungal and slime-mould memory has been found.
