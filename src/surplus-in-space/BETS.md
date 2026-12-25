# Is the Surplus of growth stored in space? Definitions and bets, written before the data were analysed

The idea (A. Sabine, 25 December 2026): as a mycelial network grows in time, its Surplus is stored in space.

What had been looked at when this was written: the column names and one frame (`Rb_ctrl1_d1_3`) of the dataset, to learn
its layout. No comparison between days, treatments or species had been made.

## Definitions

Surplus, as in `eagle-mole-mathematics/MATHEMATICS.md`: travel minus direct distance, S = C - C*.

**In time.** A growing tip makes a journey. Its travel is the length it has grown. Its direct distance is how far it now is,
in a straight line, from where it began.

**In space.** A node v of the network lies at straight distance D(v) from the wood block the fungus grew from, and at
distance P(v) along the network (shortest path). Its Surplus is s(v) = P(v) - D(v). The ratio P/D is the "route factor"
that the Fungal Network Analysis software reports for every node, so the dataset already holds this number.

**The exact part (no data needed).** A strand is the path its tip took. In a network with no fusion and no withdrawal,
the path from the wood to v is the journey of the line of tips that reached v, so the Surplus of that journey in time
equals s(v) in space, exactly. Two things break the equality, both in one direction:
- fusion joins strands and can open a shorter path, so P(v) can only fall;
- withdrawal removes strands, so what was travelled is no longer there to be measured.
So: Surplus in space <= Surplus in time, and total length grown = length present + length withdrawn.
The idea is therefore true as bookkeeping for anything that grows by laying its own path, and the question for data is
**how much is kept, and whether it stays where it was put.**

## Data

Fricker, Aguilar-Trigueros & Boddy, "Fungal Network Grazer Analysis - Dataset", Zenodo 10.5281/zenodo.14931953 (CC BY 4.0);
experiment of Crowther, Boddy & Jones 2011 (Oecologia 167:535). Four wood-decay fungi (Hf, Pv, Pi, Rb) growing from a wood
block over soil, photographed on days 1, 2, 4 and 8, five trays per treatment; treatments are two controls and five kinds
of grazer. Only the `-results.xlsx` tables are used (nodes, edges, graph summary). Rb and Pv first.
A tray's series is the files `<species>_<treatment>_d1|d2|d4|d8_<replicate>`. This reading of the names (d = day, last number
= tray) is an assumption; C0 checks it.

Per frame: s(v) from the software's route factor, checked against my own shortest paths; strand length in 5 mm rings of
straight distance from the wood (an edge is placed by its two ends' mean distance); total length L; tips; loops
(cyclomatic number); tree excess X = L - (length of the minimum spanning tree).
"Old ground" for a tray = rings lying wholly inside the distance that contains 90% of its day-1 nodes.

## Checks and bets

C0 Instrument. (a) My shortest-path route factor agrees with the software's (median absolute difference under 2%) on 5 frames.
   (b) Same tray across days: the wood block's centre moves by less than 3 mm between frames in at least 80% of trays
   (if not, the naming assumption or the registration is wrong and B1-B3 are not run as written).

B1 The record stays put. Controls only (ctrl1, ctrl2). In old ground, day 8 against day 1:
   (a) strand length ratio; (b) ratio of mean s(v) over nodes in old ground.
   "Stored in space" predicts both near 1. I count it as holding if the median tray lies in 0.8 to 1.25 for both, in each species.
   My guess, which can fail: (a) holds for neither species (cord-formers thin out behind the front; ratio under 0.8),
   (b) holds (what survives keeps its detour).

B2 Erasure by grazing. Ring-resolved loss = sum over rings of length lost between successive frames. As a share of day-1
   length, the median over grazed trays exceeds the median over control trays, in each species. (If the record can be
   eaten, it is a record in the material and nowhere else.)

B3 Surplus per distance. For each control frame, fit s(v) = a + b D(v) over nodes. Report b (Surplus per mm of direct
   distance, the counterpart of "Surplus per move tends to about 0.51" in the sort) by day. No target.
   My guess: b lies between 0.05 and 0.25 and changes by less than 25% from day 1 to day 8 in the median control tray.

B4 Coarse time loses Surplus (the counterpart of Lemma 5). The Surplus of a tray's total-length trace over the four days,
   TV(L) - |L8 - L1|, is never more than the same quantity summed over rings, in every tray (this is a theorem, checked as
   an instrument test), and in the median tray the whole-tray trace shows under half of what the rings show.

B5 The model, where the truth is known (`src/mycelium`, seeds 1-5, standard run to day 30, read at days 8, 12, 16, 24, 30).
   (a) length grown = length present + length withdrawn, to within 2% (fusion bridges and wood contacts add a little).
   (b) the ring method, given only those five frames, recovers under 60% of the length truly withdrawn (frames are coarse).

B6 The sort has no such store. For bubble sort, each child's walk along the line has travel (swaps it took part in) and
   direct distance (|end place - start place|). Claim: the total of travel minus direct distance is 2 Inv(w) - F(w), F being
   Spearman's footrule, the same for every route from w. Checked on every route for n <= 6. So the Mole's Surplus, which
   differs between routes, is not written into where the children went, and nothing of the route is left at the end.

## What cannot be checked with these data

Four frames a week do not show single tips, so the tip-by-tip equality is not tested here, only its consequences.
That needs hourly graphs with tracked tips (for example the AMOLF/SPUN arbuscular mycorrhizal time-lapses of Oyarte Galvez
et al. 2025, or Schmieder et al. 2019), cited from memory and not yet looked at.

## Added after RESULTS.md was first written, before this check was run

B7 Is 0.16 per mm particular to the fungus? For each control frame keep the nodes where they are and rewire them two ways:
   a Delaunay triangulation (about as direct as a planar network can be) and the minimum spanning tree of that
   triangulation (the least material that joins them). Straight edges, the wood's rim nodes joined to its centre as in
   the data. Fit the same slope b.
   My guess: Delaunay under 0.08, spanning tree above 0.30, the fungus between them on every day in both species.
   If the fungus sat on the Delaunay figure the steady 0.16 would say little; if the two rewirings are also steady from
   day 1 to day 8 (change under 25%), steadiness is a property of the points and not of how the fungus joins them.
