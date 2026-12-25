# Results (bets in BETS.md were committed before any of this was run)

Files: `sort_space.py` (B6), `model_check.js` (B5), `fetch.py` + `extract.py` + `analyze.py` (C0, B1-B4), `posthoc.py`
(checks added after seeing results, labelled as such), `rewire.py` (B7, bet added and committed before it was run; needs scipy). Outputs are the `*_output.txt`, `output_*.txt`, `posthoc_*.txt` and
`results_*.json` beside them. Data: Zenodo 10.5281/zenodo.14931953, species Rb (138 frames, 35 trays) and Pv (172 frames,
35 trays). Hf and Pi have not been run.

## What was found

1. **Surplus per distance sits at about 0.16 per mm, and holds there in Rb.** In control trays the Surplus of a node rises
   by about 0.16 mm for each mm it lies from the wood: Rb 0.156, 0.159, 0.164, 0.159 (days 1, 2, 4, 8), and the same within
   each control batch (0.149-0.153 and 0.161-0.167). Pv 0.170, 0.172, 0.176 to day 4; after that its two control batches
   part (0.138 and 0.209 on day 8; 0.128 and 0.227 on day 16), so the pooled 0.158 and 0.180 hide a split and Pv is steady
   only to day 4. Over the week the networks grew to 1.3-6.6 times their length. (B3: both guesses right on the medians.)
   **How much of this is the fungus (B7, run afterwards):** the same nodes rewired as directly as a planar network allows
   give 0.04; rewired with the least material that joins them, 0.6 (Rb) and 0.9-1.5 (Pv). The fungus lies between in
   90 of 90 control frames, about a quarter of the way up from the direct end. So the level is the fungus's own.
   The steadiness is not: both rewirings of Rb are just as steady from day 1 to day 8 (0.94 and 1.06), so by the test set
   down in B7 steadiness belongs to where the nodes are, not to how the fungus joins them. In Pv the least-material tree
   drifts (1.29) while the fungus does not (1.06).
2. **The record stays where it was put, for at least a week.** In the ground the fungus already held on day 1, day 8
   against day 1 in controls: strand length 1.23 (Rb) and 1.15 (Pv); mean Surplus 1.15 and 1.19. Both inside the 0.8-1.25
   band, so B1a and B1b hold in both species. My guess that old ground would thin out by day 8 was wrong. In Pv on day 16
   (not in the bets) old-ground length is 0.86 of day 1 and mean Surplus 1.17: thinning has begun and the Surplus has not fallen.
3. **Little is taken back in a week, as far as four frames can show.** Loss seen ring by ring, as a share of day-1 length,
   controls: 4% (Rb), 12.5% (Pv). This is a floor. In the model, where the truth is known, the same method saw 43-49% of
   what was really withdrawn (B5b passed).
4. **Eating the record does not lower the Surplus read in space. It raises it.** Woodlice (wl2) removed 65% of the Rb
   strand length in a week; mean Surplus of what was left went from 3.5 to 11.8 mm and the route factor from 1.09 to 1.33.
   The model does the same: with about 60% of all strands withdrawn by day 30, mean Surplus rose from 0.22 cm to 1.2-2.4 cm.
   When a direct strand goes, what remains is the long way round.
5. **The sort stores nothing (B6 holds).** Travel minus direct distance of the children's own walks is 2 Inv(w) - F(w) on
   every one of 1,095,266 routes (n = 3..6), while the Mole's Surplus differs between routes for 577 of 720 starts at n = 6.
   From six reversed: 12 in space on every route, 0 to 10 (mean 4.838) on the Mole's ruler.
6. Share of length a tree would not need (X / L), not a bet: Rb steady at 0.25-0.30; Pv falls from 0.38 to 0.26-0.29 by day 16.

## What this says about the idea

For controls over a week the idea holds in the plain sense tested: what was laid stays, in place, and the fungus carries
a Surplus per distance of its own, between the most direct and the most sparing ways of joining the same points. But finding 4 means the statement needs one more term. Surplus read in space is
(Surplus of the growing) - (short cuts opened by fusion) + (detours forced by loss). Space holds a record of what was
taken away as well as of what was grown, and from one picture the two cannot be told apart.

## Bets that failed, and errors of mine in BETS.md (left as written there)

- BETS.md says fusion and withdrawal break the equality "both in one direction", so Surplus in space <= Surplus in time.
  **Wrong.** Withdrawal of a strand on the shortest path lengthens the path (finding 4). Only fusion acts in one direction.
- C0b failed (wood centre moves 32 mm and 65 mm between frames). The check was badly made: frames are cropped separately
  and share no pixel frame. Every measure used is a distance from the wood within one frame, so none needs a shared frame.
  BETS.md said B1-B3 would not be run as written if C0b failed; they had already run in the same script. The naming
  assumption was then checked another way (posthoc 1): ranks of tray length on successive days agree, median 1.00 (Rb)
  and 0.90 (Pv), against 0.00 with tray numbers shuffled.
- B4 called an inequality between Surplus of the whole-tray trace and Surplus summed over rings "a theorem". It is not
  (6 of 32 Pv trays break it): rings can have net changes of opposite sign. The true statement is about losses, and holds
  in 65 of 65 trays (posthoc 3). The whole-tray trace shows no loss at all in 47 of 65 trays; rings show some in every one.
- B5a failed on its tolerance: present + withdrawn is 3.0-3.6% above grown in the model, not within 2%. The extra is
  strand the model lays without counting it as growth (fusion bridges, first sprouts, wood contacts).
- An error caught while running B7: its first version fitted the fungus's slope without leaving out the few nodes the
  network does not reach, which the software marks with a huge route factor. It gave 0.126 for Pv day 16 where `analyze.py`
  gives 0.180. `rewire.py` now uses `analyze.py`'s own function; `rewire_output.txt` is the corrected run.
- B2 passed in both species, but in Pv only just (0.131 grazed against 0.125 control; Pv coll has 2 complete trays).
  It should not be leaned on for Pv.

## Not checked

- Tip by tip: these frames do not show single tips. The equality itself is only argued, and tested in the model's bookkeeping.
- The software's segmentation is taken as given. Hf and Pi. Any statistics beyond medians over 10 control trays a species.
