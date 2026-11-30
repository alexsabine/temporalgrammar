# Cradle to Grave: bets written before the checks were run

Each bet is a threshold. `test_model.js` prints PASS or FAIL beside each, and the output is kept as it came out.

1. **Energy.** On the free (gravity) stretches, v² + 2gy never rises between samples by more than 0.5% of its starting value. With drag and friction set to zero it is conserved to within 0.5% from the top of the big drop to the foot of it.
2. **The loop is completed.** With nobody touching anything, the carriage never stops or runs back on a free stretch, and its speed over the top of the loop is at least √(g·r) for the loop's radius there.
3. **Loads a body could take.** Along the whole ride the seat load stays between −1.5 g and +5.5 g, and the sideways load within ±1.8 g.
4. **The count.** With no going back, the count at every cut is π to within 0.02 and the surplus is under 0.02. If the rider rolls back through B radians of phase in a station, the surplus at its cut is 2B to within 3%.
5. **The cut is first passage.** There are exactly twelve cuts, one per station, in order.
6. **The weights.** They sum to 1 to within 1e-9 and agree with a direct calculation of q^(n−j)·e^(S·Ω) to within 1e-9. With q = 0.2 the newest station carries more than half the weight; with q = 0.95 it carries less than a fifth.
7. **The heart.** The rate never exceeds the ceiling for the age, sits within 110 to 180 before birth once it has started, is zero in the Source, and is zero at the end.
8. **Length.** An untouched ride lasts between 7 and 11 minutes.
9. **The track does not run through itself.** No two points of track more than 40 m apart along the rail come within 5 m of each other in space, the loop's own crossing excepted (there: at least 5 m).
10. **Same every time.** Two untouched rides give identical cut times.

## Second set, written before the surplus was changed

The surplus is no longer "how far the rider went back". A station's path is now measured over three things: phase along the track, where the rider is looking, and sideways travel at a fork. dC² = dφ² + (0.5·dψ)² + (π·dx/L)², with ψ the gaze angle in radians, x metres sideways and L the station's length. The shortest path to the cut is straight through, π. S = C − π. Bet 4b above is retired with the control it tested; its last result stays in the earlier output files.

11. **Looking while still.** If the gaze travels Ψ radians while the carriage stands at the summit, the surplus at that cut is 0.5·Ψ to within 5%.
12. **Path minus shortest path.** For a rider whose gaze moves steadily at 0.6 rad/s all through Play, an independent sum of √(dφ² + (0.5·dψ)²) over samples logged outside the model, minus π, agrees with the model's S to within 1%.
13. **Looking at speed adds less than looking when slow.** The same gaze travel (6 rad) adds less surplus in the Forge (fast) than in the Womb (slow), by a factor of at least 3.
14. **A fork alone adds little.** Taking a fork with no looking gives a surplus under 0.05.

### What the first run of the second set showed (test_output_v5.txt)

- Bet 12's rider, looking about steadily, reached a surplus of 13.6, which would multiply that station's weight by about 76. The looking scale of 0.5 was too strong. It is lowered to 0.1, and bets 11 and 12 are re-stated with 0.1 in place of 0.5 before the re-run.
- Bet 13 failed (ratio 0.9, needed 3). Phase moves so slowly, a half-turn per station, that looking dominates the path at any speed. The claim that looking counts for less at speed is false for this model and is not made on the page. The bet stays as written and stays failed.
- Bet 4a failed (0.029). A route that was given, not chosen, moved the carriage sideways in one step at the fork. The decision is now taken where the rails part, so the sideways move is smooth.
