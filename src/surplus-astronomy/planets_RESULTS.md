# Results (bets in BETS.md were committed before `sky.py` was run; nothing was changed afterwards)

Daily positions, 1 January 1900 to 1 January 2100, PyEphem 4.2.1. Output in `sky_output.txt`, numbers in `sky_results.json`.

| Body | Surplus seen from the Sun | Surplus seen from Earth (deg) | per degree of direct distance | retrograde spells | mean arc back (deg) | days spent going back |
|---|---|---|---|---|---|---|
| Sun | 0 | 0 | 0 | 0 | | 0% |
| Moon | | 0 | 0 | 0 | | 0% |
| Mercury | 0 | 16,900 | 0.235 | 630 | 13.4 | 19% |
| Venus | 0 | 4,007 | 0.056 | 125 | 16.0 | 7% |
| Mars | 0 | 3,082 | 0.081 | 94 | 16.4 | 10% |
| Jupiter | 0 | 3,639 | 0.599 | 183 | 9.9 | 30% |
| Saturn | 0 | 2,620 | 1.066 | 193 | 6.8 | 36% |
| Uranus | 0 | 1,591 | 1.877 | 198 | 4.0 | 41% |
| Neptune | 0 | 1,109 | 2.509 | 200 | 2.8 | 43% |
| Pluto | 0 | 939 | 2.962 | 200 | 2.4 | 44% |

- A1, A2, A3 hold. From the Sun no planet ever steps back. From Earth the Sun and Moon never do. Surplus is twice the
  backward arcs to 1e-11 degrees.
- A4: 8 of 8 guesses within 2 (six exact; Neptune and Pluto 200 against my 199).
- A5: all seven guessed ranges right, and Surplus per degree rises at every step from Mars outward. Beyond Saturn a planet
  travels more than twice as far back and forth as it gets.
- A6: holds. Read every 30 days, Mercury keeps 40% of its Surplus, Venus 82%, the rest 94-99%. Read every 365 days, no
  body shows any Surplus at all, the inner planets included (my guess covered only Jupiter outward).
- A7: instrument passed (0.003 degree). One guess wrong: Jupiter's Surplus per degree is smaller from Mars (0.358) than
  from Earth (0.599). Each arc back is longer from Mars but Mars overtakes Jupiter half as often. The other was right:
  Earth seen from Mars has Surplus 0.081 per degree in 94 spells, exactly what Mars has seen from Earth, as it must,
  since both watch the same line from opposite ends.

## What it says

Retrograde motion is the Surplus of the Mole's trace and nothing else: the planets' own journeys have none. The amount
depends on who is watching and how often they look. For the outer planets it is nearly all Earth's own yearly circle,
seen reflected: the further the planet, the more of what is seen is the watcher's motion and the less is the planet's.

## What it does not say

Nothing here tests whether the planets' places go with anything in human life. That needs a stated claim and records
to test it against, and none was used.
