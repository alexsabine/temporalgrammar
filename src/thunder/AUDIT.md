# Audit of `weather.html` (the old "CRR Thunderstorm" page)

Written before any new code. `weather.html` (2,611 lines, about 113 KB) was read, not edited.

## What it models

| Part | What the code does | Where |
|---|---|---|
| "Coherence" of a cloud | `C += L dt` with `L = L_rate × moisture × density × (1 + charge) × ageFactor`. Every factor is a made-up number between 0 and about 2. | 1265–1282 |
| Charge | Top and bottom "charges" rise by `windSpeed × stormIntensity × 0.018` a frame and are clipped at 2.2 and −1.8. No current, no leakage, no field. | 1330–1337 |
| Rupture | `C ≥ C_crit` with `C_crit = Ω ln(Λ/λ0)`. Ω is labelled "temperature". After the flash C keeps 20% and the charges keep 30%. | 1234, 1285, 1288–1306 |
| "Regeneration" | `Σ exp(C/Ω)` over the last 100 frames, normalised and clipped at 5. Nothing reads it back into the physics. | 1308–1320 |
| Leaders | A walker moves step by step with a random heading biased downward and toward stronger "field". Branches split at random (`branchingRate × 0.08`). Positive leaders from the ground spawn with a hand-set "60–85%" chance within 100 px. | 1545–1830 |
| Picture | 2D canvas, flat dashboard styling, metric cards, FPS counter, rain-drop count, MathJax panels. | throughout |

## What is real and what is not

Real in outline: charge separation in an updraft; a breakdown threshold; stepped leaders that branch; upward connecting leaders from the ground; thunder after the flash.

Named but not modelled: dielectric breakdown (there is no electric potential anywhere, so "field-guided pathfinding" is a random walk with a bias); the breakdown field of air (`C_crit` has no units); charging by graupel–ice collisions (the text names it, the code does not use it); the speed of sound (thunder is not timed by distance).

## Readouts

| Readout | Verdict |
|---|---|
| Avg C(t), C_crit, Ω (scale) | Invented quantities. C has no units and Ω is a slider. |
| Ruptures, active leaders, positive leaders | Counts, but of invented objects. |
| "Next rupture" countdown | Extrapolated from the invented rate. |
| FPS, rain drops, mode | Engineering, not science. |

## CRR notation

Uses the superseded forms (`C_crit = Ω ln(Λ/λ0)`, `exp(C/Ω)` kernel, Ω as temperature). None of these is the current definition in the README or in Phoenix `CORE/MATHEMATICS.md` (Fisher–Rao arc on a declared carrier, cut by first passage, regeneration by a past-only weighted mean).

## Conclusion

Rebuild from the physics: charging current, leakage, field, breakdown threshold, a real dielectric-breakdown leader on a solved potential, return strokes, thunder timed by distance. Read the CRR quantities off a declared statistical carrier, as Phoenix requires, and test them against plain rivals.
