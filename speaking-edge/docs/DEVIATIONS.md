# Deviations from the frozen plan, and exploratory additions

The plan (`ANALYSIS_PLAN.md`) was committed as `a292dc8` before any analysis. Changes since:

| # | What changed | When and why | Effect on conclusions |
|---|---|---|---|
| 1 | Probe delay searched in [0.5T, 1.5T) instead of (0, T]. | After the first per-wave target table, before any acoustic–target comparison. For the three records with T = 0.994 s the true delay ≈ T sits on the boundary of (0, T] and the rule picked its alias near 0, which would have matched each wave to the wrong W2 wave. | None on acoustic results (not yet computed). |
| 2 | Secondary target `severity_energy` = 1 − (mean η² over the wave at W2)/(same at W1). | Same moment. W2 is strongly non-sinusoidal, so the height-based severity disagrees with the variance-based record severity (records 3 and 11 come out negative). The planned height-based target remains primary. | Both reported everywhere. |
| 3 | Target `dE` = H1² − H2² added to the prediction script. | After the bubble reproduction suggested the paper's "severity" may be an absolute energy loss. **Exploratory.** | Reported as exploratory. |
| 4 | Event windows re-centred on the W2 crest (`02b`, `08 F2`). | After script 05 showed the breaking burst arrives 0.85–0.9 T after the W1 crest, at the edge of the planned window. **Exploratory, post hoc.** | Reported separately; does not replace the planned result. |
| 5 | Field events use a fixed 1 s window centred on the crest, not the wave period. | A first field run used the wave period as the window and gave R² ≈ 0.05–0.40 for steepness; steepness ∝ H/T², and window-length-dependent features leaked T. With fixed windows R² ≈ 0. The first run is discarded as an artefact (it is described here so the error is on record). | Removes a false positive. |
| 6 | Surrogate control for prediction (Surplus features of one IAAFT / phase / shuffle surrogate of every event). | Requested by the brief (§7), not in the plan. | Reported. |
| 7 | Plan P8 said "a local-level + AR model". Implemented as an AR(1)-around-running-level Kalman filter with parameters from training records. | Simplification. | None. |
| 8 | Plan P4 said "one 2 s window per record" in addition to events. Not run. | Time. | Event-level surrogate results only. |
| 9 | Multiscale entropy, path signatures and DFA were reviewed (literature) but not computed. | Scope. | Stated in the report. |

Not planned and not done: conditional mutual information with non-parametric estimators
(only the linear-Gaussian transfer entropy was computed; ~50 waves per record do not support
more).
