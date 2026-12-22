# The Speaking Edge: Surplus and multiscale information in ocean acoustics

Research report, 2026-12-22. Data: Zou (2021), laboratory flume (12 runs) and Lake George
(26 records). Framework: A. Sabine's Surplus measure. Every number below is in `results/`;
every figure in `figures/` (SVG, PDF, PNG).

## Summary

**The data do not support the proposition** that the temporal organisation of fast acoustic
activity, as measured by Surplus and its retention across timescales, carries physically
meaningful information about wave breaking that conventional acoustic measures fail to
preserve.

1. *Mathematics.* All stated identities hold exactly on 1,272 real trajectories. For these
   signals Surplus equals total variation to four decimal places, the retention curve is the
   first-order structure function (Higuchi curve), and its exponent is the Higuchi dimension
   minus one. Surplus is an interpretable reformulation, not a new quantity.
2. *Primary test.* No acoustic model predicted independently measured wave-by-wave breaking
   severity in held-out records (out-of-record R² between −0.75 and +0.20, every 95 % interval
   containing zero). Adding Surplus to conventional features changed R² by −0.21
   [−0.86, +0.30] (ridge) and −0.10 [−0.22, +0.06] (random forest). The pre-registered
   criterion for a positive finding was not met.
3. *Temporal organisation.* Surplus is sensitive to temporal organisation (it is 16 % below
   phase-randomised and 2.3 % below IAAFT surrogates in every event tested), but Surplus
   features computed on surrogates predicted severity no worse than those of the real
   signals. The sensitivity is real; it is not physical information about severity here.
4. *Limits.* There are 12 laboratory records. The test can detect a large effect and cannot
   exclude a small one. The original paper's full text was unavailable, so its severity
   definition and thresholds could not be matched. The field data contain no breaking
   severity measurement at all.

Claims are labelled **[proved]** (mathematical, proof in `docs/MATHEMATICS.md`),
**[computed]** (exact numerical fact about these files), **[empirical]** (statistical, with
uncertainty), **[interpretive]** (our reading), and *planned* or *exploratory* with respect to
`docs/ANALYSIS_PLAN.md` (committed before analysis as `a292dc8`).

## 1. Data

**[computed]** Both archives match the SHA-256 hashes published by Mendeley (obtained via the
Zenodo mirror; see `docs/DATA_PROVENANCE_AND_QUALITY.md`). The laboratory set is 12 runs of
about 60 s: hydrophone at a nominal 19 kHz, two wave probes at 19 Hz, regular waves of
0.81–1.02 Hz, 45–58 usable waves per run, 624 in all. The Lake George set is 26 records of
about 20 min: hydrophone as 16-bit PCM at 8 kHz, one wave probe at 25 Hz.

Points that matter for what follows:

- The raw laboratory hydrophone signal is dominated by the wave's own pressure (≈1 Hz) and by
  mains harmonics; sound is a small residue (fig. 1).
- A mains line at 50.35 Hz suggests the laboratory rate may be 0.7 % below 19 kHz. Unresolved;
  immaterial to the conclusions.
- Lake George amplitudes are integer counts of unknown gain, with clipping in 9 records.
- W1 leads W2 by 0.78–1.03 s (≈1.5 m). The breaking burst is heard 0.85–0.9 wave periods after
  the crest passes W1, i.e. as it reaches W2 (fig. 4c).

**Independent physical targets** (from W1 and W2 only, never from the hydrophone), per wave:
H1, H2, period, ΔH, ΔE ∝ H1² − H2², height-based severity s = 1 − (H2/H1)² (*planned
primary*), and energy-based severity s_E = 1 − ⟨η²⟩₂/⟨η²⟩₁ (*added*, because W2 is far from
sinusoidal and the height-based value is negative on average in two runs). Record-level
energy-based severity ranges from 0.07 to 0.59. 63–65 % of the variance of wave-level severity
lies between records.

**[interpretive] Caveat on the target.** Breaking was forced by a submerged obstacle. Energy
missing at W2 includes reflection and non-breaking losses at the obstacle. Run 07 has the
largest fractional loss (0.59), the smallest waves and among the quietest acoustics. The
probes measure energy loss between them; they do not isolate breaking.

## 2. Surplus of the recordings *(planned)*

**[proved]** S = 2 min(U, D); S_P ≤ S; nested partitions give non-increasing S_P; the loss
under a partition is the sum over blocks of 2 min(U_b, D_b).
**[computed]** Worst relative violation over 1,272 trajectories: 8 × 10⁻¹² (rounding).

**[computed]** Per laboratory record, 500 Hz high-passed: S = 103–152 V/s; S/RMS =
4,900–22,000 s⁻¹; S/C > 0.9998. Raw (detrended only): S = 103–152 V/s — the same to three
figures, although the raw signal's RMS is 30–130 times larger. **Total variation is carried
almost entirely by the highest frequencies present.** A 2 V swing of wave pressure
contributes about 4–7 V of travel per second; the kHz band contributes about 125 V/s. Surplus
of a raw trajectory is therefore blind to the slow, coherent, energetically dominant part of
the signal, and at the native sampling interval it is governed by the noise and
quantisation floor (retention falls as τ⁻¹ from the first lag, as for white noise).

Unnormalised Surplus is not compared between laboratory and field anywhere in this report.

## 3. Retention across timescales *(planned)*

Figure 3. Range for exponents, fixed before use: *fine* 1–8 samples (53–420 µs: inside the
shortest acoustic periods) and *coarse* 32–1024 samples (1.7–54 ms: longer than the longest
period passed by the filter, shorter than a wave period).

**[computed]** High-passed records: α_fine = 0.76–1.00 (median 0.92), α_coarse = 0.98–1.01.
Benchmarks: white Gaussian 1.00/1.00; random walk 0.50/0.52; band-limited Gaussian 0.98/1.01;
synthetic bursts 0.77/0.97; a 2 kHz sinusoid has no scaling range (0.77/1.26, oscillating
curve). Raw records: 0.67–0.84 / 0.30–0.49, the coarse value reflecting the wave pressure.

**[computed]** The spectrum-only (Gaussian) prediction η_G reproduces the observed curve to
within a constant factor per record beyond the first lags: the ratio η/η_G is roughly flat in τ at a
level of 0.5–1.05 (fig. 3c), set by the increment-shape ratio ρ (0.63–0.96 at lag 1; 1 for
Gaussian increments). α_coarse and its Gaussian prediction agree to 0.03 in every
record. **So the retention *profile* is a second-order (spectral) object; the only
non-spectral content is one number per record, an intermittency ratio.**

**[computed]** With proper anti-aliased decimation instead of subsampling, "retention" of the
high-passed signal drops to 10⁻⁴ by 32 samples and to zero after, because nothing is left
below the new Nyquist frequency. The slow τ⁻¹ tail of the partition curve is aliasing of
high-frequency content into coarse samples, not slow structure.

**[empirical]** Do breaking conditions differ in retention profile? Across the 12 records,
record-mean α_fine, α_coarse and ρ correlate with record severity at |Spearman ρ| = 0.64–0.66
(p ≈ 0.02–0.03, uncorrected, eleven features examined), no more strongly than burst fraction
(0.63) or RMS (0.57). With n = 12 and multiple features this is descriptive only.

**[proved/computed]** α = D_Higuchi − 1 = 1 − ζ₁ (agreement to 3 decimals on fBm; r = 0.995 on
130 real events). α is not a physical constant and not a new exponent.

## 4. Synchrony and cancellation *(planned)*

Figure 4. Each record's ~52 wave events (0.9 s windows) were averaged under three alignments.

**[proved]** J(t) = 2 min(EΔ⁺, EΔ⁻); ΣJ = L_sync; E[S] − S(mean) = L_sync − endpoint term,
which reduces to Lemma 5 only for shared endpoints. With free endpoints averaging can add
Surplus (explicit example in MATHEMATICS.md); it cannot add travel.
**[computed]** All three identities hold for all 114 ensembles. The endpoint term is at most
0.02 % (high-passed), 1.4 % (raw) and 4.7 % (envelope) of L_sync.

| Fraction of travel surviving the mean (median over records) | unaligned | W1 crest | burst peak |
|---|---|---|---|
| waveform, high-passed | 0.169 | 0.160 | 0.156 |
| waveform, raw | 0.170 | 0.163 | 0.160 |
| envelope (50 Hz low-pass) | 0.228 | 0.209 | 0.393 |
| independent-noise baseline n^(−1/2) | 0.139 | | |

**[empirical]** 84 % of acoustic travel disappears under ensemble averaging, and it disappears
equally whether or not the events are aligned on the physical wave. What survives is the
finite-sample residue of incoherent noise. Raw waveforms behave identically, because their
travel is high-frequency (§2), even though their wave-pressure component is perfectly
phase-locked. Only the *envelope* aligned on its own maximum keeps more (0.39), and that
alignment is circular: it uses the acoustic signal to align the acoustic signal.

**[empirical]** Grouping (pooled, 624 events): mean within-group survival is 0.158 for the 12
records against 0.171 for 12 random groups of the same sizes; 0.085 (wave-height tertiles)
and 0.086 (severity tertiles) against 0.087 for 3 random groups. Within-group cancellation is
88 % of the total for records and 96 % for tertiles, the same as for random groups.
**Organising events into physically coherent groups preserves nothing that random grouping
does not.** Sound from bubbles has no reproducible phase from one wave to the next, so there
is no "route" shared between events for an average to keep or lose.

## 5. Does historical ordering matter? *(planned; 60 events × 199 surrogates × 5 types)*

Figure 5. **[computed] Surrogate properties verified:** phase-randomised surrogates preserve
the power spectrum to rounding and not the amplitudes; shuffles and block shuffles preserve
amplitudes exactly and not the spectrum; IAAFT preserves amplitudes exactly and the spectrum
approximately (relative rms error of the amplitude spectrum up to 0.18).

| Observed ÷ surrogate mean (median over events); share of events with p < 0.05 | shuffle | phase | IAAFT | 2 ms blocks | 100 ms blocks |
|---|---|---|---|---|---|
| Surplus | 0.855; 88 % | 0.840; 100 % | 0.977; 100 % | 0.995; 73 % | 1.000; 13 % |
| circular travel (C + C*, a different statistic) | same to 3 d.p. | | | | |
| increment ratio ρ | 0.969; 95 % | 0.840; 100 % | 0.977; 100 % | 0.999; 77 % | 1.000; 8 % |
| η(4 samples) | 1.10; 73 % | 0.99; 72 % | 0.98; 55 % | 1.00; 7 % | 1.00; 3 % |
| α_coarse | 1.00; 8 % | 1.00; 20 % | 1.00; 5 % | 1.00; 7 % | 1.00; 12 % |
| within-event Surplus variability (CV over 32 sub-blocks) | 7.1; 100 % | 8.8; 100 % | 3.9; 88 % | 2.6; 100 % | 1.03; 17 % |
| envelope kurtosis | 1.6; 100 % | 112; 100 % | 1.6; 95 % | 1.0; 57 % | 1.0; 22 % |

**[empirical]** Surplus is lower in the real signal than in every spectrum-preserving
surrogate: bursts put large increments in few places, which lowers mean |Δp| at fixed
spectrum. The difference from IAAFT (2.3 %) is significant in all 60 events. Endpoint
effects are negligible (C* is 10⁻⁴ of C; circular travel gives the same answer). Reordering
at 100 ms and longer changes nothing: **the organisation Surplus responds to lives below
about 100 ms**, i.e. within a burst, not across a wave. α_coarse is not sensitive to
ordering at all.

**[empirical] The decisive control.** Surplus features recomputed from one IAAFT surrogate of
every event predict severity with out-of-record R² = 0.14 (both severity definitions);
from phase-randomised surrogates 0.15 and 0.10; from the real events −0.12 and 0.05. All are
within each other's uncertainty (§6). Destroying the temporal organisation that Surplus is
sensitive to does not reduce what Surplus features say about severity.

A significant surrogate difference establishes sensitivity to temporal organisation. It did
not, here, correspond to physical information.

## 6. Comparison with established acoustics

**Reproduction of Zou et al. (2022): partial, blocked.** The full text could not be obtained.
Implemented from its abstract and from Manasseh et al. (2006): pulses on the high-passed
signal, an amplitude threshold and a steepness (height/period) threshold on individual sound
waves, a 6 ms window, frequency from the first period, Minnaert radius with γ = 1.4,
ρ = 998 kg m⁻³, P = 101,325 Pa + ρg·0.05 m. Thresholds were scanned (0.05, 0.1, 0.2 V;
steepness quantile 0, 0.5, 0.9), not tuned.

**[empirical]** Mean bubble radius 0.9–2.7 mm (0.1 V trigger), pulse rates 0.15–9.5 s⁻¹.
The linear radius–severity relation reported in the abstract is **not reproduced** against
fractional severity: Spearman from +0.57 to −0.60 depending on threshold, none significant
at n = 12. *Exploratory:* against *absolute* energy loss (σ²_W1 − σ²_W2) the lowest threshold
gives r² = 0.71, Spearman 0.85–0.87 (p ≤ 0.001), but this vanishes at 0.1 V and above, and
radius correlates as well with incoming wave energy (0.86–0.89). Whether the paper's
"severity" is an absolute loss cannot be settled without its text. Pulse *rate* is the more
stable correlate (Spearman 0.60–0.71 with fractional severity and 0.76–0.83 with absolute loss at the two
lower thresholds; weaker at 0.2 V).

**The Gaussian control *(planned)*.** For a stationary Gaussian process E[C]/T is a spectral
moment. **[empirical]** Out of record, conventional features predict log(S/RMS) with
R² = 0.95, band Surplus rates with 0.84–0.87 below 4 kHz (0.25 above), ρ with 0.70, α_fine with 0.69, short-lag
retention with 0.62–0.77. What conventional features do not predict is long-lag retention
(η at 512–1024 samples: 0.10–0.20) and α_coarse (0.00), and those are the quantities that are
insensitive to ordering and pinned at the white-noise value. Surplus mostly duplicates
spectral centroid, bandwidth and kurtosis.

## 7. Primary test: independent physical grounding *(planned)*

Figures 6 and 7. 624 waves, 12 records, leave-one-record-out; penalty chosen by nested
leave-one-record-out; 2,000 record-level bootstrap resamples; 499 permutations with refitting.
"Within-record R²" centres target and prediction per record, removing what could be had from
recognising the run.

Height-based severity (primary target), ridge / random forest:

| Model | features | R² pooled [95 %] | R² within record | RMSE |
|---|---|---|---|---|
| M1 conventional | 20 | 0.04 [−0.33, 0.28] / 0.14 [−0.26, 0.42] | −0.10 / −0.34 | 0.257 / 0.244 |
| M2 Surplus only | 27 | −0.12 [−0.51, 0.16] / −0.03 [−0.34, 0.33] | −0.01 / −0.20 | 0.278 / 0.266 |
| M3 conventional + Surplus | 47 | −0.17 [−0.82, 0.25] / 0.04 [−0.32, 0.38] | −0.04 / −0.25 | 0.284 / 0.257 |
| M4 conventional + wavelet/temporal | 36 | −0.75 [−2.82, 0.27] / 0.20 [−0.17, 0.50] | −2.41 / −0.17 | 0.348 / 0.235 |
| M5 all | 63 | −0.17 [−0.76, 0.24] / 0.10 [−0.27, 0.44] | −0.60 / −0.18 | 0.284 / 0.249 |

MAE 0.18–0.23 throughout, against a target s.d. of 0.26.

**Primary contrast, M3 − M1:** ΔR² = −0.21 [−0.86, +0.30] (ridge), −0.10 [−0.22, +0.06]
(forest); ΔRMSE = +0.027 [−0.036, +0.101]. Within-record permutation of the Surplus block:
p = 0.53. Energy-based severity: ΔR² = −0.01 [−0.19, +0.27], p = 0.56.
**[empirical] No model has out-of-record skill, and Surplus adds none.** By the criterion
fixed in advance (bootstrap interval excluding zero *and* permutation p < 0.05) there is no
evidence of incremental information.

Two things that look like signals and are not:
- ΔR²_within for M3 − M1 is positive with an interval excluding zero (+0.06 [0.03, 0.11]).
  Both within-record R² values are negative: this is one model being less wrong than another,
  not skill.
- Within a record, the correlation between prediction and target averages 0.03–0.05.

Secondary targets: H1 (incoming height) is predicted with R² = 0.44–0.51 and H2 with
0.11–0.26, entirely between records (within-record R² ≈ −0.3 to −1.3): louder runs have
bigger waves.

*Exploratory analyses, reported for completeness, none meeting the criterion:*
- **Windows re-centred on the W2 crest** (the burst sits at the edge of the planned window).
  Ridge M3 reaches R² = 0.17 [−0.15, 0.43] for height-based severity, ΔR² = +0.18
  [−0.07, +0.37], permutation p = 0.004. The forest shows ΔR² = −0.03; energy-based severity
  shows −0.05; within-record R² is −0.24. One of four estimator × target cells, post hoc,
  interval including zero.
- **Absolute energy loss ΔE.** Forest M2 (Surplus only) R² = 0.26 [0.05, 0.52] and
  M3 − M1 = +0.13 [0.01, 0.25] with the planned windows; +0.06 [−0.07, 0.18] with re-centred
  windows; ridge +0.08 [−0.03, 0.18]. Not robust to window or estimator, target added after
  the plan.

**[interpretive]** Why nothing predicts severity. (i) Per-wave severity from two 19 Hz probes
is noisy. (ii) Between runs, fractional loss is not ordered like acoustic intensity (§1).
(iii) Twelve runs give eleven training conditions. Any of these would defeat a real
relationship of moderate size. The result is "no detectable information with this design",
which is weaker than "no information".

**Record level (n = 12, descriptive).** Single-feature leave-one-out R² for record severity:
α_coarse 0.36, α_fine 0.30, spectral centroid 0.27, S/RMS 0.26, ρ 0.21, RMS 0.14, Surplus per
second −0.12. Surplus-shape features sit in the same range as the spectral centroid they are
largely predictable from. Twelve points cannot separate them.

## 8. Slow and fast structures *(planned)*

Slow target x_t: H2 or severity of wave t. Observation y_t: the out-of-record acoustic estimate.

**[empirical] The random-walk-plus-noise model does not describe these data.**

| Assumption | Requires | Found (H2 / severity) |
|---|---|---|
| world has uncorrelated steps | lag-1 autocorrelation of Δx = 0 | −0.38 / −0.35 (white noise about a level gives −0.5) |
| noise is white | 0 | 0.26–0.39 / 0.41–0.43 |
| noise independent of the world | 0 | −0.68 to −0.85 / −0.89 to −0.91 |
| noise has zero mean | no run-level bias | bias s.d. 1.6–2.2 × the within-run noise s.d. |

The acoustic "observation" is nearly constant within a run, so its error is the negative of
the target's own fluctuation plus a run-level offset.

**[empirical] Tracking** (fig. 9). Supervised Q and R from training records give
K* = 0.58–0.62. Tracking error at K* is 5.2–6.8 (H2) and 2.8–3.7 (severity) times the variance of the
target itself, and no gain does better than 4.7 and 2.7 times: the tracker is worse than
guessing the run mean, at every K. Adding Surplus features to the observation raised the
error (H2: 1.50 → 1.94 × 10⁻⁴ m²). The equanimity relation (step variance of tracker = step
variance of world at K*) fails: the tracker's steps have 4–30 % of the world's step variance
at K*. A maximum-likelihood local-level fit to the acoustic stream alone gives K* = 0.004–0.14,
i.e. "ignore the observations". AR(1) and expanding-mean filters are no better.

**[empirical] Prospective prediction** (fig. 8a,b; horizons 0–5 waves, features of the last
completed acoustic event only). The target's own last three values give pooled R² = 0.72–0.84
at one wave ahead (this is knowing which run one is in) and within-record R² = 0.20 (height)
and 0.39 (energy). Adding conventional acoustics changes within-record R² by +0.005
[−0.04, +0.03] at one wave ahead; adding Surplus on top, −0.015 [−0.05, +0.01]. Pooled R²
falls when acoustics are added (by 0.02 to 0.24). Of 108 contrasts (3 targets × 6 horizons ×
3 feature additions × 2 metrics), 41 intervals exclude zero: 40 of them say the acoustic
features made prediction *worse*, and one is positive (Surplus, severity, horizon 5,
within-record, +0.09 [0.01, 0.13], with pooled R² falling by 0.17 in the same cell).

**[empirical] Transfer entropy** (linear-Gaussian, two lags of the target, one of the
acoustic feature, within-record centred, 999 circular-shift surrogates; fig. 8c). 3 of 48
tests have p < 0.05 (2.4 expected by chance): RMS → H2 (0.006 nats, p = 0.03), Surplus rate →
H2 (0.010 nats, p = 0.01), centroid → H1 (p = 0.04). None for severity (smallest p = 0.065).
Not distinguishable from chance. No causal statement is made.

**Conclusion [empirical]:** in these records the fastest acoustic signals carry no detectable
predictive information about the slower wave quantities beyond those quantities' own history.

## 9. Recursive echo *(planned)*

Figure 10. **[proved]** Echo fraction a is pathwise identical to gain K(1 − a).
**[computed]** Simulation (4 × 10⁵ steps, Q/R = 0.1, 1, 10, 100, a from 0 to 0.99): maximum
pathwise difference 8 × 10⁻¹²; error within 4.1 % of E(K_eff) everywhere; with the gain
compensated up to K ≤ 1 the optimum is held exactly for a ≤ a* = 1 − K* (0.730, 0.382, 0.084,
0.010) and lost beyond it, by a factor 1.84 at a = 0.7 and 7.0 at a = 0.9 for Q = R, as the
manuscript states. With an uncompensated gain the tracker's travel falls as
√(V(K_eff)/Q): the tracker stops walking while the world keeps walking.

**[empirical] Real acoustic-derived stream.** Echo from 0 to 0.99 changes the tracking error
by less than 4 % (H2) and 11 % (severity), where the scalar model predicts factors of 80–130.
Responsiveness (regression of the tracker's steps on the world's concurrent steps) is −0.06
to +0.02 at zero echo: there is no responsiveness to lose. The tracker's travel does fall
smoothly with echo (0.52 → 0.01 of the world's), as algebra requires, but it tracks the
gain, not any loss of contact with the world; across echo levels travel ratio and
responsiveness correlate at −0.41.

**[interpretive]** Travel (Surplus) of an estimate is a valid diagnostic of effective gain: an
estimator that walks much less than its inputs is being fed its own past. It diagnoses loss
of responsiveness only when there was responsiveness, which requires observations that carry
information. Here they do not, so Lemma 11 is confirmed as mathematics and is inapplicable to
this stream. Nothing in this section is a statement about the ocean; the echo was applied by
us to a numerical tracker.

## 10. Laboratory versus field *(planned, with deviation 5)*

Figure 11. **[computed]** At a matched 8 kHz rate and 500 Hz high-pass, retention curves of
field and laboratory records have the same form (τ⁻¹ beyond a few samples).

**[empirical]** Field events are 1 s windows centred on each of 15,014 wave crests in 25
records. Independent targets come from the wave gauge: individual wave height and steepness.
There is no field breaking severity. Gain-invariant features, leave-one-record-out:
steepness R² = 0.0003 (M1) and 0.003 (M3), Δ = +0.002 [0.000, 0.004]; height R² = 0.13 (M1)
and 0.16 (M3), Δ = +0.03 [0.02, 0.04], within-record R² negative. When gain-dependent
conventional features are allowed, the increment for height is +0.001 [−0.003, +0.004].
Leave-one-block-out (7 time blocks) agrees. **Acoustics in a 1 s window say almost nothing
about the wave passing overhead, and Surplus adds nothing that level-dependent features do
not already carry.** (A first run with period-long windows gave R² up to 0.40; that was the
window length leaking the period into the features. See DEVIATIONS.md.)

**[empirical]** A laboratory-trained severity model (gain-invariant, 8 kHz) has laboratory
cross-validated R² = 0.15–0.18 pooled and −0.21 within record. Applied to the field, 39–40 %
of field events lie more than 4 s.d. outside the laboratory feature range, and predicted
severity is unrelated to field wave steepness (Spearman 0.02–0.04). Nothing generalises,
because there was nothing to generalise.

## 11. Is Surplus additional, a reformulation, or redundant? *(Section 12 of the brief)*

| Question | Answer |
|---|---|
| Total variation | For oscillating signals S = TV to 10⁻⁴. **Reformulation.** |
| Structure functions, Hurst, Higuchi, variation estimators, realised power variation | η(τ) is the normalised first-order structure function; α = 1 − ζ₁ = D_H − 1. **Redundant** with these. |
| Wavelet scaling | First-order wavelet-coefficient scaling measures the same exponent with better control of trends and aliasing. Not computed beyond the wavelet features in M4. |
| Intermittency / turbulence | The non-spectral content of Surplus is ρ = E\|Δ\|/(√(2/π)σ_Δ), a flatness-type statistic. **Reformulation.** |
| Multiscale entropy | Different object (pattern regularity after block averaging). Not computed. |
| Path signatures / rough paths | In 1-D the signature is blind to retracing; Surplus is exactly the length it discards. **Complementary by construction**, and the cleanest characterisation of what Surplus is. |
| Thermodynamic length, dissipation | Formal resemblance only. **No identification is supported.** |
| Nonlinear time-series analysis | Surplus rejects linear-Gaussian surrogates here, as do kurtosis and burst fraction, more strongly. |
| The exact ledgers (block loss; per-step cancellation 2 min(EΔ⁺, EΔ⁻)) | Elementary but tidy and, as far as we found, not standard in this form. **Modest interpretive value**: they localise *where* in time or scale travel is lost. |

**Verdict.** As a feature of these acoustic signals Surplus is an interpretable
reformulation of total variation, and its multiscale profile is redundant with first-order
structure-function scaling. Its strengths in the manuscript's original setting — integer
traces on a discrete ruler, shared endpoints, a finite set of walkable routes — are absent
from a noisy, oversampled, zero-mean pressure record.

## 12. What would change this conclusion

- More conditions. Twelve runs cannot resolve a moderate effect; several dozen runs with
  varied steepness would.
- A cleaner target. Breaking severity separated from obstacle reflection (e.g. a
  reflection-corrected energy budget, or video of the breaker).
- Signals where trajectories are comparable. Surplus-under-averaging needs ensembles with a
  shared physical start and end (e.g. the wave *profile* through breaking, or bubble-plume
  void fraction), not incoherent sound.
- The original paper's definitions, to repeat §6 properly.

## 13. Scope

Nothing here bears on consciousness, language, communicative intention or planetary
intelligence, and no such inference is drawn. Surplus is not entropy production,
thermodynamic dissipation or "historical information" in general; in this study it was a
path-length statistic of a pressure record, and it behaved as one.

## Figures

1. `fig01_raw_acoustic_and_wave_records` — raw and high-passed hydrophone with W1, W2.
2. `fig02_individual_acoustic_trajectories` — three wave events and their largest pulses.
3. `fig03_surplus_retention_across_timescales`
4. `fig04_ensemble_cancellation`
5. `fig05_original_versus_surrogates`
6. `fig06_surplus_versus_breaking_severity`
7. `fig07_incremental_predictive_performance`
8. `fig08_fast_to_slow_predictive_information`
9. `fig09_tracking_gain_and_error`
10. `fig10_echo_fraction_and_tracking_degradation`
11. `fig11_laboratory_versus_field`
