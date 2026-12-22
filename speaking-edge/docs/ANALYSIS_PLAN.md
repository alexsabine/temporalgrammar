# Analysis plan — The Speaking Edge

**Dated 2026-12-22 (UTC). Written and committed before any Surplus statistic was computed
on the recordings and before any relationship between an acoustic feature and a physical
target was inspected.** Anything not listed here that appears in the report is labelled
*exploratory* there.

## 0. What had already been seen when this plan was frozen

Honest disclosure of data exposure at the time of writing:

- File listings, formats, lengths, per-record mean / s.d. / min / max of every laboratory
  hydrophone and wave-probe record, the dominant wave frequency of W1 and W2.
- One diagnostic figure of records 01, 03, 07: the raw hydrophone trace, its Welch
  spectrum, the 500 Hz high-passed trace overlaid on W1 and W2 for 20 s.
- The cross-correlation of W1 with W2 (carrier and Hilbert envelope) for all 12 records,
  used only to estimate the probe-to-probe propagation delay.
- The first samples of one Lake George wave file and the header of one hydrophone file.

Not seen: any Surplus, total-variation, retention, spectral-feature or surrogate value of
any recording; any per-wave height; any breaking-severity value; any plot or correlation
of an acoustic quantity against a wave quantity.

## 1. Data facts that constrain the design

- Laboratory: 12 records (H_01..H_12 with W1, W2), each about 60 s, quasi-monochromatic
  waves of 0.81–1.02 Hz, so about 50–60 waves per record. **There are only 12 independent
  experimental records.** Record-level inference therefore has n = 12; wave-level inference
  has about 650 waves but they are clustered in 12 records and must never be split across
  train and test.
- Field (Lake George): 26 records of about 20 min (one of 40 min); one wave probe, no
  before/after pair, so **no independent breaking-severity measurement exists in the field
  data**.
- The exact manuscript title given in the brief ("Does the Eagle Know What Is in the
  Pit?") is not in the working directory. The framework is taken from
  `eagle-mole-mathematics/MATHEMATICS.md` (Lemmas 1–11, Corollaries 1–2, computed results)
  and `mole_becomes_eagle.tex` (Appendix A), which contain the definitions and lemmas the
  brief cites. The mapping used is recorded in `docs/MATHEMATICS.md`.

## 2. Fixed definitions

- Trajectory p[0..N]; C = Σ|Δp|, C* = |p[N] − p[0]|, S = C − C*, U, D as in the brief.
- Signal conditions: (R) raw, linearly detrended; (F) detrended then zero-phase 4th-order
  Butterworth high-pass at 500 Hz (**principal condition**, following Zou et al. 2022);
  (E) Hilbert envelope of F, low-passed at 50 Hz (for cancellation analyses only).
  Filters are applied to the whole record before windowing; the first and last 0.5 s of
  each record are discarded.
- **Propagation delay** τ_i between W1 and W2 for record i: the positive lag in (0, T]
  maximising the cross-correlation of the Fourier-upsampled probe records (fixed from the
  probe data before this plan; consistency with deep-water phase speed gives a probe
  spacing of about 1.5 m for all three wave frequencies).
- **Wave k** of record i: successive zero up-crossings of W1 (upsampled ×20). H1_k = crest
  minus following trough. Matched W2 wave: the W2 up-crossing nearest (up-crossing + τ_i).
  Waves without a match within 0.3 T, and waves within 1.5 s of record ends, are dropped.
- **Independent physical targets** (from probes only): H1, H2, ΔH = H1 − H2, wave period
  T_k, energy loss ΔE ∝ H1² − H2², and **breaking severity s = 1 − (H2/H1)²** (fractional
  energy loss; **primary target**). If the original publication defines severity
  differently (e.g. fractional height loss), that definition is computed as a secondary
  target and reported alongside. Record-level versions use the variance of W1 and W2.
- **Acoustic event** for wave k: the hydrophone samples in [c_k, c_k + T_i), where c_k is
  the W1 crest time and T_i the record's mean period (fixed length per record). This
  covers the crest's transit from W1 to W2 (τ_i < T_i). Events do not overlap.

## 3. Planned analyses

P1. Identity tests (exact, to floating-point tolerance) on every record and event:
    S = 2 min(U, D); S_P ≤ S; monotonicity under nested dyadic partitions; block-loss
    identity; J(t) identity; Σ J = L_sync; Lemma 5 with shared endpoints; the explicit
    endpoint correction otherwise.
P2. Retention curves η(τ) on dyadic lags from 1 sample to ≥ one wave period, for R and F;
    separately with anti-aliased decimation. Scaling exponent α by least squares on
    log η vs log τ over a range chosen from the synthetic Gaussian benchmark and the
    filter band (stated in the report with the reason), never tuned on the target.
    Comparison with sinusoid, white/coloured Gaussian, random walk, intermittent bursts.
P3. Ensemble cancellation for five alignments: random; W1 crest; acoustic burst onset;
    grouped by condition (record) and by H1 tertile; grouped by severity tertile.
    Within/between-group decomposition. Finite-ensemble baseline: independent Gaussian
    events give C(mean)/E[C] ≈ n^(-1/2); survival is judged against that, not against 0.
P4. Surrogates (shuffle, phase-randomised, IAAFT, block-shuffled), 199 per event for a
    pre-specified random sample of 5 events per record (seeded) plus one 2 s window per
    record. Statistics: S (and circular TV), η at fixed lags, α, burst fraction, envelope
    kurtosis. Two-sided rank p-values.
P5. Reproduction of Zou et al. (2022) as far as the data allow: threshold pulse
    detection, pulse frequency, Minnaert radius, radius vs severity.
P6. **Primary test.** Predict wave-level severity s (and secondary targets) from acoustic
    event features of condition F, leave-one-record-out. Models 1–5 as in the brief.
    Estimators: ridge (inner grouped CV for the penalty) as the primary estimator;
    random forest (fixed hyper-parameters) as the nonlinear check. Metrics: MAE, RMSE,
    out-of-sample R² (pooled, against the training-fold mean), and **within-record R²**
    (predictions and targets centred per record), because record identity confounds wave
    condition with severity. **Primary contrast: Model 3 minus Model 1** in pooled
    out-of-sample R² and RMSE; uncertainty by bootstrap over records (2000 resamples);
    significance by permuting the Surplus feature block across waves within record
    (499 permutations, refit each time) and, separately, across whole records.
    Record-level (n = 12) analyses are reported descriptively with the explicit warning
    that n = 12 cannot support generalisation claims.
    A positive finding is declared only if the M3−M1 bootstrap interval excludes zero
    **and** the within-record permutation p < 0.05. Anything less is reported as no
    evidence of incremental information.
P7. Gaussian control: observed C/T against sqrt(2/π)·sqrt(spectral second moment)
    (discrete-time form); the ratio is carried as a feature and discussed as the only
    channel through which S can differ from spectral information.
P8. Tracking: slow target x_t = H2 of wave t (and s_t); y_t = out-of-fold acoustic
    estimate. Q, R by maximum likelihood local-level fit on training records;
    residual diagnostics; comparison with AR(1), AR(2), and a local-level + AR model.
    Nowcast vs forecast at horizons 1–5 waves using only acoustics available before the
    forecast time; incremental value over the target's own history; Gaussian (linear)
    transfer entropy with within-record circular-shift surrogates.
P9. Echo: synthetic verification of K_eff = K(1 − a) and a* = 1 − K*; then the same
    intervention applied to the real acoustic-derived observation stream. Surplus/travel
    of the estimate as a diagnostic of lost responsiveness.
P10. Field: data quality; retention curves at a matched 8 kHz rate and band; only
    gain-invariant features compared; within-field grouped prediction of wave-record
    targets (segment significant height and steepness), incremental value of Surplus.
    No field breaking-severity claim will be made.

## 4. Random seeds

Master seed 20261222; every script derives its generators from it with a fixed
script-specific offset recorded in the script header and in `results/run_log.json`.

## 5. Interpretation rules fixed in advance

- A surrogate difference shows sensitivity to temporal organisation, not physical
  information.
- Unnormalised Surplus is never compared across sampling rates or gains.
- α is a descriptive exponent over a stated range, not a physical constant.
- Negative and null results are reported with the same prominence as positive ones.
