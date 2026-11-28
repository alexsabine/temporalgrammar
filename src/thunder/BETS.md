# Bets for the thunderstorm, written before the model was run

Written before `model.js` existed. Each bet has a threshold. The test script is `test_thunder.js`; every output is kept in this folder, failures included. No setting below may be changed to pass a bet without the earlier failure being recorded in the log at the end.

All times are model seconds unless stated. Seeds 11, 22, 33, 44, 55. Runs last 3,600 s unless stated.

## The model, fixed in advance

**Charge and field.** One storm cell, a dipole: main negative charge −Q at 6 km, upper positive +Q at 9 km. Flashes start between them at 7.5 km, where the field of the two point charges is E = kQ with k = 2/(4πε₀ (1.5 km)²) = 7,989 V m⁻¹ C⁻¹. The ground and its image charges are left out of this field.

**Charging.** Non-inductive charging by graupel–ice collisions (Takahashi 1978; Saunders 1991). The current rises with the updraft w: I = I_ref (w/w_ref)², I_ref = 0.8 A at w_ref = 10 m s⁻¹. The square is a declared guess: collisions scale with both the ice flux (∝ w) and the amount of graupel (taken ∝ w). Leakage and screening: dQ/dt = I − Q/τ_r, τ_r = 300 s.

**Turbulence.** w = w̄ + η with η an Ornstein–Uhlenbeck process: correlation time 40 s, stationary standard deviation ν = 2.5 m s⁻¹; w is held at 0 or above. This is the "optional stochastic extension" of Phoenix `CORE/MATHEMATICS.md` §IV, a continuous correlated force, not white noise in the state. Default w̄ = 10 m s⁻¹.

**Breakdown.** Runaway breakdown field E_rb = 2.84 × 10⁵ V m⁻¹ × (air density ratio), Dwyer (2003). At 7.5 km the density ratio is 0.455 (US Standard Atmosphere 1976), so E_rb = 129.2 kV m⁻¹. Local fields round hydrometeors vary, so the share of the initiation volume above threshold is p(E) = Φ((E − E_rb)/σ_E), σ_E = 0.08 E_rb. A flash starts as a Poisson event with hazard h = h_s p(E), seed rate h_s = 1 s⁻¹ (energetic seed electrons; a declared guess).

**Flash.** In cloud with probability 0.7, to ground with probability 0.3. Each flash removes a fraction f = 0.45 of Q. A flash to ground has 1 + G strokes, G geometric with continuation probability 0.7 (mean 3.33, capped at 15). Interstroke intervals are lognormal, geometric mean 60 ms, log-sd 0.8 (Rakov & Uman 2003).

**Leader.** Dielectric breakdown model (Niemeyer, Pietronero & Wiesmann 1984) on a 100 × 100 grid of 50 m cells in a vertical plane: channel at potential 0, ground at 1, sides insulating, Laplace solved by SOR to a tolerance of 10⁻⁴ after every step. The next channel cell is chosen among neighbours with probability ∝ φ^η, η = 2 on the page. Each step is 50 m and takes 250 µs; branch tips step at the same time, so a cell's time is its depth along the channel from the start × 250 µs (the model grows one cell at a time, but that order is bookkeeping, not time). The leader starts in cloud 5 km above the ground; when the tip is within 3 cells (150 m) of the ground it connects.

**Thunder.** Speed of sound c = 331.3 √(1 + T/273.15) m s⁻¹ with T = 15 °C (340.3 m s⁻¹). Every channel segment sends a pulse that arrives after its own distance over c.

**CRR carrier (Phoenix §I, R1, declared here).** The Bernoulli family p(E) above. Fisher–Rao coordinate θ = 2 arcsin √p, θ ∈ [0, π], diameter π, so Ω = 1/π (the Z₂ case of the README). Resolution σ = 0.05 Fisher radians, fixed before any run and not to be changed. An occasion runs from one flash to the next. On it:
C_n = (1/σ) ∫ |dθ| (arc, steps back included), C*_n = |θ_end − θ_start|/σ (the chord), S_n = C_n − C*_n (surplus), B_n = ∫ max(−dθ, 0) (arc travelled backwards). Half-turn fraction h_n = |θ_end − θ_start|/π.

---

## Physics bets

**B1. Flashes start near the runaway field.** Default storm, five seeds. Pass if at least 99% of flashes start with E between E_rb and 1.35 E_rb. (Balloon soundings find peak in-cloud fields near the runaway threshold: Marshall, McCarthy & Rust 1995.)

**B2. Flash rate rises with the updraft.** w̄ = 6, 8, 10, 12, 14 m s⁻¹, five seeds each. Pass if the mean rate rises at every step, and the default (10) gives 2 to 12 flashes a minute (ordinary storms). The power-law exponent of rate on w̄ is reported. Price & Rind (1992) found about 4.5 across storms of different sizes. My guess, before running: about 2 to 3, because the charging law here is w² and only one cell is modelled.

**B3. The leader is a fractal.** (a) Check of the method: η = 1, point seed at the centre of a 101 × 101 grid with a circular boundary at potential 1, grown to 1,200 cells, three seeds. Pass if the box-counting dimension averages 1.60 to 1.85 (Niemeyer et al. 1984 found about 1.7). (b) The page's settings (η = 2, plane to ground), 20 channels. Pass if the mean dimension is 1.10 to 1.60. (Photographs of lightning give roughly 1.1 to 1.5; cited from memory; check.)

**B4. The leader's downward speed.** Over 20 channels to ground, height descended divided by time taken. Pass if the mean lies in 1 × 10⁵ to 3 × 10⁵ m s⁻¹ (stepped leaders, Rakov & Uman 2003). This is not automatic: the channel wanders, so vertical progress is slower than the step rate.

**B5. Strokes (consistency).** 2,000 flashes to ground. Pass if the mean number of strokes is 3.0 to 3.7 and the geometric mean interstroke interval is 50 to 70 ms. This only checks the code against its own settings.

**B6. Thunder timing (consistency).** For 20 flashes to ground at the default distance of 9 km, the first arrival equals the nearest segment's distance over c to within 2 ms, the rumble lasts (farthest − nearest)/c to within 2 ms, and the first arrival lies between 25.0 and 28.5 s.

## CRR bets, from Phoenix `CORE/MATHEMATICS.md`

For each, the Phoenix question: *what ordinary model would produce the same result with no CRR ontology at all?*

**C1. Surplus is twice the backward arc (R3).** Every completed occasion, five seeds, default storm. Pass if |S_n − 2B_n/σ| < 10⁻⁹ max(1, S_n) on every occasion. Rival: none needed. This is path-length arithmetic (S1). It checks the code and the identity.

**C2. Surplus needs a fluctuating force (Errata 1).** With turbulence off (ν = 0) the charging is a one-dimensional autonomous flow, so θ only rises between flashes. Pass if S_n < 10⁻¹² on every occasion, five seeds. With turbulence on (ν = 2.5), report the share of occasions with S_n > 0 and the mean S_n. My guess: under 20% of occasions, because leakage (τ_r = 300 s) is slow and the field falls only when the updraft nearly stops. Rival: any first-order charging model with noise. Grade S1.

**C3. The cut comes at the opposite state (README: C*Ω = 1).** CRR's cut is the first arrival at the opposite state, here θ = π: the whole initiation volume above threshold. The flash in the model is the physics (the Poisson hazard), not a CRR rule. Pass if the median half-turn fraction h_n at the flash is at least 0.95 in the default storm, five seeds. Also reported for w̄ = 6 to 14. My guess: it fails in the default storm (median around 0.6 to 0.8), because a seed electron usually arrives before the whole volume is above threshold, and h_n climbs towards 1 only in strong storms where the field rises fast. Rival: the hazard model itself. Even a pass would grade REDUCES (S2): the timing comes from h_s and the charging rate, not from geometry.

**C4. Salience improves regeneration (README: w_j = q^(n−j) e^(S_j Ω); "a proposal still to be tested").** Content of a completed occasion Φ_j = its duration T_j. Forecast T_(n+1) from occasions 0..n with the weighted mean, q = 0.5 (declared; there is no universal q), salience e^(S_j Ω) with S_j counted in half-turns (S_j σ/π). Rivals: (A) the same with no salience, (B) the last interval, (C) the mean of all past intervals. Default storm, five seeds, forecasts from occasion 5 on. Pass if the salience forecast's mean squared error is at most 0.95 × that of rival A in at least 4 of 5 seeds. My guess: it fails; salience and the next interval are linked only through the slow updraft, which the interval itself already carries. Rivals B and C reported beside it.

**C5. The thermodynamic-length bound (R6).** With ζ = 1 (declared), Q_n = ∫ (dθ/dt)² dt. Pass if Q_n T_n ≥ (σ C_n)² on every occasion, five seeds, with relative slack ≥ −10⁻⁹. This is the Cauchy–Schwarz inequality (S1); it checks the bookkeeping and nothing about storms.

---

# Log

(Results are added below this line as runs are made. Earlier outputs are kept as `test_output_v1.txt`, `v2`, …)

**v1, final (`test_output_v1.txt`, copied to `test_output.txt`).** No setting was changed after this run. Seven of eleven passed as written: B2, B4, B5, B6, C1, C2, C5 pass; **B1, B3, C3, C4 fail.**

- **B1 FAIL** (53% in band, needed 99%). The median flash starts at E = 1.00 E_rb, so about half start below it; the lowest at 0.72 E_rb, the highest at 1.72 E_rb. The bet does not fit the model I wrote: with a hazard spread round E_rb by the hydrometeor term (σ_E = 8%), roughly half the flashes must start below E_rb. I should have bet on the median. Left as it is.
- **B2 PASS.** 2.5, 4.1, 6.3, 8.9, 11.9 flashes a minute for w̄ = 6 to 14. Exponent 1.86, a little under my guess of 2 to 3 and far under Price & Rind's 4.5. Not tuned.
- **B3 FAIL.** (a) The radial η = 1 check gave box dimension 1.29 (bet 1.60 to 1.85). Diagnosis after the run (`diag` scripts in the scratchpad, not part of the model): on a radius-50 grid the cluster reaches the edge after 480 to 770 cells, so the bet's 1,200 cells was never reachable, and box counting at sizes 1 to 16 saturates at that size. The mass–radius dimension of the same clusters is 1.42 to 1.58. A solver tolerance 100 times tighter (10⁻⁶) changes nothing (1.41 to 1.58), so it is not a solver fault. Lattice size and the eight-neighbour rule are the likely causes; not chased further. (b) The page's leaders: 1.16 (pass, at the low end, like photographed lightning).
- **B4 PASS.** 1.75 × 10⁵ m s⁻¹ downward; 29 ms from cloud to ground.
- **B5, B6 PASS** (consistency). Thunder from 9 km begins after about 26.5 s and rolls for about 3.7 s.
- **C1 PASS.** Worst error 9 × 10⁻¹⁵ over 1,883 occasions.
- **C2 PASS.** With ν = 0 every surplus is zero (the occasions still vary, CV 0.20, because the seed electrons arrive at random). With ν = 2.5 surplus is almost never positive: 0 to 0.8% of occasions, against my guess of under 20%. The field falls between flashes only when the updraft nearly stops. **So in this storm the surplus S, on which CRR's salience rests, is nearly always zero.**
- **C3 FAIL**, as guessed. Median half-turn fraction 0.49 to 0.55 in the default storm; 0.38 at w̄ = 6 rising to 0.66 at w̄ = 14. A flash comes, typically, when about half of the volume is above threshold, not at the opposite state. The cut at C*Ω = 1 is not where this storm's flashes fall; stronger storms come closer.
- **C4 FAIL**, as guessed. The salience forecast equals the no-salience forecast to four figures (ratio 0.9988 to 1.0000), because S is almost always zero (C2). The age-weighted mean itself (q = 0.5) beats the last interval and the all-past mean in every seed.
- **C5 PASS** (smallest slack 0.6%).

Speed: one leader takes about 2 s to grow here, so the page grows its leaders in a background worker with the same code and settings.

**After v1: the page.** Only the drawing, the sound and the controls were worked on after the run. The model's settings are the ones in this file and in `test_output_v1.txt`. The page grows its leaders with `growLeader` at these settings, in a worker. The flicker inside the cloud during an in-cloud flash, and the brightness envelope that keeps the picture from strobing, are drawing choices. They are not part of the model and were not tested. The live dial ("Show the count") shows the half-turn at each flash as it is measured in the run; in the screenshots it read a median of 0.45, in line with C3.
