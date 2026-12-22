# Mathematics: what is inherited, what is new here, and what was checked

## 0. Source and labelling

The brief cites *Does the Eagle Know What Is in the Pit?* with Definition D1, Lemmas A1–A11,
Corollaries 1–3, Result R3 and Sections 7.5 and 8. **No file with that title is in the working
directory.** The mathematics was taken from the two files that are:
`eagle-mole-mathematics/MATHEMATICS.md` (Lemmas 1–11, Corollaries 1–2, computed results) and
`mole-becomes-eagle/…/mole_becomes_eagle.tex` (Appendix A). The correspondence assumed is:

| Brief | Found in the repository | Content |
|---|---|---|
| D1 | "Trace, travel, Surplus" | C = Σ\|Δt\|, C* = \|t_L − t_0\|, S = C − C*, U = Σ max(0, Δt) |
| A2 | Lemma 2 | S = 2U when the trace ends no higher than it starts |
| A5 | Lemma 5 | E[S] − S(mean) = Σ_k (E\|Δ_k\| − \|EΔ_k\|) ≥ 0 for shared endpoints |
| Cor. 1 | Corollary 1 | the k-th term is 2 min(EΔ⁺, EΔ⁻) |
| R3 | "A spread of moments is not a record of routes" | marginals per step do not fix route statistics |
| A8–A9 | Lemmas 8–9 | K*, E(K), V(K) = Q only at K* |
| A10 | Lemma 10 | K* = 2/(1 + √(1 + 4R/Q)) |
| A11 | Lemma 11 | echo a ⇒ effective gain K(1 − a); a* = 1 − K* |
| Cor. 3, §7.5, §8, "committee decomposition" | **not found** | see §4 below for the decomposition used |

Everything in §1–§5 below that is marked **(new here)** is an elementary extension written for
this study. It is proved below and tested numerically; it is not claimed by the manuscript.

## 1. Surplus of a sampled trajectory

For p[0..N] with increments d_i = p[i+1] − p[i]: U = Σ d_i⁺, D = Σ d_i⁻, C = U + D,
p[N] − p[0] = U − D, C* = |U − D|.

**Proposition 1 (new here; removes the endpoint condition of Lemma 2).** S = 2 min(U, D).
*Proof.* S = U + D − |U − D| = 2 min(U, D). ∎
If p[N] ≤ p[0] then U ≤ D and S = 2U, which is Lemma 2.

*Consequence used throughout.* For a zero-mean oscillating signal over many cycles,
C* ≪ C, so S/C → 1 and **S is, to within an endpoint term, the total variation**. In all 12
records S/C > 0.9998. Surplus normalised by total variation therefore carries no information
in this setting; the informative quantities are C itself and how it changes with scale.

## 2. Surplus under coarser observation **(new here)**

Let P = {0 = i_0 < … < i_J = N}. C_P = Σ_j |p[i_{j+1}] − p[i_j]|, S_P = C_P − C*.

**Proposition 2.** S_P ≤ S, and if P′ ⊂ P (coarser) then S_{P′} ≤ S_P.
*Proof.* Each chord satisfies |p[b] − p[a]| ≤ Σ_{a≤i<b} |d_i| (triangle inequality); sum over
blocks. For nested partitions apply the same to the chords of P inside each block of P′. ∎

**Proposition 3 (block loss).** For the block [a, b], L_block = C_block − |p[b] − p[a]|
= 2 min(U_block, D_block), and L(P) = S − S_P = Σ_blocks L_block.
*Proof.* Proposition 1 applied to the block; C* cancels in S − S_P = C − C_P. ∎

So **the loss under coarse observation is exactly the sum of the Surpluses of the unobserved
pieces**: the retention curve is a scale-by-scale ledger of within-block reversals.
η(P) = S_P / S (undefined, returned as NaN, when S = 0).

These identities hold for *subsampling* (a partition of the same trajectory). They do **not**
hold after low-pass filtering and decimation, which produces a different trajectory whose
travel can even exceed that of the subsampled one; that analysis is reported separately and
no identity is asserted for it.

## 3. What the retention curve is, in established terms

For dyadic lag k the nested-partition travel is C_k = Σ_j |p[(j+1)k] − p[jk]| = (N/k)·S₁(k) up
to the last short block, where S₁(k) = mean |p[i+k] − p[i]| is the **first-order structure
function** (non-overlapping estimate). Hence, when C* is negligible,

  η(k) ≈ S₁(k) / (k·S₁(1)).

* **Structure functions / Hurst.** If S₁(k) ∝ k^ζ₁ then η ∝ k^(−α) with **α = 1 − ζ₁**
  (α = 1 − H for a self-affine signal; α = 1 for white noise, ½ for a random walk, 0 for a
  smooth monotone ramp).
* **Higuchi (1988).** Higuchi's curve length is L(k) ∝ C_k / k averaged over the k offsets, and
  his fractal dimension is defined by L(k) ∝ k^(−D). So **α = D_Higuchi − 1**. The retention curve
  is the Higuchi curve multiplied by k, with one offset instead of the average over offsets,
  minus an endpoint term.
* **Variation estimators** (Gneiting, Ševčíková & Percival 2012): the power-1 variogram is S₁.
* **Realised power variation of order 1** (Barndorff-Nielsen & Shephard 2004) and its
  signature plot against sampling interval (Zhang, Mykland & Aït-Sahalia 2005).
* **Gaussian case (Rice).** For a stationary Gaussian process with autocovariance R,
  E|p(t+k) − p(t)| = √(2/π)·√(2(R(0) − R(k))), so
  η_G(k) = √((R(0) − R(k)) / (R(0) − R(1))) / k
  is fixed by the power spectrum. In discrete time E[C]/N = √(2/π)·σ_Δ with
  σ_Δ² = ∫ 4 sin²(πf/f_s) PSD(f) df, which tends to the brief's continuous form
  √(2/π)·√(∫(2πf)² PSD df) per unit time when the signal is well oversampled.
  **Therefore everything Surplus knows beyond the spectrum is contained in the ratio
  ρ(k) = E|Δ_k p| / (√(2/π)·σ_{Δ_k})**, which is 1 for Gaussian increments and < 1 for
  heavy-tailed (intermittent) ones. ρ is a rescaled flatness of the increments: an
  intermittency measure in the sense of the turbulence literature, not a new one.

Numerical confirmation (`results/exponent_relations.csv`): on spectrally synthesised fBm with
H = 0.2…0.8, α, D_Higuchi − 1 and 1 − ζ₁ agree to three decimals; on 130 real acoustic events
corr(α, D_Higuchi − 1) = 0.995, mean absolute difference 0.007.

## 4. Ensembles and cancellation

For trajectories p_r on a common grid with weights w_r: mean travel E[C], travel of the mean
C(E p) = Σ_t |E d_t|, L_sync = E[C] − C(E p), J(t) = E|d_t| − |E d_t|.

**Proposition 4.** J(t) = 2 min(E d_t⁺, E d_t⁻) ≥ 0 and Σ_t J(t) = L_sync. *(Corollary 1; the
travel form needs no endpoint condition.)*

**Proposition 5 (endpoint accounting; new here).**
E[S] − S(E p) = L_sync − (E[C*] − C*(E p)), and E[C*] − C*(E p) = E|p_r[N] − p_r[0]| −
|E(p_r[N] − p_r[0])| ≥ 0.
With shared endpoints the bracket is 0 and this is Lemma 5. Without them the right side can be
negative: **averaging can add Surplus**. Example: (0, 2, 2) and (0, 0, −2) are monotone
(S = 0 each); their mean (0, 1, 0) has S = 2. Travel, by contrast, is never added by
averaging. All acoustic windows have free endpoints, so the travel form is the one reported,
with the endpoint term given alongside (it is < 2 % of L_sync for every waveform ensemble here).

**Proposition 6 (within/between decomposition; new here, used for the brief's "committee
decomposition", which was not found in the manuscript files).** For groups g with weights w_g
and group means m_g,
L_total = Σ_g w_g (E_g[C] − C(m_g)) + (Σ_g w_g C(m_g) − C(m)) = L_within + L_between,
with both terms ≥ 0 (apply Proposition 4 inside groups and then to the group means).

**Finite-ensemble baseline.** If n trajectories have independent zero-mean Gaussian increments
at each step, E|mean increment| = E|increment| / √n, so C(E p)/E[C] ≈ n^(−1/2). Survival of
travel under averaging must be judged against n^(−1/2), not against zero, and group-wise
survival against random groups of the same size.

## 5. Tracker (Lemmas 8–11, inherited) and the conditions they need

x_t = x_{t−1} + w_t, y_t = x_t + v_t, Var w = Q, Var v = R, independent and white;
x̂_t = x̂_{t−1} + K(y_t − x̂_{t−1}). Then K* = 2/(1 + √(1 + 4R/Q)),
E(K) = ((1 − K)²Q + K²R)/(K(2 − K)), V(K) = K(Q + 2RK)/(2 − K), V(K*) = Q, and with echo
y′ = (1 − a)y + a x̂_{t−1} the tracker is pathwise identical to one with gain K(1 − a)
(checked to 8×10⁻¹² in simulation), so a* = 1 − K* for K ≤ 1.

Conditions that must hold for these formulas to describe data: (i) x has uncorrelated
increments; (ii) v is white; (iii) v is uncorrelated with x; (iv) v has zero mean.
§7 of the report shows all four fail for the acoustic-derived stream.

## 6. Numerical identity tests

`tests/test_identities.py` (28 tests, random, heavy-tailed, quantised, constant and
two-point inputs) and `scripts/03_identities.py` on all 12 records and 624 events in raw and
filtered form (1,272 trajectories):

| Identity | Worst relative error (÷ C) |
|---|---|
| S = 2 min(U, D) | 4.3 × 10⁻¹⁶ |
| S = 2U when p[N] ≤ p[0] | 4.3 × 10⁻¹⁶ |
| S_P ≤ S, 17–21 dyadic levels | never violated (max S_P − S = 0) |
| nested monotonicity | largest increase 1.9 × 10⁻¹⁷ (rounding) |
| block loss = 2 min(U_b, D_b) | 5.5 × 10⁻¹² |
| Σ block losses = L(P) | 8.3 × 10⁻¹² |
| J(t) = 2 min(·,·), Σ J = L_sync, Prop. 5 | asserted in `05_synchrony.py` for every ensemble |
