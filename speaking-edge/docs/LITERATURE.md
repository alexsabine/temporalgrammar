# Literature review

Bibliographic metadata of every DOI below was checked on 2026-12-22 against Crossref (the
arXiv DOI against DataCite): title, first authors, year and venue match. The relevance
statements are our reading of well-known works; full texts were **not** re-read for this
review except Manasseh et al. (2006). Zou et al. (2022) was read in abstract only.

## What is already known, by topic

**Total variation of Gaussian signals is a spectral quantity.** Rice (1944, 1945) gives
E|ẋ| and crossing rates from spectral moments; Cartwright & Longuet-Higgins (1956) and
Longuet-Higgins (1957) give the statistics of maxima of random wave records. Hence the
Gaussian value of Surplus per unit time is fixed by the spectrum (MATHEMATICS.md §3).

**Travel against sampling interval is the Higuchi curve and the first-order structure
function.** Higuchi (1988) defines curve length L(k) of the series subsampled at lag k and a
fractal dimension from its slope; Gneiting, Ševčíková & Percival (2012) treat the same
quantity as the power-1 variogram ("madogram") estimator of roughness; Katz (1988) uses path
length against extent. In turbulence, Kolmogorov (1941) and Frisch (1995) treat structure
functions S_p(ℓ) and their anomalous scaling as the signature of intermittency; Muzy, Bacry &
Arneodo (1991, 1993) give the wavelet multifractal formalism and document where
structure-function methods fail. Hurst (1951) and Peng et al. (1994, DFA) are the standard
long-memory exponents. **The retention exponent is α = D_Higuchi − 1 = 1 − ζ₁.**

**Variation statistics across sampling scales, with noise.** Barndorff-Nielsen & Shephard
(2004): realised power variation of order r (r = 1 is sampled total variation) and jump
detection; Andersen et al. (2003): realised volatility; Zhang, Mykland & Aït-Sahalia (2005):
at the finest sampling the statistic is dominated by observation noise, and comparing scales
separates noise from signal. This is the same warning that applies to Surplus at the native
sample interval (it is governed by the noise floor and quantisation).

**Multiscale entropy.** Costa, Goldberger & Peng (2002, 2005): sample entropy against
coarse-graining scale (block *averages*, not subsamples). Not computed here.

**Surrogates.** Theiler et al. (1992); Schreiber & Schmitz (1996, IAAFT); Schreiber & Schmitz
(2000, review, including end-effect and nonstationarity pitfalls).

**Directed information.** Granger (1969); Schreiber (2000, transfer entropy).

**Paths.** Lyons (1998) founds rough-path theory, with p-variation as the regularity scale
(p = 1 is total variation). Hambly & Lyons (2010): the signature determines a bounded-variation
path up to tree-like equivalence, i.e. it is blind to exact retracings. In one dimension every
path is tree-like equivalent to the straight segment between its endpoints, so the signature
keeps only the net change C* and **Surplus is precisely the length the signature discards**.
That is a clean statement of what Surplus is; it also shows that in 1-D "signature features"
of the raw path are trivial and practical signature methods must first embed the series
(time-augmentation, lead-lag), after which they see quadratic variation, not Surplus.
Chevyrev & Kormilitzin (2016) is an accessible primer.

**Thermodynamic length.** Weinhold (1975); Salamon & Berry (1983): dissipated availability is
bounded below by squared thermodynamic length over the number of steps; Crooks (2007): length
from Fisher information. The resemblance to Surplus (a path length compared with an endpoint
distance) is formal. Thermodynamic length lives on a statistical manifold with the Fisher
metric and bounds dissipation of a driven system; Surplus is the excess 1-D length of a
recorded pressure trace. **No identification of Surplus with dissipation or entropy production
is made or supported here.** The acoustic energy radiated by a breaker is a tiny fraction of
the wave energy lost (Loewen & Melville 1991), and neither is a path length.

**Counting reversals.** Rainflow counting (Rychlik 1987; Downing & Socie 1982; originally
Matsuishi & Endo 1968, no DOI) decomposes a load history into closed cycles. We did not test
a rainflow identity; we note only that U and D are the sums of all rises and falls, which
fatigue analysis has long tabulated.

**Total variation as a regulariser.** Rudin, Osher & Fatemi (1992): noise inflates TV.

**Bubble and breaking-wave acoustics.** Minnaert (1933): f₀ = (1/2πr)√(3γP/ρ). Leighton (1994).
Medwin & Beaky (1989): ringing bubbles explain the kHz ambient spectrum. Deane & Stokes
(2002): bubble size spectra and the Hinze scale. Lamarre & Melville (1991): air entrainment
takes a large share of breaking dissipation. Loewen & Melville (1991): radiated acoustic
energy correlates with dissipated wave energy. Manasseh et al. (2006): passive-acoustic
detection of breaking and severity from bubble pulses at Lake George and in a flume.
Zou et al. (2022): the source paper. Babanin (2011): monograph on breaking severity.

**Tracking.** Kalman (1960); Benavoli, Chisci & Farina (2009): the golden-section steady-state
gain at Q = R; Harvey (1989) and Durbin & Koopman (2012): the local-level model and its
signal-to-noise ratio. **Recursive training** as an analogy for echo: Shumailov et al. (2024).

## Verdict on novelty (Section 12 of the brief)

| Object | Status |
|---|---|
| Surplus S of a 1-D signal | Total variation minus net change. For oscillating signals it *is* total variation. Interpretable reformulation. |
| S = 2 min(U, D) | Elementary identity; convenient, not new mathematics. |
| Retention curve η(τ) | The Higuchi curve / first-order structure function / order-1 realised variation signature plot, normalised at the finest lag. Reformulation. |
| Exponent α | D_Higuchi − 1 = 1 − ζ₁. Redundant with those. |
| Block-loss ledger L(P) = Σ 2 min(U_b, D_b) | A tidy exact accounting we have not seen stated in this form; mathematically a corollary of the triangle inequality. Modest interpretive value. |
| Ensemble loss J(t) = 2 min(EΔ⁺, EΔ⁻) | Jensen gap of the absolute value, per time step. The exact per-step form is a clear way to localise cancellation; not a new inequality. |
| Information beyond the spectrum | Only the increment-shape ratio ρ(k), a flatness-type intermittency measure. |

## References (DOIs verified)

Andersen, Bollerslev, Diebold & Labys (2003) *Econometrica* 71:579. doi:10.1111/1468-0262.00418
Babanin (2011) *Breaking and Dissipation of Ocean Surface Waves*, CUP. doi:10.1017/CBO9780511736162
Barndorff-Nielsen & Shephard (2004) *J. Financial Econometrics* 2:1. doi:10.1093/jjfinec/nbh001
Benavoli, Chisci & Farina (2009) *Signal Processing* 89:1483. doi:10.1016/j.sigpro.2009.02.003
Cartwright & Longuet-Higgins (1956) *Proc. R. Soc. A* 237:212. doi:10.1098/rspa.1956.0173
Chevyrev & Kormilitzin (2016) arXiv:1603.03788. doi:10.48550/arXiv.1603.03788
Costa, Goldberger & Peng (2002) *PRL* 89:068102. doi:10.1103/PhysRevLett.89.068102
Costa, Goldberger & Peng (2005) *PRE* 71:021906. doi:10.1103/PhysRevE.71.021906
Crooks (2007) *PRL* 99:100602. doi:10.1103/PhysRevLett.99.100602
Deane & Stokes (2002) *Nature* 418:839. doi:10.1038/nature00967
Downing & Socie (1982) *Int. J. Fatigue* 4:31. doi:10.1016/0142-1123(82)90018-4
Durbin & Koopman (2012) *Time Series Analysis by State Space Methods*, 2nd ed., OUP. doi:10.1093/acprof:oso/9780199641178.001.0001
Frisch (1995) *Turbulence*, CUP. doi:10.1017/CBO9781139170666
Gneiting, Ševčíková & Percival (2012) *Statistical Science* 27:247. doi:10.1214/11-STS370
Granger (1969) *Econometrica* 37:424. doi:10.2307/1912791
Hambly & Lyons (2010) *Annals of Mathematics* 171:109. doi:10.4007/annals.2010.171.109
Harvey (1989) *Forecasting, Structural Time Series Models and the Kalman Filter*, CUP. doi:10.1017/CBO9781107049994
Higuchi (1988) *Physica D* 31:277. doi:10.1016/0167-2789(88)90081-4
Hurst (1951) *Trans. ASCE* 116:770. doi:10.1061/TACEAT.0006518
Kalman (1960) *J. Basic Engineering* 82:35. doi:10.1115/1.3662552
Katz (1988) *Comput. Biol. Med.* 18:145. doi:10.1016/0010-4825(88)90041-8
Kolmogorov (1941; reprinted 1991) *Proc. R. Soc. A* 434:9. doi:10.1098/rspa.1991.0075
Lamarre & Melville (1991) *Nature* 351:469. doi:10.1038/351469a0
Leighton (1994) *The Acoustic Bubble*, Academic Press. doi:10.1016/B978-0-12-441920-9.X5001-9 (Crossref record carries no author field)
Loewen & Melville (1991) *J. Fluid Mech.* 224:601. doi:10.1017/S0022112091001891
Longuet-Higgins (1957) *Phil. Trans. R. Soc. A* 249:321. doi:10.1098/rsta.1957.0002
Lyons (1998) *Rev. Mat. Iberoamericana* 14:215. doi:10.4171/RMI/240
Manasseh, Babanin, Forbes, Rickards, Bobevski & Ooi (2006) *J. Atmos. Oceanic Technol.* 23:599. doi:10.1175/JTECH1853.1
Medwin & Beaky (1989) *JASA* 86:1124. doi:10.1121/1.398104
Minnaert (1933) *Phil. Mag.* 16:235. doi:10.1080/14786443309462277
Muzy, Bacry & Arneodo (1991) *PRL* 67:3515. doi:10.1103/PhysRevLett.67.3515
Muzy, Bacry & Arneodo (1993) *PRE* 47:875. doi:10.1103/PhysRevE.47.875
Peng, Buldyrev, Havlin, Simons, Stanley & Goldberger (1994) *PRE* 49:1685. doi:10.1103/PhysRevE.49.1685
Rice (1944) *Bell Syst. Tech. J.* 23:282. doi:10.1002/j.1538-7305.1944.tb00874.x
Rice (1945) *Bell Syst. Tech. J.* 24:46. doi:10.1002/j.1538-7305.1945.tb00453.x
Rudin, Osher & Fatemi (1992) *Physica D* 60:259. doi:10.1016/0167-2789(92)90242-F
Rychlik (1987) *Int. J. Fatigue* 9:119. doi:10.1016/0142-1123(87)90054-5
Salamon & Berry (1983) *PRL* 51:1127. doi:10.1103/PhysRevLett.51.1127
Schreiber (2000) *PRL* 85:461. doi:10.1103/PhysRevLett.85.461
Schreiber & Schmitz (1996) *PRL* 77:635. doi:10.1103/PhysRevLett.77.635
Schreiber & Schmitz (2000) *Physica D* 142:346. doi:10.1016/S0167-2789(00)00043-9
Shumailov, Shumaylov, Zhao, Papernot, Anderson & Gal (2024) *Nature* 631:755. doi:10.1038/s41586-024-07566-y
Theiler, Eubank, Longtin, Galdrikian & Farmer (1992) *Physica D* 58:77. doi:10.1016/0167-2789(92)90102-S
Weinhold (1975) *J. Chem. Phys.* 63:2479. doi:10.1063/1.431689
Zhang, Mykland & Aït-Sahalia (2005) *J. Am. Stat. Assoc.* 100:1394. doi:10.1198/016214505000000169
Zou, Babanin, Schulz, Manasseh & Guan (2022) *J. Phys. Oceanogr.* 52:2807. doi:10.1175/JPO-D-21-0307.1
Zou (2021) dataset. doi:10.17632/ymwfns96jr.1; doi:10.5281/zenodo.5778384

Not verified by DOI: Matsuishi & Endo (1968), Japan Society of Mechanical Engineers (no DOI
known). Sixth-author names for Peng (1994), Manasseh (2006) and Shumailov (2024) were not
individually confirmed against Crossref.
