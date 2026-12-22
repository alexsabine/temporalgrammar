"""Publication figures (SVG + PDF, plus PNG previews) from the CSV results."""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from speaking_edge import io, dsp, surrogates as sg, tracking as tr, MASTER_SEED

RES = os.path.join(os.path.dirname(__file__), "..", "results")
FIG = os.path.join(os.path.dirname(__file__), "..", "figures")
B, O, A, Y, GR, INK = "#257de0", "#f47230", "#00b894", "#f2a600", "#8a8a8a", "#191919"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666",
                     "axes.labelcolor": INK, "xtick.color": "#666666", "ytick.color": "#666666", "axes.titlesize": 9.5,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False, "lines.linewidth": 1.6,
                     "svg.fonttype": "none", "pdf.fonttype": 42, "figure.dpi": 110, "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.6})
FS = io.LAB_FS_H


def save(fig, name):
    fig.tight_layout()
    for ext in ("svg", "pdf", "png"):
        fig.savefig(f"{FIG}/{name}.{ext}", dpi=160)
    plt.close(fig)


def fig01():
    i = 6
    d = io.load_lab(i); h = d["h"]; F = dsp.highpass(h, FS)
    t = np.arange(len(h)) / FS; tw = np.arange(len(d["w1"])) / 19
    lo, hi = 20, 30
    m = (t >= lo) & (t < hi); mw = (tw >= lo) & (tw < hi)
    fig, ax = plt.subplots(4, 1, figsize=(7.2, 6.4), sharex=True)
    ax[0].plot(t[m][::10], 100 * h[m][::10], color=B, lw=0.6); ax[0].set_ylabel("Pa"); ax[0].set_title("Raw hydrophone (record 06; 100 Pa/V)")
    ax[1].plot(t[m], 100 * F[m], color=B, lw=0.4); ax[1].set_ylabel("Pa"); ax[1].set_title("Hydrophone, detrended and 500 Hz high-passed")
    ax[2].plot(tw[mw], 1e3 * d["w1"][mw], color=INK); ax[2].set_ylabel("mm"); ax[2].set_title("W1: surface elevation before breaking (19 Hz)")
    ax[3].plot(tw[mw], 1e3 * d["w2"][mw], color=INK); ax[3].set_ylabel("mm"); ax[3].set_title("W2: surface elevation after breaking (19 Hz)")
    ax[3].set_xlabel("time (s)")
    save(fig, "fig01_raw_acoustic_and_wave_records")


def fig02():
    tw = pd.read_csv(f"{RES}/lab_waves.csv")
    fig, ax = plt.subplots(3, 2, figsize=(7.2, 5.6), gridspec_kw=dict(width_ratios=[2.2, 1]))
    for r, i in enumerate((3, 1, 6)):
        F = dsp.highpass(io.load_lab(i)["h"], FS)
        t = tw[tw.record == i].iloc[10]
        x = 100 * F[int(t.start_sample): int(t.start_sample + t.n_samples) + 1]
        tt = np.arange(len(x)) / FS
        ax[r, 0].plot(tt, x, color=B, lw=0.4)
        ax[r, 0].set_title(f"Record {i:02d}, one wave event (energy-loss severity {t.severity_energy:.2f})"); ax[r, 0].set_ylabel("Pa")
        k = np.argmax(np.abs(x)); a, b = max(k - 95, 0), min(k + 190, len(x))
        ax[r, 1].plot(1e3 * (tt[a:b] - tt[a]), x[a:b], color=B, lw=0.9, marker="o", ms=1.6)
        ax[r, 1].set_title("15 ms around the largest pulse")
    ax[2, 0].set_xlabel("time from W1 crest (s)"); ax[2, 1].set_xlabel("ms")
    save(fig, "fig02_individual_acoustic_trajectories")


def fig03():
    R = pd.read_csv(f"{RES}/retention_curves.csv")
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.6))
    a = ax[0]
    for i, d in R[R.cond == "F"].groupby("record"):
        a.loglog(d.tau_s, d.eta, color=B, lw=0.8, alpha=0.7, label="lab records, 500 Hz high-passed" if i == 1 else None)
    for i, d in R[R.cond == "R"].groupby("record"):
        a.loglog(d.tau_s, d.eta, color=O, lw=0.8, alpha=0.7, label="lab records, raw" if i == 1 else None)
    a.set_xlabel("observation interval τ (s)"); a.set_ylabel("Surplus retained η(τ)"); a.set_title("a  Retention, nested dyadic partitions"); a.legend(fontsize=7.5)
    a = ax[1]
    sty = dict(white_gaussian=("white Gaussian", GR, "-"), random_walk=("random walk", INK, "-"), sinusoid_2kHz=("2 kHz sinusoid", GR, ":"),
               bursts=("intermittent bursts", A, "-"), band_gaussian_500_9000=("band-limited Gaussian", GR, "--"))
    for k, (lab, col, ls) in sty.items():
        d = R[R.label == k]; a.loglog(d.tau_s, d.eta, color=col, ls=ls, label=lab)
    d = R[(R.cond == "F")].groupby("lag")[["tau_s", "eta"]].median(); a.loglog(d.tau_s, d.eta, color=B, label="lab median (high-passed)")
    a.set_xlabel("τ (s)"); a.set_title("b  Synthetic benchmarks"); a.legend(fontsize=7)
    a = ax[2]
    for i, d in R[R.cond == "F"].groupby("record"):
        a.semilogx(d.tau_s, d.eta / d.eta_gaussian, color=B, lw=0.8, alpha=0.7, label="observed / spectrum-only (Gaussian) prediction" if i == 1 else None)
        a.semilogx(d.tau_s, d.eta_antialiased / d.eta, color=O, lw=0.8, alpha=0.7, label="anti-aliased decimation / nested partition" if i == 1 else None)
    a.axhline(1, color=INK, lw=0.7); a.set_ylim(0, 2.2); a.set_xlabel("τ (s)"); a.set_ylabel("ratio"); a.set_title("c  What the curve adds to the spectrum"); a.legend(fontsize=7)
    save(fig, "fig03_surplus_retention_across_timescales")


def fig04():
    S = pd.read_csv(f"{RES}/synchrony.csv"); G = pd.read_csv(f"{RES}/synchrony_groups.csv"); C = pd.read_csv(f"{RES}/synchrony_curves.csv")
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.6))
    a = ax[0]
    names = {"F": "waveform\n(high-passed)", "R": "waveform\n(raw)", "E": "envelope"}
    al = [("random", GR, "unaligned"), ("w1_crest", B, "aligned on W1 crest"), ("burst_onset", O, "aligned on burst peak")]
    for j, cond in enumerate("FRE"):
        for k, (lab, col, nm) in enumerate(al):
            v = S[(S.record > 0) & (S.cond == cond) & (S.alignment == lab)].survival
            xx = j + (k - 1) * 0.25
            a.scatter(np.full(len(v), xx), v, s=9, color=col, alpha=0.6, label=nm if j == 0 else None, zorder=3)
            a.plot([xx - 0.09, xx + 0.09], [v.median()] * 2, color=INK, lw=1.5, zorder=4)
    a.axhline(S[S.record > 0].inv_sqrt_n.mean(), color=INK, ls="--", lw=0.8); a.text(2.45, S[S.record > 0].inv_sqrt_n.mean() + 0.012, "n$^{-1/2}$", ha="right", fontsize=8)
    a.set_xticks(range(3)); a.set_xticklabels([names[c] for c in "FRE"]); a.set_ylabel("travel of mean / mean travel"); a.set_ylim(0, 0.8)
    a.set_title("a  Travel surviving the ensemble mean\n    (each dot: one record, ~52 waves)"); a.legend(fontsize=7.5, loc="upper left")
    a = ax[1]
    d = G[(G.alignment == "w1_crest")]
    order = ["record_condition", "random_12_groups", "H1_tertile", "severity_tertile", "random_3_groups"]
    labs = ["record\n(12)", "random\n(12)", "wave height\n(3)", "severity\n(3)", "random\n(3)"]
    for k, (cond, col) in enumerate((("F", B), ("E", O))):
        v = [d[(d.cond == cond) & (d.grouping == g)].mean_group_survival.iloc[0] for g in order]
        a.bar(np.arange(5) + (k - 0.5) * 0.36, v, 0.34, color=col, label=names[cond].replace("\n", " "))
    a.set_xticks(range(5)); a.set_xticklabels(labs, fontsize=7.5); a.set_ylabel("mean within-group survival"); a.legend(fontsize=7.5)
    a.set_title("b  Physical groups keep no more\n    than random groups of equal size")
    a = ax[2]
    d = C[(C.record == 6) & (C.cond == "E")]
    for lab, col, nm in al[1:]:
        e = d[d.alignment == lab]; a.plot(e.t_s, 100 * e["mean"], color=col, label=nm)
    a.set_xlabel("time in window (s)"); a.set_ylabel("mean envelope (Pa)"); a.set_title("c  Mean acoustic envelope, record 06"); a.legend(fontsize=7.5)
    save(fig, "fig04_ensemble_cancellation")


def fig05():
    T = pd.read_csv(f"{RES}/surrogate_tests.csv"); tw = pd.read_csv(f"{RES}/lab_waves.csv")
    rng = np.random.default_rng(MASTER_SEED + 12)
    F = dsp.highpass(io.load_lab(6)["h"], FS); t = tw[tw.record == 6].iloc[10]
    x = F[int(t.start_sample): int(t.start_sample + t.n_samples) + 1]
    fig = plt.figure(figsize=(10.5, 5.2)); gs = fig.add_gridspec(4, 2, width_ratios=[1.3, 1])
    series = [("original", x, B), ("IAAFT (spectrum ≈, amplitudes =)", sg.iaaft(x, rng), GR), ("phase-randomised (spectrum =)", sg.phase_randomised(x, rng), GR),
              ("shuffled (amplitudes =)", sg.shuffle(x, rng), GR)]
    for k, (nm, v, col) in enumerate(series):
        a = fig.add_subplot(gs[k, 0]); a.plot(np.arange(len(v)) / FS, 100 * v, color=col, lw=0.35); a.set_title(nm); a.set_ylabel("Pa")
        if k < 3: a.set_xticklabels([])
    a.set_xlabel("time (s)")
    names = ["shuffle", "phase", "iaaft", "block_2ms", "block_100ms"]; labs = ["shuffled", "phase-\nrandomised", "IAAFT", "2 ms\nblocks", "100 ms\nblocks"]
    for r, (stat, ttl) in enumerate((("S", "Surplus: observed / surrogate mean"), ("rice_ratio", "mean|Δp| / Gaussian value: observed / surrogate mean"))):
        a = fig.add_subplot(gs[2 * r: 2 * r + 2, 1])
        for k, n in enumerate(names):
            d = T[(T.surrogate == n) & (T.stat == stat)]; v = d.observed / d.sur_mean
            a.scatter(k + np.random.default_rng(k).uniform(-0.15, 0.15, len(v)), v, s=8, color=np.where(d.p < 0.05, B, GR), alpha=0.7)
            a.plot([k - 0.25, k + 0.25], [v.median()] * 2, color=INK, lw=1.5)
        a.axhline(1, color=INK, lw=0.7); a.set_xticks(range(5)); a.set_xticklabels(labs if r else [], fontsize=7.5); a.set_title(ttl)
    a.text(0.02, 0.04, "60 events × 199 surrogates; blue: rank p < 0.05", transform=a.transAxes, fontsize=7.5)
    save(fig, "fig05_original_versus_surrogates")


def fig06():
    T = pd.read_csv(f"{RES}/lab_waves.csv"); Fe = pd.read_csv(f"{RES}/lab_event_features_F.csv"); rec = pd.read_csv(f"{RES}/lab_records.csv")
    fig, ax = plt.subplots(2, 3, figsize=(10.5, 6.4))
    feats = [("s_log_S_rate", "log Surplus per second (V/s)"), ("s_log_S_over_rms_rate", "log Surplus / RMS per second"), ("s_rice_ratio", "mean|Δp| / Gaussian value")]
    for k, (f, lab) in enumerate(feats):
        a = ax[0, k]
        a.scatter(Fe[f], T.severity_energy, s=4, color=GR, alpha=0.35, label="waves" if k == 0 else None)
        m = Fe.groupby("record")[f].mean()
        a.scatter(m, rec.severity_record, s=28, color=B, zorder=3, label="record means (n = 12)" if k == 0 else None, edgecolor="white", lw=0.8)
        for i, (xv, yv) in enumerate(zip(m, rec.severity_record), 1):
            a.annotate(f"{i}", (xv, yv), textcoords="offset points", xytext=(4, 3), fontsize=7)
        a.set_xlabel(lab); a.set_ylim(-0.6, 1.0)
        if k == 0: a.set_ylabel("fractional energy loss W1→W2"); a.legend(fontsize=7.5, loc="lower left")
        a = ax[1, k]
        xc = Fe[f] - Fe.groupby("record")[f].transform("mean"); yc = T.severity_energy - T.groupby("record").severity_energy.transform("mean")
        a.scatter(xc, yc, s=4, color=GR, alpha=0.4); r = np.corrcoef(xc, yc)[0, 1]
        a.set_xlabel(lab + ", minus record mean"); a.set_title(f"within record: r = {r:+.2f}", fontweight="normal")
        if k == 0: a.set_ylabel("energy loss, minus record mean")
    ax[0, 0].set_title("Surplus features against independently measured breaking severity")
    save(fig, "fig06_surplus_versus_breaking_severity")


def fig07():
    R = pd.read_csv(f"{RES}/prediction_models.csv"); C = pd.read_csv(f"{RES}/prediction_contrasts.csv")
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.8), gridspec_kw=dict(width_ratios=[1, 1, 1]))
    ml = ["M1_conventional", "M2_surplus", "M3_conv_plus_surplus", "M4_conv_plus_wavelet", "M5_all"]
    lab = ["M1 conventional", "M2 Surplus only", "M3 conv. + Surplus", "M4 conv. + wavelet", "M5 all"]
    for a, key, ttl in ((ax[0], "R2", "a  Out-of-record R² (pooled)"), (ax[1], "R2_within", "b  Out-of-record R², within record")):
        for k, (est, col) in enumerate((("ridge", B), ("random_forest", O))):
            d = R[(R.target == "severity") & (R.estimator == est)].set_index("model").loc[ml]
            yy = np.arange(5)[::-1] + (0.5 - k) * 0.3
            a.errorbar(d[key], yy, xerr=[d[key] - d[key + "_lo"], d[key + "_hi"] - d[key]], fmt="o", color=col, ms=4, lw=1.2, label=est.replace("_", " "))
        a.axvline(0, color=INK, lw=0.8); a.set_yticks(range(5)[::-1]); a.set_yticklabels(lab if a is ax[0] else []); a.set_title(ttl)
        a.set_xlim(-1.0, 0.6); a.set_xlabel("R² (95% record bootstrap); axis clipped at −1")
    ax[0].legend(fontsize=7.5, loc="lower left")
    a = ax[2]
    d = C[(C.contrast == "M3_conv_plus_surplus - M1_conventional") & (C.metric == "R2")]
    tg = ["severity", "severity_energy"]; tl = ["height-based\nseverity (primary)", "energy-based\nseverity"]
    for k, (est, col) in enumerate((("ridge", B), ("random_forest", O))):
        e = d[d.estimator == est].set_index("target").loc[tg]
        yy = np.arange(2)[::-1] + (0.5 - k) * 0.25
        a.errorbar(e.delta, yy, xerr=[e.delta - e.lo, e.hi - e.delta], fmt="o", color=col, ms=4, lw=1.2)
    a.axvline(0, color=INK, lw=0.8); a.set_yticks([1, 0]); a.set_yticklabels(tl); a.set_ylim(-0.6, 1.6)
    a.set_title("c  Incremental value of Surplus:\n    ΔR² (M3 − M1)"); a.set_xlabel("ΔR² (95% record bootstrap)")
    save(fig, "fig07_incremental_predictive_performance")


def fig08():
    FC = pd.read_csv(f"{RES}/forecast_horizons.csv"); TE = pd.read_csv(f"{RES}/transfer_entropy.csv")
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.6))
    sets = [("history", INK, "wave history only"), ("history_conv", B, "history + conventional acoustics"), ("history_conv_surplus", O, "history + conventional + Surplus"), ("conv_surplus", GR, "acoustics only")]
    for a, key, ttl in ((ax[0], "R2", "a  Pooled out-of-record R²"), (ax[1], "R2_within", "b  Within-record R²")):
        d = FC[FC.metric.isna() & (FC.target == "severity_energy")]
        for f, col, nm in sets:
            e = d[d.features == f]; a.plot(e.horizon, e[key], marker="o", ms=3.5, color=col, label=nm)
        a.axhline(0, color=INK, lw=0.7); a.set_xlabel("forecast horizon (waves ahead; 0 = nowcast)"); a.set_title(ttl)
    ax[0].set_ylabel("R² for energy-loss severity"); ax[0].legend(fontsize=7)
    a = ax[2]
    d = TE[(TE.target == "severity") & (TE.direction == "acoustic->wave")]
    yy = np.arange(len(d))[::-1]
    a.barh(yy, d.TE_nats, 0.6, color=[O if s.startswith("s_") else B for s in d.acoustic])
    a.scatter(d.null_q95, yy, marker="|", s=120, color=INK, zorder=3, label="95th percentile of circular-shift null")
    a.set_yticks(yy); a.set_yticklabels([s[2:] for s in d.acoustic], fontsize=7); a.set_xlabel("Gaussian transfer entropy (nats)")
    a.set_title("c  Acoustic feature → next wave's severity"); a.legend(fontsize=7, loc="lower right")
    save(fig, "fig08_fast_to_slow_predictive_information")


def fig09():
    K = pd.read_csv(f"{RES}/tracking_gain_curves.csv"); TR = pd.read_csv(f"{RES}/tracking_by_record.csv")
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.5))
    kk = np.linspace(0.02, 1, 200)
    a = ax[0]
    for rho, col in ((0.1, A), (1, B), (10, O)):
        a.plot(kk, tr.err_var(kk, rho, 1) / tr.err_var(tr.k_star(rho, 1), rho, 1), color=col, label=f"Q/R = {rho}")
        a.scatter([tr.k_star(rho, 1)], [1], color=col, zorder=3, s=22)
    a.set_ylim(0.9, 4); a.set_xlabel("gain K"); a.set_ylabel("E(K) / E(K*)"); a.set_title("a  Manuscript model: error against gain"); a.legend(fontsize=7.5)
    d = K[(K.target == "H2") & (K.obs == "M3_conv_plus_surplus")]; t = TR[(TR.target == "H2") & (TR.obs == "M3_conv_plus_surplus")]
    a = ax[1]
    for r, e in d.groupby("record"):
        a.plot(e.K, e.mse / t[t.record == r].var_x.iloc[0], color=GR, lw=0.7, alpha=0.8)
    m = d.merge(t[["record", "var_x"]]).assign(n=lambda z: z.mse / z.var_x).groupby("K").n.median()
    a.plot(m.index, m.values, color=B, label="median over 12 records"); a.axhline(1, color=INK, lw=0.7)
    a.axvline(t.K_star_sup.mean(), color=O, ls="--", lw=1); a.text(t.K_star_sup.mean() + 0.02, a.get_ylim()[1] * 0.92, "K* from\nfitted Q, R", color=INK, fontsize=7.5, va="top")
    a.set_yscale("log"); a.set_xlabel("gain K"); a.set_ylabel("tracking MSE / variance of target"); a.set_title("b  Real stream: acoustic estimate of H2"); a.legend(fontsize=7.5, loc="lower right")
    a = ax[2]
    for r, e in d.groupby("record"):
        a.plot(e.K, e.step_var / t[t.record == r].step_var_world.iloc[0], color=GR, lw=0.7, alpha=0.8)
    a.plot(kk, tr.step_var(kk, 1, 1), color=B, label="theory, Q = R"); a.axhline(1, color=INK, lw=0.7); a.set_yscale("log")
    a.set_xlabel("gain K"); a.set_ylabel("tracker step variance / world step variance"); a.set_title("c  Equanimity check"); a.legend(fontsize=7.5)
    save(fig, "fig09_tracking_gain_and_error")


def fig10():
    E = pd.read_csv(f"{RES}/echo.csv")
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.5))
    S = E[E.kind == "synthetic"]
    a = ax[0]
    for rho, col in ((0.1, A), (1.0, B), (10.0, O)):
        d = S[(S.rho == rho) & (S.policy == "compensated")]
        a.plot(d.a, d.mse_theory / d.mse_min_theory, color=col, label=f"Q/R = {rho:g}"); a.scatter(d.a, d.mse / d.mse_min_theory, color=col, s=10, zorder=3)
        a.axvline(d.a_star.iloc[0], color=col, ls=":", lw=1)
    a.set_yscale("log"); a.set_xlabel("echo fraction a"); a.set_ylabel("best achievable error / echo-free optimum"); a.legend(fontsize=7.5)
    a.set_title("a  Synthetic: lines theory, dots simulation,\n    dotted a* = 1 − K*")
    a = ax[1]
    for rho, col in ((0.1, A), (1.0, B), (10.0, O)):
        d = S[(S.rho == rho) & (S.policy == "fixed_K_star")]
        a.plot(d.a, np.sqrt(d.step_var_theory / d.Q), color=col); a.scatter(d.a, d.travel_ratio, color=col, s=10, zorder=3)
    a.set_xlabel("echo fraction a"); a.set_ylabel("tracker travel / world travel"); a.set_title("b  Synthetic, uncompensated gain:\n    the tracker stops walking")
    a = ax[2]
    R = E[(E.kind == "real") & (E.target == "H2")]
    for pol, col in (("fixed_K_star", B), ("compensated", O)):
        d = R[R.policy == pol].groupby("a")[["mse", "mse_theory", "var_x"]].mean()
        a.plot(d.index, d.mse / d.var_x, color=col, marker="o", ms=3, label=f"observed, {pol.replace('_', ' ')}")
        a.plot(d.index, d.mse_theory / d.var_x, color=col, ls="--", lw=1, label="scalar-model prediction" if pol == "compensated" else None)
    a.set_yscale("log"); a.set_xlabel("echo fraction a"); a.set_ylabel("MSE / variance of H2"); a.legend(fontsize=7)
    a.set_title("c  Real acoustic-derived stream:\n    the model's premises fail")
    save(fig, "fig10_echo_fraction_and_tracking_degradation")


def fig11():
    R = pd.read_csv(f"{RES}/retention_lab_vs_field_8k.csv"); P = pd.read_csv(f"{RES}/field_prediction.csv"); L = pd.read_csv(f"{RES}/lab_to_field_transfer.csv")
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.6))
    a = ax[0]
    for site, col in (("field", O), ("lab", B)):
        for k, (r, d) in enumerate(R[R.site == site].groupby("record")):
            a.loglog(d.tau_s, d.eta, color=col, lw=0.8, alpha=0.6, label=f"{site} records" if k == 0 else None)
    a.set_xlabel("observation interval τ (s)"); a.set_ylabel("Surplus retained η(τ)"); a.legend(fontsize=7.5)
    a.set_title("a  Retention at a matched 8 kHz rate,\n    500 Hz high-pass")
    a = ax[1]
    d = P[P.model.str.startswith("M") & (P.features == "gain_invariant") & (P.target == "log_steepness")]
    ml = ["M1_conventional", "M2_surplus", "M3_conv_plus_surplus", "M4_conv_plus_wavelet", "M5_all"]
    for k, (cv, col) in enumerate((("leave_one_record_out", B), ("leave_one_block_out", O))):
        e = d[d.cv == cv].set_index("model").loc[ml]
        a.bar(np.arange(5) + (k - 0.5) * 0.36, e.R2, 0.34, color=col, label=cv.replace("_", " "))
    a.set_xticks(range(5)); a.set_xticklabels(["M1", "M2", "M3", "M4", "M5"]); a.set_ylabel("out-of-sample R²"); a.legend(fontsize=7.5)
    a.set_title("b  Field: individual wave steepness from\n    gain-invariant acoustic features")
    a = ax[2]
    Fp = pd.read_csv(f"{RES}/field_lab_model_predictions.csv")
    col = "lab_pred_severity_M1_conventional"
    q = pd.qcut(Fp.steepness, 10)
    g = Fp.groupby(q, observed=True).agg(x=("steepness", "median"), y=(col, "median"), lo=(col, lambda v: v.quantile(.25)), hi=(col, lambda v: v.quantile(.75)))
    a.errorbar(g.x, g.y, yerr=[g.y - g.lo, g.hi - g.y], fmt="o-", color=B, ms=4, lw=1.2)
    a.set_xlabel("field wave steepness (deciles)"); a.set_ylabel("severity predicted by lab model (median, IQR)")
    a.set_title("c  Lab model applied to field waves\n    (no field severity to check against)")
    save(fig, "fig11_laboratory_versus_field")


if __name__ == "__main__":
    which = sys.argv[1:] or [f"{k:02d}" for k in range(1, 12)]
    for k in which:
        globals()[f"fig{k}"](); print("fig", k, flush=True)
