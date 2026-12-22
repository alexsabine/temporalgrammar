"""Reproduction, as far as the public data and accessible text allow, of the passive-acoustic
bubble analysis (Manasseh et al. 2006; Zou et al. 2022).

BLOCKER: the full text of Zou et al. (2022) could not be retrieved (AMS 403, open copy 503 on
2026-12-22). Thresholds, constants and the fitted radius-severity relation of that paper are
therefore NOT known to us. What is implemented is the method as described in the abstract of
Zou et al. (two thresholds: sound-wave amplitude and sound-wave height/period) and in the full
text of Manasseh et al. (2006): trigger, 6 ms window, frequency from the first period, Minnaert radius.
Thresholds are scanned over a grid; no threshold was selected by its agreement with severity."""
import os, sys
import numpy as np, pandas as pd
from scipy import stats, signal
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from speaking_edge import io, dsp

RES = os.path.join(os.path.dirname(__file__), "..", "results")
FS = io.LAB_FS_H
GAMMA, RHO, G = 1.4, 998.0, 9.81
P_ATM = 101325.0
DEPTH = 0.05           # m, nominal bubble depth for the hydrostatic correction (Manasseh 2006 hydrophone tip: 55 mm)
P0 = P_ATM + RHO * G * DEPTH
WINDOW = 0.006         # s (Manasseh 2006)
AMP_THR = [0.05, 0.1, 0.2]            # V  (0.1 V = 10 Pa was the 2006 laboratory trigger)
STEEP_Q = [0.0, 0.5, 0.9]             # steepness threshold as a quantile of all cycles' height/period in the record


def minnaert_radius(f):
    return np.sqrt(3 * GAMMA * P0 / RHO) / (2 * np.pi * f)


def cycles(x):
    """Zero up-crossing 'sound waves': start index, period (s), height (V), by linear interpolation."""
    sgn = np.signbit(x)
    up = np.flatnonzero(sgn[:-1] & ~sgn[1:])
    frac = -x[up] / (x[up + 1] - x[up])
    t = (up + frac) / FS
    per = np.diff(t)
    mx = np.maximum.reduceat(x, up)[:-1]
    mn = np.minimum.reduceat(x, up)[:-1]
    return up[:-1], per, mx - mn


tw = pd.read_csv(f"{RES}/lab_waves.csv")
rec = pd.read_csv(f"{RES}/lab_records.csv")
pulses, rows, wave_rows = [], [], []
for i in io.LAB_IDS:
    F = dsp.highpass(io.load_lab(i)["h"], FS)
    st, per, hgt = cycles(F)
    steep = hgt / per
    t = tw[tw.record == i]
    for a in AMP_THR:
        for q in STEEP_Q:
            sthr = np.quantile(steep, q) if q > 0 else 0.0
            ok = np.flatnonzero((hgt > a) & (steep >= sthr) & (1 / per >= 500) & (1 / per <= 9500))
            keep, last = [], -np.inf
            for k in ok:                         # first qualifying cycle opens a 6 ms pulse window
                if st[k] / FS >= last + WINDOW:
                    keep.append(k); last = st[k] / FS
            keep = np.array(keep, int)
            f = 1 / per[keep] if len(keep) else np.array([])
            r = minnaert_radius(f) if len(f) else np.array([])
            rows.append(dict(record=i, amp_thr=a, steep_q=q, n_pulses=len(keep), pulse_rate=len(keep) / (len(F) / FS),
                             mean_radius_mm=1e3 * r.mean() if len(r) else np.nan,
                             median_radius_mm=1e3 * np.median(r) if len(r) else np.nan,
                             mean_freq_hz=f.mean() if len(f) else np.nan, mean_height_V=hgt[keep].mean() if len(keep) else np.nan))
            if a == 0.1 and q == 0.5:
                pulses.append(pd.DataFrame(dict(record=i, t_s=st[keep] / FS, freq_hz=f, radius_mm=1e3 * r, height_V=hgt[keep])))
                ts = st[keep]
                for s0, n, sev, sevE, wv in zip(t.start_sample, t.n_samples, t.severity, t.severity_energy, t.wave):
                    m = (ts >= s0) & (ts < s0 + n)
                    wave_rows.append(dict(record=i, wave=wv, n_pulses=int(m.sum()),
                                          mean_radius_mm=1e3 * r[m].mean() if m.any() else np.nan,
                                          max_radius_mm=1e3 * r[m].max() if m.any() else np.nan, severity=sev, severity_energy=sevE))
    print(i, flush=True)
rec["abs_energy_loss"] = rec.var_w1 - rec.var_w2      # m^2; x rho g = J/m^2. Exploratory alternative reading of 'severity'
Z = pd.DataFrame(rows).merge(rec[["record", "severity_record", "abs_energy_loss", "Hrms1", "T"]], on="record")
Z.to_csv(f"{RES}/zou_bubbles_by_record.csv", index=False)
pd.concat(pulses).to_csv(f"{RES}/zou_pulses.csv", index=False)
W = pd.DataFrame(wave_rows); W.to_csv(f"{RES}/zou_bubbles_by_wave.csv", index=False)

fit = []
for (a, q), d in Z.groupby(["amp_thr", "steep_q"]):
    d = d.dropna(subset=["mean_radius_mm"])
    if len(d) < 5:
        continue
    for xcol in ("severity_record", "abs_energy_loss"):
        for col in ("mean_radius_mm", "pulse_rate"):
            lr = stats.linregress(d[xcol], d[col])
            rho, p = stats.spearmanr(d[xcol], d[col])
            fit.append(dict(amp_thr=a, steep_q=q, x=xcol, quantity=col, n_records=len(d), slope=lr.slope, intercept=lr.intercept,
                            r2=lr.rvalue ** 2, p_linear=lr.pvalue, spearman=rho, p_spearman=p))
Ft = pd.DataFrame(fit); Ft.to_csv(f"{RES}/zou_radius_severity_fits.csv", index=False)
pd.set_option("display.width", 220)
print(Z[(Z.amp_thr == 0.1) & (Z.steep_q == 0.5)].round(3).to_string())
print(Ft.round(4).to_string())
Wc = W.dropna()
Wc = Wc.assign(rc=Wc.mean_radius_mm - Wc.groupby("record").mean_radius_mm.transform("mean"),
               sc=Wc.severity - Wc.groupby("record").severity.transform("mean"))
print("wave level: pooled spearman radius~severity", stats.spearmanr(Wc.mean_radius_mm, Wc.severity), "within-record", stats.spearmanr(Wc.rc, Wc.sc), "n", len(Wc))
