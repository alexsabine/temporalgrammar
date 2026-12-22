"""Multiscale Surplus retention (plan P2): nested dyadic partitions, anti-aliased decimation,
Gaussian (spectrum-only) prediction, synthetic benchmarks, scaling exponents."""
import json, os, sys
import numpy as np, pandas as pd
from scipy import signal
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from speaking_edge import io, dsp, surplus as sp, synthetic as syn, MASTER_SEED
from speaking_edge.features import ALPHA_FINE, ALPHA_COARSE

RES = os.path.join(os.path.dirname(__file__), "..", "results")
rng = np.random.default_rng(MASTER_SEED + 4)
FS = io.LAB_FS_H
MAXL = 16          # 2^16 samples = 3.45 s, about three wave periods
rows, summ = [], []


def gaussian_eta(x, lags):
    """Retention predicted from the second-order structure alone: for a stationary Gaussian process
    E|x(t+k)-x(t)| = sqrt(2/pi) sqrt(2 (R0 - R_k)), so eta_G(k) = sqrt((R0-R_k)/(R0-R_1)) / k."""
    out = []
    v1 = np.mean((x[1:] - x[:-1]) ** 2)
    for k in lags:
        out.append(np.sqrt(np.mean((x[k:] - x[:-k]) ** 2) / v1) / k)
    return np.array(out)


def antialiased_eta(x, lags):
    """Surplus per unit time of the properly low-passed and decimated signal relative to the native one.
    The filter changes the trajectory, so the exact partition identities do not apply (and are not asserted)."""
    S0 = sp.surplus(x)
    out = [1.0]
    y = x
    for k in lags[1:]:
        y = signal.resample_poly(y, 1, 2)          # FIR anti-alias (Kaiser), factor 2 per stage
        out.append(sp.surplus(y) / S0)
    return np.array(out)


def analyse(x, label, cond, record):
    rc = sp.retention_curve(x, max_level=MAXL)
    lags = rc["lags"]
    g = gaussian_eta(x, lags)
    aa = antialiased_eta(x, lags)
    # non-overlapping mean-|increment| ratio per lag: the non-Gaussian factor at each scale
    rice = []
    for k in lags:
        d = x[k::k] - x[:-k:k][: len(x[k::k])]
        rice.append(np.mean(np.abs(d)) / (np.sqrt(2 / np.pi) * np.sqrt(np.mean(d ** 2))))
    for j, k in enumerate(lags):
        rows.append(dict(label=label, cond=cond, record=record, lag=int(k), tau_s=k / FS, eta=rc["eta"][j],
                         eta_gaussian=g[j], eta_antialiased=aa[j], rice_ratio=rice[j], S_P=rc["S_P"][j]))
    af, _ = sp.scaling_exponent(lags, rc["eta"], *ALPHA_FINE)
    ac, _ = sp.scaling_exponent(lags, rc["eta"], *ALPHA_COARSE)
    agf, _ = sp.scaling_exponent(lags, g, *ALPHA_FINE)
    agc, _ = sp.scaling_exponent(lags, g, *ALPHA_COARSE)
    U, D = sp.up_down(x)
    dur = (len(x) - 1) / FS
    rms = np.sqrt(np.mean(x ** 2))
    summ.append(dict(label=label, cond=cond, record=record, S=rc["S"], S_per_s=rc["S"] / dur, C_star=rc["C_star"],
                     S_over_rms_per_s=sp.safe_div(rc["S"], rms * dur), S_over_C=sp.safe_div(rc["S"], rc["S"] + rc["C_star"]),
                     alpha_fine=af, alpha_coarse=ac, alpha_fine_gauss=agf, alpha_coarse_gauss=agc,
                     rice_ratio_lag1=rice[0], max_abs_log_eta_ratio=float(np.nanmax(np.abs(np.log(rc["eta"][:11] / g[:11]))))))


e = int(dsp.EDGE_S * FS)
for i in io.LAB_IDS:
    h = io.load_lab(i)["h"]
    analyse(dsp.highpass(h, FS)[e:-e], f"lab_{i:02d}", "F", i)
    analyse(dsp.detrend(h)[e:-e], f"lab_{i:02d}", "R", i)
    print(i, flush=True)

n = 2 ** 20
synth = dict(sinusoid_2kHz=syn.sinusoid(n, FS, 2000.0), white_gaussian=syn.white(n, rng),
             random_walk=syn.random_walk(n, rng), band_gaussian_500_9000=syn.band_gaussian(n, FS, 500, 9000, rng),
             bursts=dsp.highpass(syn.bursts(n, FS, rng), FS))
for name, x in synth.items():
    analyse(x, name, "synthetic", 0)

R = pd.DataFrame(rows)
S = pd.DataFrame(summ)
R.to_csv(f"{RES}/retention_curves.csv", index=False)
S.to_csv(f"{RES}/retention_summary.csv", index=False)
pd.set_option("display.width", 250)
print(S.drop(columns=["S", "C_star"]).round(4).to_string())
