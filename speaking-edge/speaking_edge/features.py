"""Event-level acoustic features: conventional, wavelet/temporal, and Surplus families."""
import numpy as np
import pywt
from scipy import signal, stats
from . import surplus as sp
from .dsp import bandpass

RET_LAGS = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
ALPHA_FINE = (1, 8)       # samples
ALPHA_COARSE = (32, 1024)  # samples
N_SUB = 32                # sub-blocks for the within-event Surplus distribution


def bands_for(fs):
    top = 0.499 * fs
    edges = [500, 1000, 2000, 4000, top] if fs > 8500 else [500, 1000, 2000, top]
    return list(zip(edges[:-1], edges[1:]))


def _gini(v):
    v = np.sort(np.asarray(v, float))
    n = len(v)
    if v.sum() == 0:
        return np.nan
    return float((2 * np.arange(1, n + 1) - n - 1) @ v / (n * v.sum()))


def conventional(x, fs):
    """Model-1 features. x: event samples (filtered), fs in Hz."""
    n = len(x)
    rms = float(np.sqrt(np.mean(x ** 2)))
    peak = float(np.abs(x).max())
    f, P = signal.periodogram(x, fs=fs, window="hann")
    P[0] = 0
    tot = P.sum()
    pn = P / tot if tot > 0 else np.full_like(P, np.nan)
    cen = float((f * pn).sum())
    bw = float(np.sqrt((((f - cen) ** 2) * pn).sum()))
    ent = float(-(pn[pn > 0] * np.log(pn[pn > 0])).sum() / np.log(len(pn)))
    m2 = float(np.sqrt(((2 * np.pi * f) ** 2 * pn).sum()))  # rad/s, spectral 2nd moment (normalised)
    env = np.abs(signal.hilbert(x))
    out = dict(log_rms=np.log(rms) if rms > 0 else np.nan,
               log_energy=np.log(np.sum(x ** 2) / fs) if rms > 0 else np.nan,
               log_peak=np.log(peak) if peak > 0 else np.nan,
               crest_factor=sp.safe_div(peak, rms),
               spec_centroid=cen, spec_bandwidth=bw, spec_entropy=ent, spec_m2=m2,
               kurtosis=float(stats.kurtosis(x)),
               env_cv=sp.safe_div(env.std(), env.mean()),
               env_kurtosis=float(stats.kurtosis(env)),
               env_skew=float(stats.skew(env)))
    for lo, hi in bands_for(fs):
        m = (f >= lo) & (f < hi)
        e = P[m].sum()
        out[f"log_band_{int(lo)}"] = np.log(e * (f[1] - f[0])) if e > 0 else np.nan
        out[f"frac_band_{int(lo)}"] = sp.safe_div(e, tot)
    return out


def wavelet_temporal(x, fs):
    """Model-4 extras: DWT energies and temporal/burst descriptors."""
    out = {}
    lev = 6
    co = pywt.wavedec(x, "db4", level=lev)
    en = np.array([np.sum(c ** 2) for c in co[1:]])  # details, coarse -> fine
    tot = en.sum()
    pn = en / tot if tot > 0 else np.full(lev, np.nan)
    for j, v in enumerate(pn[::-1], 1):       # d1 = finest
        out[f"wav_frac_d{j}"] = float(v)
    out["wav_entropy"] = float(-(pn[pn > 0] * np.log(pn[pn > 0])).sum()) if tot > 0 else np.nan
    # flatness (kurtosis) of the two finest detail levels: wavelet intermittency
    out["wav_kurt_d1"] = float(stats.kurtosis(co[-1]))
    out["wav_kurt_d2"] = float(stats.kurtosis(co[-2]))
    env = np.abs(signal.hilbert(x))
    rms = np.sqrt(np.mean(x ** 2))
    thr = 3 * np.median(env) if np.median(env) > 0 else np.inf
    above = env > thr
    out["burst_fraction"] = float(above.mean())
    out["burst_count_rate"] = float(np.sum(above[1:] & ~above[:-1]) / (len(x) / fs))
    t = np.arange(len(x)) / len(x)
    e2 = env ** 2
    out["env_centroid_time"] = sp.safe_div((t * e2).sum(), e2.sum())
    out["env_spread_time"] = float(np.sqrt(sp.safe_div((((t - out["env_centroid_time"]) ** 2) * e2).sum(), e2.sum())))
    out["zcr"] = float(np.mean(np.signbit(x[1:]) != np.signbit(x[:-1])) * fs)
    out["max_steepness_norm"] = sp.safe_div(np.abs(np.diff(x)).max() * fs, rms)
    # envelope decorrelation time (first lag where autocorr < 1/e), in s
    e0 = env - env.mean()
    ac = signal.correlate(e0, e0, "full", method="fft")[len(e0) - 1:]
    ac = ac / ac[0] if ac[0] > 0 else ac
    below = np.where(ac < 1 / np.e)[0]
    out["env_decorr_time"] = float(below[0] / fs) if len(below) else np.nan
    return out


def surplus_features(x, fs):
    """Model-2 features: Surplus, normalisations, retention profile, within-event distribution."""
    n = len(x) - 1
    dur = n / fs
    d = np.diff(x)
    C = float(np.abs(d).sum())
    cs = float(abs(x[-1] - x[0]))
    S = C - cs
    rms = float(np.sqrt(np.mean(x ** 2)))
    sd_d = float(np.sqrt(np.mean(d ** 2)))
    out = dict(log_S_rate=np.log(S / dur) if S > 0 else np.nan,
               log_S_over_rms_rate=np.log(S / rms / dur) if S > 0 and rms > 0 else np.nan,
               S_over_C=sp.safe_div(S, C),
               # 1 for Gaussian increments; <1 for heavy-tailed (intermittent) increments
               rice_ratio=sp.safe_div(np.mean(np.abs(d)), np.sqrt(2 / np.pi) * sd_d))
    rc = sp.retention_curve(x, max_level=int(np.log2(RET_LAGS[-1])))
    for lag in RET_LAGS:
        k = int(np.log2(lag))
        e = rc["eta"][k] if k < len(rc["eta"]) else np.nan
        out[f"log_eta_{lag}"] = np.log(e) if np.isfinite(e) and e > 0 else np.nan
    out["alpha_fine"] = sp.scaling_exponent(rc["lags"], rc["eta"], *ALPHA_FINE)[0]
    out["alpha_coarse"] = sp.scaling_exponent(rc["lags"], rc["eta"], *ALPHA_COARSE)[0]
    # within-event distribution of Surplus over N_SUB equal sub-blocks
    idx = np.linspace(0, n, N_SUB + 1).astype(int)
    loss, _ = sp.block_losses(x, idx)
    out["sub_S_cv"] = sp.safe_div(loss.std(), loss.mean())
    out["sub_S_gini"] = _gini(loss)
    out["sub_S_max_frac"] = sp.safe_div(loss.max(), loss.sum())
    for lo, hi in bands_for(fs):
        xb = bandpass(x, fs, lo, hi)
        Sb = sp.surplus(xb)
        rb = np.sqrt(np.mean(xb ** 2))
        out[f"log_S_rate_band_{int(lo)}"] = np.log(Sb / dur) if Sb > 0 else np.nan
        out[f"S_over_rms_rate_band_{int(lo)}"] = sp.safe_div(Sb, rb * dur)
    return out


def family_columns(cols):
    """Split a feature table's columns into the three families by prefix 'c_', 'w_', 's_'."""
    return ([c for c in cols if c.startswith("c_")], [c for c in cols if c.startswith("w_")],
            [c for c in cols if c.startswith("s_")])


def all_features(x, fs):
    out = {}
    out.update({"c_" + k: v for k, v in conventional(x, fs).items()})
    out.update({"w_" + k: v for k, v in wavelet_temporal(x, fs).items()})
    out.update({"s_" + k: v for k, v in surplus_features(x, fs).items()})
    return out
