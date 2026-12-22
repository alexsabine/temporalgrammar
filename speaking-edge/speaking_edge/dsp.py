"""Filtering and wave-probe processing. Every filter setting used in the study is defined here."""
import numpy as np
from scipy import signal

HP_CUTOFF = 500.0      # Hz, following Zou et al. (2022)
HP_ORDER = 4           # Butterworth, applied forward-backward (zero phase, effective order 8)
EDGE_S = 0.5           # seconds discarded at each record end after filtering


def detrend(x):
    return signal.detrend(np.asarray(x, float), type="linear")


def highpass(x, fs, fc=HP_CUTOFF, order=HP_ORDER):
    sos = signal.butter(order, fc, "hp", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, detrend(x))


def bandpass(x, fs, lo, hi, order=4):
    hi = min(hi, 0.499 * fs)
    sos = signal.butter(order, [lo, hi], "bp", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)


def envelope(x, fs, lp=50.0):
    e = np.abs(signal.hilbert(x))
    sos = signal.butter(4, lp, "lp", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, e)


def upsample(w, up=20):
    return signal.resample(np.asarray(w, float), len(w) * up)


def probe_delay(w1, w2, fs=19.0, up=20):
    """Lag in [0.5T, 1.5T) maximising xcorr(W2, W1). Returns (tau_s, T_s, r).

    Deviation from the plan (which said (0, T]): for the three records with T = 0.994 s the
    correlation peak sits at lag ~ T, i.e. on the boundary of (0, T], and the (0, T] rule picked
    its alias at lag ~ 0. The window [0.5T, 1.5T) selects the same physical delay
    (0.78-1.0 s, probe spacing ~1.5 m by deep-water phase speed) for all 12 records. Changed
    after seeing the per-wave target table, before any acoustic feature was related to a target."""
    f, P = signal.periodogram(w1 - np.mean(w1), fs=fs, nfft=2 ** 16)
    T = 1.0 / f[P.argmax()]
    a, b = upsample(w1 - np.mean(w1), up), upsample(w2 - np.mean(w2), up)
    cc = signal.correlate(b, a, "full")
    lags = signal.correlation_lags(len(b), len(a)) / (fs * up)
    m = (lags >= 0.5 * T) & (lags < 1.5 * T)
    k = cc[m].argmax()
    r = cc[m][k] / (a.std() * b.std() * len(a))
    return float(lags[m][k]), float(T), float(r)


def waves(w, fs=19.0, up=20):
    """Zero up-crossing analysis on the Fourier-upsampled probe record.
    Returns arrays (t_up, t_crest, H, T, E): up-crossing time, crest time, crest-to-following-trough
    height, period and mean-square elevation over the wave (potential-energy proxy), one row per wave."""
    x = upsample(w - np.mean(w), up)
    fsu = fs * up
    s = np.signbit(x)
    upc = np.where(s[:-1] & ~s[1:])[0]
    t_up, t_cr, H, T, E = [], [], [], [], []
    for a, b in zip(upc[:-1], upc[1:]):
        seg = x[a:b + 1]
        ic = seg.argmax()
        tr = seg[ic:].min()
        frac = -x[a] / (x[a + 1] - x[a])
        t_up.append((a + frac) / fsu)
        t_cr.append((a + ic) / fsu)
        H.append(seg[ic] - tr)
        T.append((b - a) / fsu)
        E.append(np.mean(seg ** 2))
    return np.array(t_up), np.array(t_cr), np.array(H), np.array(T), np.array(E)
