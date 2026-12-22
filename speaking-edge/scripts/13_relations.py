"""Section 12: is the retention exponent a new quantity?  Numerical checks of
  (i)  alpha = 1 - H = D_Higuchi - 1 on fractional Brownian motion (spectral synthesis),
  (ii) alpha against the Higuchi dimension and the first-order structure-function exponent on real events,
  (iii) retention as a ratio of first-order structure functions (overlapping increments)."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from speaking_edge import io, dsp, surplus as sp, MASTER_SEED

RES = os.path.join(os.path.dirname(__file__), "..", "results")
rng = np.random.default_rng(MASTER_SEED + 13)


def fbm(n, H, rng):
    """Approximate fBm by spectral synthesis: amplitude ~ f^-(H+1/2), random phases."""
    f = np.fft.rfftfreq(n)[1:]
    X = np.concatenate([[0], f ** (-(H + 0.5)) * np.exp(1j * rng.uniform(0, 2 * np.pi, len(f)))])
    return np.fft.irfft(X, n)


def higuchi_fd(x, ks):
    L = []
    N = len(x)
    for k in ks:
        Lm = []
        for m in range(k):
            idx = np.arange(m, N, k)
            if len(idx) < 2:
                continue
            Lm.append(np.abs(np.diff(x[idx])).sum() * (N - 1) / ((len(idx) - 1) * k) / k)
        L.append(np.mean(Lm))
    return -np.polyfit(np.log(ks), np.log(L), 1)[0]


def zeta1(x, ks):
    s1 = [np.mean(np.abs(x[k:] - x[:-k])) for k in ks]
    return np.polyfit(np.log(ks), np.log(s1), 1)[0]


KS = np.array([1, 2, 4, 8, 16, 32, 64])
rows = []
for H in (0.2, 0.35, 0.5, 0.65, 0.8):
    for rep in range(5):
        x = fbm(2 ** 18, H, rng)
        rc = sp.retention_curve(x, max_level=6)
        rows.append(dict(kind="fBm", H=H, alpha=sp.scaling_exponent(rc["lags"], rc["eta"], 1, 64)[0],
                         higuchi_D=higuchi_fd(x, KS), zeta1=zeta1(x, KS)))
tw = pd.read_csv(f"{RES}/lab_waves.csv")
for i in io.LAB_IDS:
    F = dsp.highpass(io.load_lab(i)["h"], io.LAB_FS_H)
    for _, t in tw[tw.record == i].iloc[::5].iterrows():
        x = F[int(t.start_sample): int(t.start_sample + t.n_samples) + 1]
        rc = sp.retention_curve(x, max_level=3)
        k = np.array([1, 2, 4, 8])
        rows.append(dict(kind="lab_event", H=np.nan, alpha=sp.scaling_exponent(rc["lags"], rc["eta"], 1, 8)[0],
                         higuchi_D=higuchi_fd(x, k), zeta1=zeta1(x, k)))
T = pd.DataFrame(rows)
T["alpha_from_higuchi"] = T.higuchi_D - 1
T["alpha_from_zeta1"] = 1 - T.zeta1
T.to_csv(f"{RES}/exponent_relations.csv", index=False)
print(T[T.kind == "fBm"].groupby("H")[["alpha", "alpha_from_higuchi", "alpha_from_zeta1"]].mean().assign(one_minus_H=lambda d: 1 - d.index).round(3))
e = T[T.kind == "lab_event"]
print("lab events n =", len(e), " corr(alpha, D_Higuchi - 1) =", round(np.corrcoef(e.alpha, e.alpha_from_higuchi)[0, 1], 4),
      " corr(alpha, 1 - zeta1) =", round(np.corrcoef(e.alpha, e.alpha_from_zeta1)[0, 1], 4),
      " mean abs diff alpha vs Higuchi-1 =", round(np.abs(e.alpha - e.alpha_from_higuchi).mean(), 4))
