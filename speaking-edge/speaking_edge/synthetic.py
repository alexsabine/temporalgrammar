"""Synthetic benchmark signals for the retention analysis."""
import numpy as np
from scipy import signal


def sinusoid(n, fs, f=2000.0, rng=None):
    ph = 0.0 if rng is None else rng.uniform(0, 2 * np.pi)
    return np.sin(2 * np.pi * f * np.arange(n) / fs + ph)


def white(n, rng):
    return rng.normal(size=n)


def random_walk(n, rng):
    return np.cumsum(rng.normal(size=n))


def band_gaussian(n, fs, lo, hi, rng):
    sos = signal.butter(4, [lo, hi], "bp", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, rng.normal(size=n + 2000))[1000:-1000]


def bursts(n, fs, rng, rate=20.0, f_lo=800.0, f_hi=6000.0, tau=0.004, noise=0.02):
    """Intermittent bubble-like signal: Poisson-timed exponentially damped sinusoids plus weak noise."""
    x = noise * rng.normal(size=n)
    k = rng.poisson(rate * n / fs)
    t = np.arange(int(8 * tau * fs)) / fs
    for _ in range(k):
        i0 = rng.integers(0, n - len(t))
        f = np.exp(rng.uniform(np.log(f_lo), np.log(f_hi)))
        a = rng.lognormal(0, 1)
        x[i0:i0 + len(t)] += a * np.exp(-t / tau) * np.sin(2 * np.pi * f * t)
    return x
