"""Surrogate generators. Each takes a 1-D array and a numpy Generator."""
import numpy as np


def shuffle(x, rng):
    """B: random permutation of samples (amplitude distribution preserved exactly)."""
    return rng.permutation(x)


def phase_randomised(x, rng):
    """C: Fourier phases drawn uniformly; the discrete power spectrum is preserved exactly
    (DC and, for even n, the Nyquist coefficient are left untouched)."""
    n = len(x)
    X = np.fft.rfft(x)
    ph = rng.uniform(0, 2 * np.pi, len(X))
    ph[0] = 0.0
    Y = np.abs(X) * np.exp(1j * ph)
    Y[0] = X[0]
    if n % 2 == 0:
        Y[-1] = X[-1]
    return np.fft.irfft(Y, n)


def iaaft(x, rng, n_iter=100, tol=1e-8):
    """D: iterative amplitude-adjusted FT surrogate (Schreiber & Schmitz 1996).
    Final step is rank-remapping, so the amplitude distribution is exact and the
    spectrum approximate."""
    n = len(x)
    amp = np.abs(np.fft.rfft(x))
    xs = np.sort(x)
    y = rng.permutation(x)
    prev = np.inf
    for _ in range(n_iter):
        Y = np.fft.rfft(y)
        y = np.fft.irfft(amp * np.exp(1j * np.angle(Y)), n)
        r = np.argsort(np.argsort(y))
        y = xs[r]
        err = np.mean((np.abs(np.fft.rfft(y)) - amp) ** 2) / np.mean(amp ** 2)
        if abs(prev - err) < tol:
            break
        prev = err
    return y


def block_shuffle(x, rng, block):
    """E: permute contiguous blocks of `block` samples (a short remainder block is kept as a block)."""
    n = len(x)
    starts = np.arange(0, n, block)
    order = rng.permutation(len(starts))
    return np.concatenate([x[s:s + block] for s in starts[order]])


def rank_p(obs, sur):
    """Two-sided rank p-value of obs among surrogate values (Theiler-style)."""
    sur = np.asarray(sur, float)
    m = np.nanmean(sur)
    k = np.sum(np.abs(sur - m) >= abs(obs - m))
    return float((k + 1) / (len(sur) + 1))
