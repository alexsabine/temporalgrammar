"""Scalar tracker of the manuscript (Lemmas 8-11) and local-level estimation."""
import numpy as np
from scipy import optimize


def k_star(Q, R):
    """K* = 2 / (1 + sqrt(1 + 4R/Q)); equals 1 when R = 0."""
    if Q <= 0:
        return 0.0
    return 2.0 / (1.0 + np.sqrt(1.0 + 4.0 * R / Q))


def err_var(K, Q, R):
    """E(K) = ((1-K)^2 Q + K^2 R) / (K(2-K)), stationary error variance, 0<K<2."""
    K = np.asarray(K, float)
    return ((1 - K) ** 2 * Q + K ** 2 * R) / (K * (2 - K))


def step_var(K, Q, R):
    """V(K) = K (Q + 2RK) / (2-K), variance of the tracker's steps (Lemma 9)."""
    K = np.asarray(K, float)
    return K * (Q + 2 * R * K) / (2 - K)


def run_tracker(y, K, a=0.0, x0=None):
    """xhat_t = xhat_{t-1} + K (y_echo_t - xhat_{t-1}), y_echo = (1-a) y + a xhat_{t-1}."""
    xh = np.empty(len(y))
    prev = y[0] if x0 is None else x0
    for t in range(len(y)):
        ye = (1 - a) * y[t] + a * prev
        prev = prev + K * (ye - prev)
        xh[t] = prev
    return xh


def simulate(Q, R, T, rng):
    x = np.cumsum(rng.normal(0, np.sqrt(Q), T))
    y = x + rng.normal(0, np.sqrt(R), T)
    return x, y


def local_level_negloglik(params, series):
    """Exact Gaussian likelihood of the local-level model for a list of series (diffuse init)."""
    q, r = np.exp(params)
    nll = 0.0
    for y in series:
        a, P = y[0], r + 1e7 * 0  # initialise at first observation: P = R
        P = r
        for t in range(1, len(y)):
            P = P + q
            F = P + r
            v = y[t] - a
            nll += 0.5 * (np.log(2 * np.pi * F) + v * v / F)
            Kt = P / F
            a = a + Kt * v
            P = (1 - Kt) * P
    return nll


def fit_local_level(series):
    """ML estimate of (Q, R) from a list of 1-D observation series."""
    v = np.mean([np.var(np.diff(y)) for y in series])
    best = None
    for q0, r0 in [(0.5, 0.25), (0.1, 0.45), (0.9, 0.05)]:
        res = optimize.minimize(local_level_negloglik, np.log([q0 * v + 1e-12, r0 * v + 1e-12]),
                                args=(series,), method="Nelder-Mead",
                                options=dict(xatol=1e-4, fatol=1e-6, maxiter=2000))
        if best is None or res.fun < best.fun:
            best = res
    q, r = np.exp(best.x)
    return float(q), float(r), float(best.fun)


def moment_QR(series):
    """Method-of-moments check: var(dy) = Q + 2R, cov(dy_t, dy_{t-1}) = -R."""
    g0 = np.mean([np.var(np.diff(y)) for y in series])
    g1 = np.mean([np.mean((np.diff(y)[1:] - np.diff(y).mean()) * (np.diff(y)[:-1] - np.diff(y).mean())) for y in series])
    R = -g1
    return float(g0 - 2 * R), float(R)
