"""Trace, travel and Surplus (Sabine, Definition D1) and their multiscale and ensemble forms.

All functions take plain numpy arrays. Nothing here filters or resamples.
"""
import numpy as np


def travel(p):
    """C = sum |p[i+1]-p[i]| (total variation of the sampled trajectory)."""
    p = np.asarray(p, float)
    return float(np.abs(np.diff(p)).sum())


def direct(p):
    """C* = |p[N]-p[0]|."""
    return float(abs(p[-1] - p[0]))


def up_down(p):
    """U = total of rises, D = total of falls."""
    d = np.diff(np.asarray(p, float))
    return float(d[d > 0].sum()), float(-d[d < 0].sum())


def surplus(p):
    """S = C - C*."""
    return travel(p) - direct(p)


def circular_travel(p):
    """Travel of the closed loop p[0..N] -> p[0]. NOT ordinary Surplus: equals C + C*."""
    return travel(p) + direct(p)


def safe_div(a, b):
    """a/b with nan where the denominator is zero (explicit zero handling)."""
    return float(a) / float(b) if b != 0 else float("nan")


def partition_travel(p, idx):
    """C_P for a partition given by sorted sample indices (must contain 0 and N)."""
    return travel(np.asarray(p)[idx])


def dyadic_partition(N, level):
    """Indices 0, 2^level, 2*2^level, ..., with N always appended (first and last kept)."""
    step = 1 << level
    idx = np.arange(0, N + 1, step)
    if idx[-1] != N:
        idx = np.append(idx, N)
    return idx


def retention_curve(p, max_level=None):
    """Nested dyadic retention curve.

    Returns dict with lags (samples), C_P, S_P, eta = S_P/S, loss = S - S_P.
    Partitions are nested (each index set contains the next), so S_P is non-increasing.
    """
    p = np.asarray(p, float)
    N = len(p) - 1
    if max_level is None:
        max_level = int(np.floor(np.log2(max(N, 1))))
    cstar = direct(p)
    S = travel(p) - cstar
    lags, CP = [], []
    for L in range(0, max_level + 1):
        idx = dyadic_partition(N, L)
        lags.append(1 << L)
        CP.append(travel(p[idx]))
    CP = np.array(CP)
    SP = CP - cstar
    eta = SP / S if S != 0 else np.full_like(SP, np.nan)
    return dict(lags=np.array(lags), C_P=CP, S_P=SP, eta=eta, loss=S - SP, S=S, C_star=cstar)


def block_losses(p, idx):
    """Per-block loss of a partition: L_block = C(block) - |net change of block|
    = 2 min(U_block, D_block). Returns (loss array, 2*min(U,D) array)."""
    p = np.asarray(p, float)
    d = np.diff(p)
    cs_abs = np.concatenate([[0.0], np.cumsum(np.abs(d))])
    cs_up = np.concatenate([[0.0], np.cumsum(np.maximum(d, 0))])
    cs_dn = np.concatenate([[0.0], np.cumsum(np.maximum(-d, 0))])
    a, b = idx[:-1], idx[1:]
    C_b = cs_abs[b] - cs_abs[a]
    net = np.abs(p[b] - p[a])
    U_b = cs_up[b] - cs_up[a]
    D_b = cs_dn[b] - cs_dn[a]
    return C_b - net, 2 * np.minimum(U_b, D_b)


def scaling_exponent(lags, eta, lo, hi):
    """Least-squares slope of log eta vs log lag over lo <= lag <= hi. Returns (alpha, n).
    eta ~ lag^(-alpha)."""
    lags = np.asarray(lags, float)
    eta = np.asarray(eta, float)
    m = (lags >= lo) & (lags <= hi) & np.isfinite(eta) & (eta > 0)
    if m.sum() < 3:
        return float("nan"), int(m.sum())
    sl = np.polyfit(np.log(lags[m]), np.log(eta[m]), 1)[0]
    return float(-sl), int(m.sum())


# ---------------------------------------------------------------- ensembles

def ensemble_cancellation(X, w=None):
    """X: (R, N+1) array of R trajectories on a common time grid; w: weights (sum 1).

    Returns dict with
      mean_C      E[C(p_r)]
      C_mean      C(E[p_r])
      L_sync      E[C] - C(E[p])
      J           J(t) = E|dp| - |E dp|      (length N)
      J_alt       2 min(E dp+, E dp-)         (identity check)
      mean_S, S_mean, endpoint_term = E[C*] - C*(mean) >= 0
    so that  E[S] - S(mean) = L_sync - endpoint_term   (always), and
             E[S] - S(mean) = L_sync                    when endpoints are shared (Lemma 5).
    """
    X = np.asarray(X, float)
    R = X.shape[0]
    w = np.full(R, 1.0 / R) if w is None else np.asarray(w, float)
    d = np.diff(X, axis=1)
    Eabs = w @ np.abs(d)
    Ed = w @ d
    J = Eabs - np.abs(Ed)
    J_alt = 2 * np.minimum(w @ np.maximum(d, 0), w @ np.maximum(-d, 0))
    m = w @ X
    Cr = np.abs(d).sum(axis=1)
    cstar_r = np.abs(X[:, -1] - X[:, 0])
    mean_C = float(w @ Cr)
    C_mean = float(np.abs(Ed).sum())
    mean_cs = float(w @ cstar_r)
    cs_mean = float(abs(m[-1] - m[0]))
    return dict(mean_C=mean_C, C_mean=C_mean, L_sync=mean_C - C_mean, J=J, J_alt=J_alt,
                mean_S=mean_C - mean_cs, S_mean=C_mean - cs_mean,
                endpoint_term=mean_cs - cs_mean, mean=m)


def group_decomposition(X, groups):
    """Within/between-group split of the cancellation loss (the 'committee' decomposition).

    With group weights w_g and group means m_g:
      L_total   = E[C] - C(grand mean)
      L_within  = sum_g w_g (E_g[C] - C(m_g))        (cancellation inside groups)
      L_between = sum_g w_g C(m_g) - C(grand mean)   (cancellation between group means)
    L_total = L_within + L_between exactly, and both parts are >= 0 (triangle inequality).
    """
    X = np.asarray(X, float)
    groups = np.asarray(groups)
    tot = ensemble_cancellation(X)
    Lw, Cg = 0.0, 0.0
    out = {}
    for g in np.unique(groups):
        m = groups == g
        wg = m.mean()
        e = ensemble_cancellation(X[m])
        Lw += wg * e["L_sync"]
        Cg += wg * e["C_mean"]
        out[str(g)] = dict(n=int(m.sum()), mean_C=e["mean_C"], C_mean=e["C_mean"])
    return dict(L_total=tot["L_sync"], L_within=Lw, L_between=Cg - tot["C_mean"],
                mean_C=tot["mean_C"], C_grand_mean=tot["C_mean"], groups=out)
