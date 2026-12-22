"""Grouped, nested, leakage-free evaluation utilities."""
import numpy as np

ALPHAS = np.logspace(-2, 4, 13)


def _ridge_fit(X, y, alphas):
    """Closed-form ridge for several penalties. X standardised, y centred. Returns (p, n_alpha) betas."""
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    Uy = U.T @ y
    return Vt.T @ ((s[:, None] / (s[:, None] ** 2 + alphas[None, :] * len(y))) * Uy[:, None])


def _standardise(Xtr, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1.0
    return (Xtr - mu) / sd, (Xte - mu) / sd


def ridge_logo(X, y, groups, alphas=ALPHAS):
    """Leave-one-group-out predictions; the penalty is chosen inside each training fold by
    leave-one-group-out over the remaining groups (nested). Returns (oof predictions, fold train means)."""
    X = np.asarray(X, float); y = np.asarray(y, float)
    ug = np.unique(groups)
    pred = np.empty(len(y)); base = np.empty(len(y))
    for g in ug:
        te = groups == g; tr = ~te
        gtr = groups[tr]
        sse = np.zeros(len(alphas))
        for h in np.unique(gtr):
            v = gtr == h
            Xa, Xv = _standardise(X[tr][~v], X[tr][v])
            ya = y[tr][~v]
            B = _ridge_fit(Xa, ya - ya.mean(), alphas)
            sse += (((Xv @ B) + ya.mean() - y[tr][v][:, None]) ** 2).sum(0)
        a = alphas[sse.argmin()]
        Xa, Xv = _standardise(X[tr], X[te])
        B = _ridge_fit(Xa, y[tr] - y[tr].mean(), np.array([a]))
        pred[te] = (Xv @ B)[:, 0] + y[tr].mean()
        base[te] = y[tr].mean()
    return pred, base


def metrics(y, pred, base, groups):
    y = np.asarray(y, float)
    err = y - pred
    yc = y - _gmean(y, groups)
    pc = pred - _gmean(pred, groups)
    rw = []
    for g in np.unique(groups):
        m = groups == g
        if yc[m].std() > 0 and pc[m].std() > 0:
            rw.append(np.corrcoef(yc[m], pc[m])[0, 1])
    return dict(MAE=float(np.abs(err).mean()), RMSE=float(np.sqrt((err ** 2).mean())),
                R2=float(1 - (err ** 2).sum() / ((y - base) ** 2).sum()),
                R2_within=float(1 - ((yc - pc) ** 2).sum() / (yc ** 2).sum()),
                r_within_mean=float(np.mean(rw)) if rw else np.nan)


def _gmean(v, groups):
    out = np.empty(len(v))
    for g in np.unique(groups):
        m = groups == g
        out[m] = v[m].mean()
    return out


def bootstrap_groups(y, preds, base, groups, n_boot, rng, keys=("R2", "RMSE", "MAE", "R2_within")):
    """Cluster bootstrap over groups of out-of-fold predictions. preds: dict name -> oof prediction.
    Returns dict name -> dict key -> array(n_boot)."""
    ug = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in ug}
    out = {k: {m: np.empty(n_boot) for m in keys} for k in preds}
    for b in range(n_boot):
        gs = rng.choice(ug, len(ug), replace=True)
        ii = np.concatenate([idx[g] for g in gs])
        gg = np.concatenate([np.full(len(idx[g]), j) for j, g in enumerate(gs)])
        for k, p in preds.items():
            m = metrics(y[ii], p[ii], base[ii], gg)
            for key in keys:
                out[k][key][b] = m[key]
    return out
