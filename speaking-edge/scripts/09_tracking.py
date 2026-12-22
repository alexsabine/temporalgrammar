"""Slow and fast structures (plan P8): tracking of a slow physical target from acoustic-derived
observations; validation of the random-walk-plus-noise assumptions; prospective prediction;
Gaussian transfer entropy with circular-shift surrogates."""
import os, sys
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from speaking_edge import tracking as tr, surplus as sp, MASTER_SEED
from speaking_edge.models import ridge_logo, metrics, bootstrap_groups
from speaking_edge.features import family_columns

RES = os.path.join(os.path.dirname(__file__), "..", "results")
rng = np.random.default_rng(MASTER_SEED + 9)
T = pd.read_csv(f"{RES}/lab_waves.csv")
Fe = pd.read_csv(f"{RES}/lab_event_features_F.csv")
c, w, s = family_columns(Fe.columns)
g = T.record.values
recs = np.unique(g)
KGRID = np.round(np.linspace(0.02, 1.0, 50), 3)
track_rows, assum_rows, kcurve = [], [], []

for tg in ("H2", "severity"):
    x_all = T[tg].values
    obs = {}
    for name, cols in (("M1_conventional", c), ("M3_conv_plus_surplus", c + s)):
        obs[name], _ = ridge_logo(Fe[cols].values, x_all, g)
    for name, y_all in obs.items():
        xs = {r: x_all[g == r] for r in recs}
        ys = {r: y_all[g == r] for r in recs}
        # ---------- assumption checks (pooled over records)
        dx = np.concatenate([np.diff(xs[r]) for r in recs])
        v = np.concatenate([ys[r] - xs[r] for r in recs])
        ac = lambda z: np.mean([np.corrcoef(zz[1:], zz[:-1])[0, 1] for zz in z])
        assum_rows.append(dict(target=tg, obs=name,
                               x_lag1_autocorr=ac([xs[r] for r in recs]), dx_lag1_autocorr=ac([np.diff(xs[r]) for r in recs]),
                               v_lag1_autocorr=ac([ys[r] - xs[r] for r in recs]),
                               corr_v_x_within=np.mean([np.corrcoef(ys[r] - xs[r], xs[r])[0, 1] for r in recs]),
                               v_record_bias_sd=np.std([np.mean(ys[r] - xs[r]) for r in recs]), v_within_sd=np.mean([np.std(ys[r] - xs[r]) for r in recs]),
                               dx_kurtosis=stats.kurtosis(dx), v_kurtosis=stats.kurtosis(v),
                               note="random walk implies dx_lag1_autocorr = 0; white x around a fixed level implies -0.5"))
        for r in recs:
            tr_recs = [q for q in recs if q != r]
            # (i) unsupervised: ML local-level fit to the acoustic observation series of the training records
            Qml, Rml, _ = tr.fit_local_level([ys[q] for q in tr_recs])
            # (ii) supervised: true drift variance and observation-error variance (within record) in training records
            Qs = float(np.mean([np.var(np.diff(xs[q])) for q in tr_recs]))
            Rs = float(np.mean([np.var(ys[q] - xs[q]) for q in tr_recs]))
            x, y = xs[r], ys[r]
            mse = np.array([np.mean((tr.run_tracker(y, K)[5:] - x[5:]) ** 2) for K in KGRID])
            stepv = np.array([np.var(np.diff(tr.run_tracker(y, K)[5:])) for K in KGRID])
            Kml, Ks = tr.k_star(Qml, Rml), tr.k_star(Qs, Rs)
            f = lambda K: float(np.mean((tr.run_tracker(y, K)[5:] - x[5:]) ** 2))
            expanding = np.cumsum(y) / np.arange(1, len(y) + 1)
            # AR(1)-around-level Kalman filter with parameters from training records
            phi = float(np.mean([np.corrcoef(xs[q][1:], xs[q][:-1])[0, 1] for q in tr_recs]))
            sig2 = float(np.mean([np.var(xs[q]) for q in tr_recs])); q_ar = sig2 * (1 - phi ** 2)
            mu = y[0]; a_, P = 0.0, sig2; xa = np.empty(len(y)); m_run = y[0]
            for t in range(len(y)):
                m_run = m_run + (y[t] - m_run) / (t + 1)             # running level (uses only past and present y)
                a_, P = phi * a_, phi ** 2 * P + q_ar
                Kt = P / (P + Rs); a_ = a_ + Kt * (y[t] - m_run - a_); P = (1 - Kt) * P
                xa[t] = m_run + a_
            # tracker Surplus / travel against the world's
            xh = tr.run_tracker(y, Ks)
            track_rows.append(dict(target=tg, obs=name, record=r, n=len(x), Q_ml=Qml, R_ml=Rml, K_star_ml=Kml, Q_sup=Qs, R_sup=Rs, K_star_sup=Ks,
                                   K_best_empirical=KGRID[mse.argmin()], mse_raw_y=f(1.0), mse_K_star_ml=f(Kml), mse_K_star_sup=f(Ks),
                                   mse_K_best=mse.min(), mse_expanding_mean=float(np.mean((expanding[5:] - x[5:]) ** 2)),
                                   mse_ar1_filter=float(np.mean((xa[5:] - x[5:]) ** 2)), var_x=float(np.var(x[5:])),
                                   step_var_world=float(np.var(np.diff(x[5:]))), step_var_tracker_at_K_star_sup=float(np.var(np.diff(xh[5:]))),
                                   K_equal_step_var=float(np.interp(np.var(np.diff(x[5:])), stepv, KGRID)) if stepv.max() >= np.var(np.diff(x[5:])) else np.nan,
                                   travel_ratio_at_K_star=sp.travel(xh[5:]) / sp.travel(x[5:]), phi_train=phi))
            kcurve += [dict(target=tg, obs=name, record=r, K=K, mse=m, step_var=sv) for K, m, sv in zip(KGRID, mse, stepv)]
TR = pd.DataFrame(track_rows); TR.to_csv(f"{RES}/tracking_by_record.csv", index=False)
pd.DataFrame(assum_rows).to_csv(f"{RES}/tracking_assumptions.csv", index=False)
pd.DataFrame(kcurve).to_csv(f"{RES}/tracking_gain_curves.csv", index=False)
pd.set_option("display.width", 250)
print(pd.DataFrame(assum_rows).drop(columns="note").round(3).to_string())
cols = ["K_star_ml", "K_star_sup", "K_best_empirical", "K_equal_step_var", "mse_raw_y", "mse_K_star_ml", "mse_K_star_sup", "mse_K_best",
        "mse_expanding_mean", "mse_ar1_filter", "var_x", "step_var_world", "step_var_tracker_at_K_star_sup", "travel_ratio_at_K_star"]
print(TR.groupby(["target", "obs"])[cols].mean().T.to_string())

# ------------------------------------------------------------------ prospective prediction
LAGS = 3
fc_rows, oofs = [], {}
for tg in ("severity", "H2", "severity_energy"):
    for h in range(0, 6):
        rowsX = []
        for r in recs:
            d = T[g == r].reset_index(); f = Fe[g == r].reset_index(drop=True)
            wv = d.wave.values; x = d[tg].values
            for t in range(len(d)):
                # event t is the last acoustic event available; target is wave t+h (h=0: nowcast of the wave whose crest transit event t covers)
                if t + h >= len(d) or wv[t + h] - wv[t] != h:
                    continue
                last_known = t if h > 0 else t - 1          # most recent target value measured before the forecast is issued
                if last_known - LAGS + 1 < 0 or wv[last_known] - wv[last_known - LAGS + 1] != LAGS - 1:
                    continue
                rowsX.append((r, x[t + h], *x[last_known - LAGS + 1: last_known + 1], d["index"][t]))
        A = np.array(rowsX)
        rr, yv, H, idx = A[:, 0].astype(int), A[:, 1], A[:, 2:2 + LAGS], A[:, -1].astype(int)
        sets = dict(history=H, conv=Fe[c].values[idx], conv_surplus=Fe[c + s].values[idx],
                    history_conv=np.hstack([H, Fe[c].values[idx]]), history_conv_surplus=np.hstack([H, Fe[c + s].values[idx]]),
                    history_surplus=np.hstack([H, Fe[s].values[idx]]))
        preds = {}
        for name, X in sets.items():
            p, base = ridge_logo(X, yv, rr)
            preds[name] = p
            fc_rows.append(dict(target=tg, horizon=h, features=name, n=len(yv), **metrics(yv, p, base, rr)))
        B = bootstrap_groups(yv, preds, base, rr, 1000, rng, keys=("R2", "R2_within"))
        for a, b in (("history_conv", "history"), ("history_conv_surplus", "history_conv"), ("history_surplus", "history")):
            for key in ("R2", "R2_within"):
                dlt = B[a][key] - B[b][key]
                fc_rows.append(dict(target=tg, horizon=h, features=f"DELTA {a} - {b}", n=len(yv), metric=key,
                                    delta=metrics(yv, preds[a], base, rr)[key] - metrics(yv, preds[b], base, rr)[key],
                                    lo=np.percentile(dlt, 2.5), hi=np.percentile(dlt, 97.5)))
FC = pd.DataFrame(fc_rows); FC.to_csv(f"{RES}/forecast_horizons.csv", index=False)
print(FC[FC.metric.isna()].pivot_table(index=["target", "features"], columns="horizon", values="R2_within").round(3).to_string())
print(FC[FC.metric.isna()].pivot_table(index=["target", "features"], columns="horizon", values="R2").round(3).to_string())
print(FC[FC.metric.notna() & (FC.target == "severity")][["horizon", "features", "metric", "delta", "lo", "hi"]].round(3).to_string())


# ------------------------------------------------------------------ Gaussian transfer entropy, within-record centred
def resid_var(yv, X):
    X = np.column_stack([np.ones(len(yv)), X]); b = np.linalg.lstsq(X, yv, rcond=None)[0]
    return np.mean((yv - X @ b) ** 2)


def te(src, dst, shift_rng=None):
    """TE(src -> dst) in nats under a linear-Gaussian model with 2 lags of dst and 1 lag of src; series centred per record."""
    Y, P, A = [], [], []
    for r in recs:
        m = g == r
        a = src[m] - src[m].mean(); x = dst[m] - dst[m].mean()
        if shift_rng is not None:
            a = np.roll(a, shift_rng.integers(5, len(a) - 5))
        Y.append(x[2:]); P.append(np.column_stack([x[1:-1], x[:-2]])); A.append(a[1:-1])
    Y, P, A = np.concatenate(Y), np.vstack(P), np.concatenate(A)
    return 0.5 * np.log(resid_var(Y, P) / resid_var(Y, np.column_stack([P, A])))


te_rows = []
ACOU = ["c_log_rms", "c_spec_centroid", "c_env_kurtosis", "s_log_S_rate", "s_log_S_over_rms_rate", "s_rice_ratio", "s_alpha_coarse", "s_sub_S_cv"]
for tg in ("severity", "H2", "H1"):
    for a in ACOU:
        for direction in ("acoustic->wave", "wave->acoustic"):
            src, dst = (Fe[a].values, T[tg].values) if direction == "acoustic->wave" else (T[tg].values, Fe[a].values)
            obs = te(src, dst)
            null = np.array([te(src, dst, rng) for _ in range(999)])
            te_rows.append(dict(target=tg, acoustic=a, direction=direction, TE_nats=obs, null_mean=null.mean(), null_q95=np.quantile(null, .95),
                                p=(np.sum(null >= obs) + 1) / 1000))
TE = pd.DataFrame(te_rows); TE.to_csv(f"{RES}/transfer_entropy.csv", index=False)
print(TE.round(4).to_string())
