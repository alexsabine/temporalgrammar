"""PRIMARY TEST (plan P6, P7): does Surplus add out-of-sample information about independently
measured breaking severity beyond conventional acoustic features?  Leave-one-record-out throughout."""
import json, os, sys, time
import numpy as np, pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from joblib import Parallel, delayed
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from speaking_edge import MASTER_SEED
from speaking_edge.models import ridge_logo, metrics, bootstrap_groups
from speaking_edge.features import family_columns

RES = os.path.join(os.path.dirname(__file__), "..", "results")
COND = sys.argv[1] if len(sys.argv) > 1 else "F"
NBOOT, NPERM = 2000, 499
rng = np.random.default_rng(MASTER_SEED + 8)
T = pd.read_csv(f"{RES}/lab_waves.csv")
Fe = pd.read_csv(f"{RES}/lab_event_features_{COND}.csv")
assert (T.record.values == Fe.record.values).all() and (T.wave.values == Fe.wave.values).all()
c, w, s = family_columns(Fe.columns)
Fe = Fe.fillna(Fe.median(numeric_only=True))
MODELS = dict(M1_conventional=c, M2_surplus=s, M3_conv_plus_surplus=c + s, M4_conv_plus_wavelet=c + w, M5_all=c + w + s)
TARGETS = ["severity", "severity_energy", "dH", "dE", "H2", "H1"]
g = T.record.values
rows, oof = [], {}
t0 = time.time()

for tg in TARGETS:
    y = T[tg].values
    preds = {}
    for name, cols in MODELS.items():
        p, base = ridge_logo(Fe[cols].values, y, g)
        preds[name] = p
        rows.append(dict(target=tg, estimator="ridge", model=name, n_features=len(cols), **metrics(y, p, base, g)))
    for name, cols in MODELS.items():
        p = np.empty(len(y))
        for gg in np.unique(g):
            te = g == gg
            rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.33, random_state=MASTER_SEED, n_jobs=4)
            rf.fit(Fe[cols].values[~te], y[~te])
            p[te] = rf.predict(Fe[cols].values[te])
        preds["rf_" + name] = p
        rows.append(dict(target=tg, estimator="random_forest", model=name, n_features=len(cols), **metrics(y, p, base, g)))
    oof[tg] = (y, preds, base)
    print(tg, time.time() - t0, flush=True)
R = pd.DataFrame(rows)

# ---- cluster bootstrap over records: CIs and incremental contrasts
boot_rows = []
CONTRASTS = [("M3_conv_plus_surplus", "M1_conventional"), ("M5_all", "M4_conv_plus_wavelet"),
             ("M4_conv_plus_wavelet", "M1_conventional"), ("M2_surplus", "M1_conventional")]
for tg in TARGETS:
    y, preds, base = oof[tg]
    B = bootstrap_groups(y, preds, base, g, NBOOT, rng)
    for name in preds:
        for key in ("R2", "RMSE", "MAE", "R2_within"):
            lo, hi = np.percentile(B[name][key], [2.5, 97.5])
            m = (R.target == tg) & (R.model == name.replace("rf_", "")) & (R.estimator == ("random_forest" if name.startswith("rf_") else "ridge"))
            R.loc[m, key + "_lo"] = lo; R.loc[m, key + "_hi"] = hi
    for pre in ("", "rf_"):
        for a, b in CONTRASTS:
            ma = metrics(y, preds[pre + a], base, g); mb = metrics(y, preds[pre + b], base, g)
            for key in ("R2", "RMSE", "R2_within"):
                d = B[pre + a][key] - B[pre + b][key]
                boot_rows.append(dict(target=tg, estimator="random_forest" if pre else "ridge", contrast=f"{a} - {b}", metric=key,
                                      delta=ma[key] - mb[key], lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5),
                                      frac_boot_gt0=float((d > 0).mean())))
Bd = pd.DataFrame(boot_rows)


# ---- permutation of the Surplus block (ridge, refit each time)
def perm_delta(tg, seed, within):
    r = np.random.default_rng([MASTER_SEED, 8, seed])
    y = T[tg].values
    S = Fe[s].values.copy()
    if within:
        for gg in np.unique(g):
            ii = np.flatnonzero(g == gg)
            S[ii] = S[r.permutation(ii)]
    else:
        S = S[r.permutation(len(S))]
    X = np.hstack([Fe[c].values, S])
    p, base = ridge_logo(X, y, g)
    m = metrics(y, p, base, g)
    return m["R2"], m["R2_within"], m["RMSE"]


perm_rows = []
for tg in ["severity", "severity_energy"]:
    y, preds, base = oof[tg]
    m3 = metrics(y, preds["M3_conv_plus_surplus"], base, g)
    for within in (True, False):
        null = np.array(Parallel(n_jobs=4)(delayed(perm_delta)(tg, k, within) for k in range(NPERM)))
        for j, key in enumerate(("R2", "R2_within", "RMSE")):
            obs = m3[key]
            ge = (null[:, j] >= obs).sum() if key != "RMSE" else (null[:, j] <= obs).sum()
            perm_rows.append(dict(target=tg, permutation="within_record" if within else "global", metric=key, observed_M3=obs,
                                  null_mean=null[:, j].mean(), null_q025=np.percentile(null[:, j], 2.5),
                                  null_q975=np.percentile(null[:, j], 97.5), p_one_sided=(ge + 1) / (NPERM + 1)))
    print("perm", tg, time.time() - t0, flush=True)
P = pd.DataFrame(perm_rows)

# ---- redundancy: how well do conventional features predict each Surplus feature out of sample? (plan P7)
red = []
for col in s:
    p, base = ridge_logo(Fe[c].values, Fe[col].values, g)
    m = metrics(Fe[col].values, p, base, g)
    red.append(dict(surplus_feature=col, R2_from_conventional=m["R2"], R2_within_from_conventional=m["R2_within"]))
# the analytic Gaussian link: log S_rate vs log(rms * spectral second moment)
ana = Fe["c_log_rms"] + np.log(Fe["c_spec_m2"])
red.append(dict(surplus_feature="corr(log_S_rate, log_rms+log_m2)", R2_from_conventional=np.corrcoef(ana, Fe["s_log_S_rate"])[0, 1] ** 2,
                R2_within_from_conventional=np.nan))
Rd = pd.DataFrame(red)

# ---- surrogate control: Surplus features recomputed on surrogates of every event
sur_rows = []
sp_path = f"{RES}/lab_event_surplus_features_surrogates.csv"
if COND == "F" and os.path.exists(sp_path):
    Su = pd.read_csv(sp_path, index_col=0)
    for kind in ("iaaft", "phase", "shuffle"):
        cols = [f"{kind}__{k}" for k in s]
        X = Su[cols].fillna(Su[cols].median()).values
        for tg in ("severity", "severity_energy"):
            y = T[tg].values
            p, base = ridge_logo(X, y, g)
            sur_rows.append(dict(target=tg, features=f"M2 Surplus features of {kind} surrogates", **metrics(y, p, base, g)))
            p, base = ridge_logo(np.hstack([Fe[c].values, X]), y, g)
            sur_rows.append(dict(target=tg, features=f"M3 with Surplus features of {kind} surrogates", **metrics(y, p, base, g)))

# ---- record level (n = 12): descriptive only
rec = pd.read_csv(f"{RES}/lab_records.csv")
Fm = Fe.groupby("record").mean(numeric_only=True)
single = ["c_log_rms", "c_spec_centroid", "c_env_kurtosis", "s_log_S_rate", "s_log_S_over_rms_rate", "s_rice_ratio",
          "s_alpha_fine", "s_alpha_coarse", "s_log_eta_64", "s_sub_S_cv", "w_burst_fraction"]
rl = []
for col in single:
    x = Fm[col].values; yv = rec.severity_record.values
    rho, p = stats.spearmanr(x, yv)
    pr = np.empty(12)
    for k in range(12):
        m = np.arange(12) != k
        b = np.polyfit(x[m], yv[m], 1); pr[k] = np.polyval(b, x[k])
    base = np.array([yv[np.arange(12) != k].mean() for k in range(12)])
    rl.append(dict(feature=col, spearman=rho, p=p, loo_R2=1 - ((yv - pr) ** 2).sum() / ((yv - base) ** 2).sum()))
Rl = pd.DataFrame(rl)

sfx = "" if COND == "F" else "_" + COND
R.to_csv(f"{RES}/prediction_models{sfx}.csv", index=False)
Bd.to_csv(f"{RES}/prediction_contrasts{sfx}.csv", index=False)
P.to_csv(f"{RES}/prediction_permutation{sfx}.csv", index=False)
Rd.to_csv(f"{RES}/surplus_redundancy{sfx}.csv", index=False)
Rl.to_csv(f"{RES}/record_level_descriptive{sfx}.csv", index=False)
if sur_rows:
    pd.DataFrame(sur_rows).to_csv(f"{RES}/prediction_surrogate_control.csv", index=False)
O = T[["record", "wave"] + TARGETS].copy()
for tg in TARGETS:
    for name, p in oof[tg][1].items():
        O[f"pred__{tg}__{name}"] = p
O.to_csv(f"{RES}/prediction_oof{sfx}.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
print(R[["target", "estimator", "model", "n_features", "MAE", "RMSE", "R2", "R2_lo", "R2_hi", "R2_within", "R2_within_lo", "R2_within_hi", "r_within_mean"]].round(3).to_string())
print(Bd[Bd.target.isin(["severity", "severity_energy"])].round(4).to_string())
print(P.round(4).to_string()); print(Rd.round(3).to_string()); print(Rl.round(3).to_string())
if sur_rows: print(pd.DataFrame(sur_rows).round(3).to_string())
