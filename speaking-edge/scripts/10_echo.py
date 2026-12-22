"""Recursive echo (plan P9; manuscript Lemma 11). Synthetic verification first, then the same
numerical intervention applied to a real acoustic-derived observation stream.
The echo is an artificial intervention on the tracker. Nothing here says the ocean echoes."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from speaking_edge import tracking as tr, surplus as sp, MASTER_SEED
from speaking_edge.models import ridge_logo
from speaking_edge.features import family_columns

RES = os.path.join(os.path.dirname(__file__), "..", "results")
rng = np.random.default_rng(MASTER_SEED + 10)
AS = np.round(np.concatenate([np.arange(0, 0.95, 0.05), [0.95, 0.97, 0.99]]), 2)
rows = []
# ---------------------------------------------------------------- synthetic
NT = 400_000
for rho in (0.1, 1.0, 10.0, 100.0):
    Q, R = rho, 1.0
    Ks = tr.k_star(Q, R)
    x, y = tr.simulate(Q, R, NT, rng)
    for a in AS:
        for policy in ("fixed_K_star", "compensated"):
            K = Ks if policy == "fixed_K_star" else min(1.0, Ks / (1 - a))
            xh = tr.run_tracker(y, K, a=a)
            Keff = K * (1 - a)
            sl = slice(2000, None)
            rows.append(dict(kind="synthetic", rho=rho, a=a, policy=policy, K=K, K_eff=Keff, K_star=Ks, a_star=1 - Ks,
                             mse=float(np.mean((xh[sl] - x[sl]) ** 2)), mse_theory=float(tr.err_var(Keff, Q, R)),
                             mse_min_theory=float(tr.err_var(Ks, Q, R)),
                             step_var=float(np.var(np.diff(xh[sl]))), step_var_theory=float(tr.step_var(Keff, Q, R)), Q=Q, R=R,
                             travel_ratio=sp.travel(xh[sl]) / sp.travel(x[sl]),
                             pathwise_equiv_err=float(np.abs(xh - tr.run_tracker(y, Keff)).max())))
S = pd.DataFrame(rows)
S["rel_err_mse"] = S.mse / S.mse_theory - 1
print("synthetic: max |mse/theory - 1| =", S.rel_err_mse.abs().max(), " max pathwise error =", S.pathwise_equiv_err.max())
chk = S[S.policy == "compensated"].assign(excess=lambda d: d.mse_theory / d.mse_min_theory)
for rho, d in chk.groupby("rho"):
    ok = d[d.a <= d.a_star + 1e-9].excess.max(); bad = d[d.a > d.a_star + 1e-9].excess.min()
    print(f"rho={rho}: a*={d.a_star.iloc[0]:.3f}; max excess for a<=a* = {ok:.6f}; min excess for a>a* = {bad:.4f}")

# ---------------------------------------------------------------- real acoustic-derived stream
T = pd.read_csv(f"{RES}/lab_waves.csv")
Fe = pd.read_csv(f"{RES}/lab_event_features_F.csv")
c, w, s = family_columns(Fe.columns)
g = T.record.values
recs = np.unique(g)
real = []
for tg in ("H2", "severity"):
    x_all = T[tg].values
    y_all, _ = ridge_logo(Fe[c + s].values, x_all, g)
    for r in recs:
        trn = [q for q in recs if q != r]
        Q = float(np.mean([np.var(np.diff(x_all[g == q])) for q in trn]))
        R = float(np.mean([np.var((y_all - x_all)[g == q]) for q in trn]))
        Ks = tr.k_star(Q, R)
        x, y = x_all[g == r], y_all[g == r]
        for a in AS:
            for policy in ("fixed_K_star", "compensated"):
                K = Ks if policy == "fixed_K_star" else min(1.0, Ks / (1 - a))
                xh = tr.run_tracker(y, K, a=a)
                real.append(dict(kind="real", target=tg, record=r, a=a, policy=policy, K=K, K_eff=K * (1 - a), K_star=Ks, a_star=1 - Ks,
                                 mse=float(np.mean((xh[5:] - x[5:]) ** 2)), mse_theory=float(tr.err_var(K * (1 - a), Q, R)),
                                 var_x=float(np.var(x)), Q=Q, R=R,
                                 step_var=float(np.var(np.diff(xh[5:]))), step_var_world=float(np.var(np.diff(x[5:]))),
                                 travel_ratio=sp.travel(xh[5:]) / sp.travel(x[5:]),
                                 # responsiveness: regression slope of tracker steps on the world's concurrent steps
                                 responsiveness=float(np.polyfit(np.diff(x[5:]), np.diff(xh[5:]), 1)[0])))
Rl = pd.DataFrame(real)
pd.concat([S, Rl]).to_csv(f"{RES}/echo.csv", index=False)
m = Rl.groupby(["target", "policy", "a"])[["mse", "mse_theory", "travel_ratio", "responsiveness", "K_star", "var_x"]].mean().reset_index()
m.to_csv(f"{RES}/echo_real_summary.csv", index=False)
pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)
print(m[m.a.isin([0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99])].to_string())
# diagnostic value of travel/Surplus: correlation across (a) between loss of responsiveness and travel ratio
d = Rl[Rl.policy == "fixed_K_star"]
print("corr(travel_ratio, responsiveness) across echo levels, real stream:", np.corrcoef(d.travel_ratio, d.responsiveness)[0, 1])
