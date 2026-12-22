"""Surrogate tests of sensitivity to temporal organisation (plan P4).
Types: B shuffle, C phase-randomised, D IAAFT, E block-shuffled (2 ms and 100 ms blocks).
199 surrogates per event, 5 seeded events per record (60 events), condition F.
Also one IAAFT and one phase-randomised surrogate of EVERY event, with Surplus features recomputed,
for the 'does prediction survive?' control used by script 08."""
import os, sys, time
import numpy as np, pandas as pd
from scipy import signal, stats
from joblib import Parallel, delayed
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from speaking_edge import io, dsp, surplus as sp, surrogates as sg, features, MASTER_SEED

RES = os.path.join(os.path.dirname(__file__), "..", "results")
FS = io.LAB_FS_H
NSUR = 199
EV_PER_REC = 5
tw = pd.read_csv(f"{RES}/lab_waves.csv")
rng0 = np.random.default_rng(MASTER_SEED + 6)
chosen = {i: np.sort(rng0.choice(np.where(tw.record == i)[0], EV_PER_REC, replace=False)) for i in io.LAB_IDS}


def statistics(x):
    d = np.diff(x)
    C = np.abs(d).sum()
    cs = abs(x[-1] - x[0])
    rc = sp.retention_curve(x, max_level=10)
    env = np.abs(signal.hilbert(x))
    above = env > 3 * np.median(env)
    runs = np.diff(np.flatnonzero(np.diff(np.concatenate([[0], above.astype(int), [0]]))))[::2]
    idx = np.linspace(0, len(x) - 1, 33).astype(int)
    loss, _ = sp.block_losses(x, idx)
    return dict(S=C - cs, C_circular=C + cs, C_star=cs, eta_4=rc["eta"][2], eta_64=rc["eta"][6], eta_1024=rc["eta"][10],
                alpha_fine=sp.scaling_exponent(rc["lags"], rc["eta"], 1, 8)[0],
                alpha_coarse=sp.scaling_exponent(rc["lags"], rc["eta"], 32, 1024)[0],
                rice_ratio=np.mean(np.abs(d)) / (np.sqrt(2 / np.pi) * np.sqrt(np.mean(d ** 2))),
                sub_S_cv=loss.std() / loss.mean(), burst_fraction=above.mean(),
                burst_mean_dur_ms=1000 * (runs.mean() / FS if len(runs) else 0.0),
                env_kurtosis=stats.kurtosis(env), kurtosis=stats.kurtosis(x))


GEN = dict(shuffle=lambda x, r: sg.shuffle(x, r), phase=lambda x, r: sg.phase_randomised(x, r),
           iaaft=lambda x, r: sg.iaaft(x, r), block_2ms=lambda x, r: sg.block_shuffle(x, r, 38),
           block_100ms=lambda x, r: sg.block_shuffle(x, r, 1900))


def one_event(gi, x):
    rng = np.random.default_rng([MASTER_SEED, 6, int(gi)])
    obs = statistics(x)
    amp = np.abs(np.fft.rfft(x))
    out, ver = [], []
    for name, g in GEN.items():
        vals, spec_err, dist_err = [], [], []
        for _ in range(NSUR):
            y = g(x, rng)
            vals.append(statistics(y))
            spec_err.append(np.sqrt(np.mean((np.abs(np.fft.rfft(y)) - amp) ** 2) / np.mean(amp ** 2)))
            dist_err.append(np.abs(np.sort(y) - np.sort(x)).max() / x.std())
        V = pd.DataFrame(vals)
        for k, o in obs.items():
            out.append(dict(event=gi, surrogate=name, stat=k, observed=o, sur_mean=V[k].mean(), sur_sd=V[k].std(),
                            sur_q025=V[k].quantile(.025), sur_q975=V[k].quantile(.975),
                            z=(o - V[k].mean()) / V[k].std() if V[k].std() > 0 else np.nan, p=sg.rank_p(o, V[k].values)))
        ver.append(dict(event=gi, surrogate=name, spectrum_rel_rms_err_max=max(spec_err), amplitude_dist_err_max=max(dist_err)))
    return out, ver


def one_feature(gi, x):
    rng = np.random.default_rng([MASTER_SEED, 66, int(gi)])
    r = {}
    for name in ("iaaft", "phase", "shuffle"):
        y = GEN[name](x, rng)
        f = features.surplus_features(y, FS)
        r.update({f"{name}__s_{k}": v for k, v in f.items()})
    return dict(gi=gi, **r)


if __name__ == "__main__":
    t0 = time.time()
    jobs, alljobs = [], []
    for i in io.LAB_IDS:
        F = dsp.highpass(io.load_lab(i)["h"], FS)
        t = tw[tw.record == i]
        for gi, s, n in zip(t.index, t.start_sample, t.n_samples):
            x = F[s: s + n + 1].copy()
            alljobs.append((gi, x))
            if gi in chosen[i]:
                jobs.append((gi, x))
    res = Parallel(n_jobs=4)(delayed(one_event)(gi, x) for gi, x in jobs)
    T = pd.DataFrame([r for o, _ in res for r in o])
    V = pd.DataFrame([r for _, v in res for r in v])
    T["record"] = tw.record.reindex(T.event).values
    T.to_csv(f"{RES}/surrogate_tests.csv", index=False)
    V.to_csv(f"{RES}/surrogate_verification.csv", index=False)
    summ = T.groupby(["surrogate", "stat"]).agg(median_z=("z", "median"), frac_p_lt_05=("p", lambda p: (p < 0.05).mean()),
                                              median_ratio=("observed", "median"), n=("p", "size")).reset_index()
    rat = T.assign(ratio=T.observed / T.sur_mean).groupby(["surrogate", "stat"]).ratio.median().reset_index()
    summ["median_ratio"] = rat.ratio.values
    summ.to_csv(f"{RES}/surrogate_summary.csv", index=False)
    pd.set_option("display.width", 200); pd.set_option("display.max_rows", 200)
    print(summ.round(3).to_string())
    print(V.groupby("surrogate").max().round(5))
    print("elapsed", time.time() - t0, flush=True)
    feats = Parallel(n_jobs=4)(delayed(one_feature)(gi, x) for gi, x in alljobs)
    pd.DataFrame(feats).set_index("gi").sort_index().to_csv(f"{RES}/lab_event_surplus_features_surrogates.csv")
    print("done", time.time() - t0)
