"""Lake George field records (plan P10). No before/after probe pair exists in the field, so there is
NO independent breaking-severity target here. The independent targets are properties of the
individual wave passing the gauge (height, period, steepness), taken from the wave record alone.
Gain is unknown and may differ between records: the principal feature set is gain-invariant.
Laboratory signals are resampled to 8 kHz so that sample-lag features mean the same thing."""
import os, sys
import numpy as np, pandas as pd
from scipy import signal, stats
from joblib import Parallel, delayed
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from speaking_edge import io, dsp, events, features, surplus as sp, MASTER_SEED
from speaking_edge.models import ridge_logo, metrics, bootstrap_groups

RES = os.path.join(os.path.dirname(__file__), "..", "results")
FS = io.FIELD_FS_H
G = 9.81
WIN = int(1.0 * FS)
rng = np.random.default_rng(MASTER_SEED + 11)
GAIN_DEP = ("log_rms", "log_energy", "log_peak", "log_band_", "log_S_rate")
gain_free = lambda cols: [c for c in cols if not any(k in c for k in GAIN_DEP)]


def field_record(fid):
    d = io.load_field(fid)
    h, w = d["h"], d["w"]
    if abs(len(h) / FS - len(w) / io.FIELD_FS_W) > 10:
        return None, dict(record=fid, excluded="hydrophone and wave durations differ by more than 10 s")
    clip = np.abs(h) >= 32760
    F = dsp.highpass(h - h.mean(), FS)
    e = int(FS)
    rc = sp.retention_curve(F[e:-e], max_level=14)
    ret = pd.DataFrame(dict(site="field", record=fid, lag=rc["lags"], tau_s=rc["lags"] / FS, eta=rc["eta"]))
    up, cr, H, T, E = dsp.waves(w, fs=io.FIELD_FS_W, up=8)
    rows = []
    for k in range(len(up) - 1):
        # Fixed-length window (1 s, centred on the crest) so that no feature can encode the wave period
        # through the window length. (A first run used the whole wave period as the window; steepness
        # depends on T, and duration-dependent features leaked it. That run is superseded; see DEVIATIONS.md.)
        s0 = int(cr[k] * FS) - WIN // 2; s1 = s0 + WIN
        if not (1.0 <= T[k] <= 6.0) or H[k] < 0.02 or s0 < e or s1 > len(F) - e:
            continue
        if clip[s0:s1].any():
            continue
        x = F[s0: s1 + 1]
        rows.append(dict(record=fid, wave=k, t_s=up[k], H=H[k], T=T[k], steepness=H[k] * np.pi / (G * T[k] ** 2 / (2 * np.pi)),
                         **features.all_features(x, FS)))
    meta = dict(record=fid, excluded="", n_waves=len(rows), Hs=4 * w.std(), clip_fraction=float(clip.mean()), counts_sd=float(F.std()),
                Tz=float(np.mean(T)))
    return (pd.DataFrame(rows), ret), meta


def lab_record_8k(i):
    h = io.load_lab(i)["h"]
    h8 = signal.resample_poly(dsp.detrend(h), 8, 19)          # 19 kHz -> 8 kHz with FIR anti-aliasing
    F = dsp.highpass(h8, FS)
    e = int(FS)
    rc = sp.retention_curve(F[e:-e], max_level=14)
    ret = pd.DataFrame(dict(site="lab", record=f"{i:02d}", lag=rc["lags"], tau_s=rc["lags"] / FS, eta=rc["eta"]))
    wv, meta = events.lab_waves(i)
    s, n = events.event_slices(wv["t_crest"], meta["T"], FS)
    rows = [dict(record=i, wave=int(wv["wave"][k]), **features.all_features(F[s[k]: s[k] + n + 1], FS)) for k in range(len(s))]
    return pd.DataFrame(rows), ret


if __name__ == "__main__":
    out = Parallel(n_jobs=4)(delayed(field_record)(f) for f in io.field_ids())
    metas = pd.DataFrame([m for _, m in out]); metas.to_csv(f"{RES}/field_records.csv", index=False)
    Ff = pd.concat([o[0] for o, _ in out if o is not None], ignore_index=True)
    Rf = pd.concat([o[1] for o, _ in out if o is not None])
    lab = Parallel(n_jobs=4)(delayed(lab_record_8k)(i) for i in io.LAB_IDS)
    Fl = pd.concat([a for a, _ in lab], ignore_index=True); Rl = pd.concat([b for _, b in lab])
    Ff.to_csv(f"{RES}/field_event_features.csv.gz", index=False)
    Fl.to_csv(f"{RES}/lab_event_features_8k.csv", index=False)
    pd.concat([Rf, Rl]).to_csv(f"{RES}/retention_lab_vs_field_8k.csv", index=False)
    print(metas.to_string())

    c, w_, s = features.family_columns(Ff.columns)
    Ff = Ff.fillna(Ff.median(numeric_only=True)); Fl = Fl.fillna(Fl.median(numeric_only=True))
    g = pd.factorize(Ff.record)[0]
    # stricter grouping: contiguous blocks of records in time (same sea state develops slowly)
    order = {r: k for k, r in enumerate(sorted(Ff.record.unique(), key=lambda r: ({"oc7": 0, "no7": 1, "de7": 2}[r[-3:]], r)))}
    gblock = np.array([order[r] // 4 for r in Ff.record])
    rows = []
    for tg in ("steepness", "H"):
        y = np.log(Ff[tg].values)
        for fs_name, sel in (("gain_invariant", gain_free), ("all_features", lambda z: z)):
            for gname, grp in (("leave_one_record_out", g), ("leave_one_block_out", gblock)):
                preds = {}
                for name, cols in (("M1_conventional", sel(c)), ("M2_surplus", sel(s)), ("M3_conv_plus_surplus", sel(c) + sel(s)),
                                   ("M4_conv_plus_wavelet", sel(c) + w_), ("M5_all", sel(c) + w_ + sel(s))):
                    p, base = ridge_logo(Ff[cols].values, y, grp)
                    preds[name] = p
                    rows.append(dict(target="log_" + tg, features=fs_name, cv=gname, model=name, n=len(y), n_groups=len(np.unique(grp)),
                                     **metrics(y, p, base, grp)))
                B = bootstrap_groups(y, preds, base, grp, 1000, rng, keys=("R2", "R2_within"))
                for key in ("R2", "R2_within"):
                    dlt = B["M3_conv_plus_surplus"][key] - B["M1_conventional"][key]
                    rows.append(dict(target="log_" + tg, features=fs_name, cv=gname, model="DELTA M3 - M1", metric=key,
                                     delta=metrics(y, preds["M3_conv_plus_surplus"], base, grp)[key] - metrics(y, preds["M1_conventional"], base, grp)[key],
                                     lo=np.percentile(dlt, 2.5), hi=np.percentile(dlt, 97.5)))
    P = pd.DataFrame(rows); P.to_csv(f"{RES}/field_prediction.csv", index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)
    print(P.drop(columns=["MAE", "RMSE"]).round(4).to_string())

    # ---- lab -> field transfer (exploratory, cannot be validated against field severity: none exists)
    tl = pd.read_csv(f"{RES}/lab_waves.csv")
    assert (tl.record.values == Fl.record.values).all()
    tr_rows = []
    for name, cols in (("M1_conventional", gain_free(c)), ("M3_conv_plus_surplus", gain_free(c) + gain_free(s))):
        X = Fl[cols].values; mu, sd = X.mean(0), X.std(0); sd[sd == 0] = 1
        # lab cross-validated skill of this gain-invariant 8 kHz model
        p, base = ridge_logo(X, tl.severity.values, tl.record.values)
        m = metrics(tl.severity.values, p, base, tl.record.values)
        from sklearn.linear_model import RidgeCV
        mdl = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit((X - mu) / sd, tl.severity.values)
        Xf = (Ff[cols].values - mu) / sd
        pf = mdl.predict(Xf)
        out_of_range = float((np.abs(Xf) > 4).any(axis=1).mean())
        rho_pool = stats.spearmanr(pf, Ff.steepness)[0]
        rho_w = np.mean([stats.spearmanr(pf[g == k], Ff.steepness.values[g == k])[0] for k in np.unique(g)])
        rec_mean = pd.DataFrame(dict(r=Ff.record, p=pf)).groupby("r").p.mean()
        hs = metas.set_index("record").Hs.reindex(rec_mean.index)
        tr_rows.append(dict(model=name, lab_cv_R2=m["R2"], lab_cv_R2_within=m["R2_within"], field_pred_mean=pf.mean(), field_pred_sd=pf.std(),
                            frac_field_events_beyond_4sd_of_lab=out_of_range, spearman_pred_vs_steepness_pooled=rho_pool,
                            spearman_pred_vs_steepness_within_record=rho_w, spearman_record_mean_pred_vs_Hs=stats.spearmanr(rec_mean, hs)[0]))
        Ff["lab_pred_severity_" + name] = pf
    pd.DataFrame(tr_rows).to_csv(f"{RES}/lab_to_field_transfer.csv", index=False)
    Ff[["record", "wave", "H", "T", "steepness"] + [k for k in Ff.columns if k.startswith("lab_pred")]].to_csv(f"{RES}/field_lab_model_predictions.csv", index=False)
    print(pd.DataFrame(tr_rows).round(3).T.to_string())
