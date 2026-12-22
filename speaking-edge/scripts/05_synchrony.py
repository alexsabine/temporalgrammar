"""Ensemble cancellation under different alignments and groupings (plan P3)."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from speaking_edge import io, dsp, events, surplus as sp, MASTER_SEED

RES = os.path.join(os.path.dirname(__file__), "..", "results")
rng = np.random.default_rng(MASTER_SEED + 5)
FS = io.LAB_FS_H
WIN = int(0.9 * FS)       # common window (shortest wave period is 0.985 s) so records can be pooled
tw = pd.read_csv(f"{RES}/lab_waves.csv")
rows, pooled, curves = [], {c: [] for c in "FRE"}, []
meta_rows = []


def stats(X, label, cond, record, n_null=None):
    e = sp.ensemble_cancellation(X)
    assert np.allclose(e["J"], e["J_alt"], atol=1e-9 * max(1.0, e["mean_C"]))
    assert np.isclose(e["J"].sum(), e["L_sync"], rtol=1e-9)
    assert np.isclose(e["mean_S"] - e["S_mean"], e["L_sync"] - e["endpoint_term"], rtol=1e-8, atol=1e-9 * e["mean_C"])
    return dict(alignment=label, cond=cond, record=record, n_events=len(X), mean_C=e["mean_C"], C_mean=e["C_mean"],
                L_sync=e["L_sync"], survival=e["C_mean"] / e["mean_C"], inv_sqrt_n=1 / np.sqrt(len(X)),
                mean_S=e["mean_S"], S_mean=e["S_mean"], endpoint_term=e["endpoint_term"],
                endpoint_share_of_L=e["endpoint_term"] / e["L_sync"]), e


for i in io.LAB_IDS:
    h = io.load_lab(i)["h"]
    F = dsp.highpass(h, FS)
    sig = dict(F=F, R=dsp.detrend(h), E=dsp.envelope(F, FS))
    t = tw[tw.record == i]
    starts = t.start_sample.values
    n = len(starts)
    lo, hi = int(FS), len(h) - WIN - int(FS)
    rand = np.sort(rng.integers(lo, hi, n))
    # burst onset: time of the envelope maximum inside each crest window; window starts 0.2 s before it
    onset = np.array([s + np.argmax(sig["E"][s: s + t.n_samples.iloc[0]]) for s in starts]) - int(0.2 * FS)
    onset = np.clip(onset, lo, hi)
    for cond, x in sig.items():
        for label, st in (("random", rand), ("w1_crest", starts), ("burst_onset", onset)):
            X = np.stack([x[s: s + WIN + 1] for s in st])
            r, e = stats(X, label, cond, i)
            rows.append(r)
            if cond in ("E", "R") and label != "random" or cond == "F" and label == "burst_onset":
                step = 19
                curves.append(pd.DataFrame(dict(record=i, cond=cond, alignment=label, t_s=np.arange(0, WIN + 1, step) / FS,
                                                mean=e["mean"][::step],
                                                J=np.add.reduceat(e["J"], np.arange(0, WIN, step)).tolist() + [np.nan])))
            if label != "random":
                pooled[cond].append((label, X))
    meta_rows += [dict(record=i, H1=a, severity=b, severity_energy=c) for a, b, c in zip(t.H1, t.severity, t.severity_energy)]
    print(i, flush=True)

M = pd.DataFrame(meta_rows)
rec = M.record.values
ter = lambda v: np.digitize(v, np.quantile(v, [1 / 3, 2 / 3]))
groupings = dict(record_condition=rec, H1_tertile=ter(M.H1.values), severity_tertile=ter(M.severity.values),
                 severity_energy_tertile=ter(M.severity_energy.values),
                 random_3_groups=rng.integers(0, 3, len(M)), random_12_groups=rng.permutation(rec))
dec = []
for cond in "FRE":
    for label in ("w1_crest", "burst_onset"):
        X = np.concatenate([x for l, x in pooled[cond] if l == label])
        r, _ = stats(X, f"pooled_{label}", cond, 0)
        rows.append(r)
        for gname, g in groupings.items():
            d = sp.group_decomposition(X, g)
            assert np.isclose(d["L_total"], d["L_within"] + d["L_between"], rtol=1e-9)
            dec.append(dict(cond=cond, alignment=label, grouping=gname, n_groups=len(d["groups"]), mean_C=d["mean_C"],
                            C_grand_mean=d["C_grand_mean"], L_total=d["L_total"], L_within=d["L_within"],
                            L_between=d["L_between"], within_share=d["L_within"] / d["L_total"],
                            mean_group_survival=(d["mean_C"] - d["L_within"]) / d["mean_C"],
                            grand_survival=d["C_grand_mean"] / d["mean_C"]))
pd.DataFrame(rows).to_csv(f"{RES}/synchrony.csv", index=False)
pd.DataFrame(dec).to_csv(f"{RES}/synchrony_groups.csv", index=False)
pd.concat(curves).to_csv(f"{RES}/synchrony_curves.csv", index=False)
T = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(T[T.record > 0].groupby(["cond", "alignment"])[["survival", "inv_sqrt_n", "endpoint_share_of_L"]].mean().round(4))
print(T[T.record == 0][["alignment", "cond", "n_events", "survival", "inv_sqrt_n", "mean_S", "S_mean", "endpoint_term"]].round(4).to_string())
print(pd.DataFrame(dec).drop(columns=["mean_C", "C_grand_mean", "L_total", "L_within", "L_between"]).round(4).to_string())
