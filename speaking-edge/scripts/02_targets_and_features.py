"""Independent physical targets per wave (from W1/W2 only) and acoustic event features.
Writes results/lab_records.csv, results/lab_waves.csv (targets), results/lab_event_features_{F,R}.csv."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from speaking_edge import io, dsp, events, features

RES = os.path.join(os.path.dirname(__file__), "..", "results")
metas, targ, feats = [], [], {"F": [], "R": []}
for i in io.LAB_IDS:
    wv, meta = events.lab_waves(i)
    metas.append(meta)
    h = io.load_lab(i)["h"]
    sig = {"F": dsp.highpass(h, io.LAB_FS_H), "R": dsp.detrend(h)}
    s, n = events.event_slices(wv["t_crest"], meta["T"], io.LAB_FS_H)
    for k in range(len(s)):
        row = dict(record=i, wave=int(wv["wave"][k]), start_sample=int(s[k]), n_samples=n)
        targ.append({**row, **{c: wv[c][k] for c in ("t_crest", "H1", "H2", "T1", "dH", "dE", "severity", "severity_height", "severity_energy", "E1", "E2")}})
        for cond in ("F", "R"):
            x = sig[cond][s[k]: s[k] + n + 1]
            feats[cond].append({**row, **features.all_features(x, io.LAB_FS_H)})
    print(i, meta, flush=True)
pd.DataFrame(metas).to_csv(f"{RES}/lab_records.csv", index=False)
pd.DataFrame(targ).to_csv(f"{RES}/lab_waves.csv", index=False)
for cond in feats:
    pd.DataFrame(feats[cond]).to_csv(f"{RES}/lab_event_features_{cond}.csv", index=False)
