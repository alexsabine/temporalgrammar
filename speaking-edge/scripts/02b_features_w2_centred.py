"""EXPLORATORY, post hoc (not in the frozen plan). The crest-aligned mean envelope (script 05, fig. 4c)
showed that the breaking burst arrives ~0.85-0.9 T after the W1 crest, i.e. at the END of the planned
event window [W1 crest, +T), so part of a wave's burst can fall into the next wave's window.
This script recomputes event features on windows centred on the matched W2 crest,
[t_crest2 - T/2, t_crest2 + T/2), to give the hypothesis a fairer second chance.
Writes results/lab_event_features_F2.csv (same rows and order as lab_waves.csv)."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from speaking_edge import io, dsp, events, features

RES = os.path.join(os.path.dirname(__file__), "..", "results")
rows = []
for i in io.LAB_IDS:
    wv, meta = events.lab_waves(i)
    F = dsp.highpass(io.load_lab(i)["h"], io.LAB_FS_H)
    n = int(round(meta["T"] * io.LAB_FS_H))
    for k in range(len(wv["wave"])):
        s0 = int(round((wv["t_crest2"][k] - meta["T"] / 2) * io.LAB_FS_H))
        s0 = min(max(s0, 0), len(F) - n - 1)
        rows.append(dict(record=i, wave=int(wv["wave"][k]), start_sample=s0, n_samples=n, **features.all_features(F[s0: s0 + n + 1], io.LAB_FS_H)))
    print(i, flush=True)
pd.DataFrame(rows).to_csv(f"{RES}/lab_event_features_F2.csv", index=False)
