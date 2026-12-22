"""Manifest, checksums, format and sampling-rate verification, data-quality table."""
import hashlib, json, os, sys
import numpy as np, pandas as pd
from scipy import signal
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from speaking_edge import io

RES = os.path.join(os.path.dirname(__file__), "..", "results")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def hum_peak(x, fs, lo=40, hi=70):
    """Frequency of the strongest narrow line between lo and hi Hz (mains pickup), computed with the
    DECLARED sampling rate. If the declared rate is right the line sits at the mains frequency."""
    f, P = signal.periodogram(signal.detrend(x), fs=fs, window="hann")
    m = (f > lo) & (f < hi)
    k = P[m].argmax()
    return float(f[m][k]), float(P[m][k] / np.median(P[m]))


rows = []
# ---- manifest
for root, _, files in os.walk(io.DATA):
    if "/cache" in root:
        continue
    for f in sorted(files):
        p = os.path.join(root, f)
        rows.append(dict(path=os.path.relpath(p, io.DATA), bytes=os.path.getsize(p), sha256=sha(p)))
pd.DataFrame(rows).sort_values("path").to_csv(f"{RES}/dataset_manifest.csv", index=False)

q = []
for i in io.LAB_IDS:
    d = io.load_lab(i)
    h, w1, w2 = d["h"], d["w1"], d["w2"]
    fh, snr = hum_peak(h, io.LAB_FS_H)
    dh = np.diff(h)
    q.append(dict(site="lab", record=f"{i:02d}", n_h=len(h), n_w=len(w1), n_w2=len(w2),
                  dur_h_s=len(h) / io.LAB_FS_H, dur_w_s=len(w1) / io.LAB_FS_W,
                  ratio_nh_nw=len(h) / len(w1), h_mean=h.mean(), h_sd=h.std(), h_min=h.min(), h_max=h.max(),
                  h_nan=int(np.isnan(h).sum()), h_frac_zero_diff=float((dh == 0).mean()),
                  h_frac_at_extreme=float(((h == h.max()) | (h == h.min())).mean()),
                  hum_peak_hz=fh, hum_snr=snr, w_sd=w1.std(), w2_sd=w2.std(),
                  w_resolution_m=float(np.min(np.diff(np.unique(np.round(w1, 9)))))))
for fid in io.field_ids():
    d = io.load_field(fid)
    h, w = d["h"], d["w"]
    seg = h[: int(120 * 8000)]
    fh, snr = hum_peak(seg, io.FIELD_FS_H)
    dh = np.diff(h)
    q.append(dict(site="field", record=fid, n_h=len(h), n_w=len(w), n_w2=np.nan,
                  dur_h_s=len(h) / io.FIELD_FS_H, dur_w_s=len(w) / io.FIELD_FS_W,
                  ratio_nh_nw=len(h) / len(w), h_mean=h.mean(), h_sd=h.std(), h_min=h.min(), h_max=h.max(),
                  h_nan=0, h_frac_zero_diff=float((dh == 0).mean()),
                  h_frac_at_extreme=float((np.abs(h) >= 32760).mean()),
                  hum_peak_hz=fh, hum_snr=snr, w_sd=w.std(), w2_sd=np.nan,
                  w_resolution_m=float(np.min(np.diff(np.unique(np.round(w, 9))))),
                  au_declared_fs=d["header"]["fs"], au_encoding=d["header"]["encoding"]))
Q = pd.DataFrame(q)
Q.to_csv(f"{RES}/data_quality.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(Q.drop(columns=["h_nan", "n_w2"]).round(4).to_string())
