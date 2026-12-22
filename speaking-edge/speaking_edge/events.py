"""Wave-by-wave physical targets from W1/W2 and the matching acoustic event windows (plan section 2)."""
import numpy as np
from . import io, dsp

MATCH_TOL = 0.3     # fraction of T
END_GUARD = 1.5     # s


def lab_waves(i):
    """Per-wave table for lab record i. Returns (dict of arrays, meta)."""
    d = io.load_lab(i)
    w1, w2 = d["w1"], d["w2"]
    tau, T, r = dsp.probe_delay(w1, w2)
    u1, c1, H1, T1, E1 = dsp.waves(w1)
    u2, c2, H2, T2, E2 = dsp.waves(w2)
    dur = min(len(d["h"]) / io.LAB_FS_H, len(w1) / io.LAB_FS_W)
    rows = []
    for k in range(len(u1)):
        j = np.argmin(np.abs(u2 - (u1[k] + tau)))
        if abs(u2[j] - (u1[k] + tau)) > MATCH_TOL * T:
            continue
        if c1[k] < END_GUARD or c1[k] + T + 0.1 > dur - END_GUARD:
            continue
        rows.append((k, u1[k], c1[k], H1[k], T1[k], H2[j], T2[j], c2[j], E1[k], E2[j]))
    a = np.array(rows)
    out = dict(wave=a[:, 0].astype(int), t_up=a[:, 1], t_crest=a[:, 2], H1=a[:, 3], T1=a[:, 4],
               H2=a[:, 5], T2=a[:, 6], t_crest2=a[:, 7], E1=a[:, 8], E2=a[:, 9])
    # secondary, added after seeing that W2 is strongly non-sinusoidal (see docs/DEVIATIONS.md)
    out["severity_energy"] = 1 - out["E2"] / out["E1"]
    out["dH"] = out["H1"] - out["H2"]
    out["dE"] = out["H1"] ** 2 - out["H2"] ** 2            # proportional to energy loss per unit area (x rho g/8)
    out["severity"] = 1 - (out["H2"] / out["H1"]) ** 2
    out["severity_height"] = 1 - out["H2"] / out["H1"]
    meta = dict(record=i, tau=tau, T=T, xcorr_r=r, n_waves_w1=len(u1), n_matched=len(a),
                var_w1=float(np.var(w1)), var_w2=float(np.var(w2)),
                severity_record=float(1 - np.var(w2) / np.var(w1)),
                Hrms1=float(np.sqrt(8 * np.var(w1))), Hrms2=float(np.sqrt(8 * np.var(w2))))
    return out, meta


def event_slices(t_crest, T, fs):
    n = int(round(T * fs))
    s = np.round(t_crest * fs).astype(int)
    return s, n
