"""Numerical identity tests on every laboratory record and every acoustic event (plan P1)."""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from speaking_edge import io, dsp, events, surplus as sp

RES = os.path.join(os.path.dirname(__file__), "..", "results")
rows = []


def check(p, tag):
    U, D = sp.up_down(p)
    S = sp.surplus(p)
    C = sp.travel(p)
    N = len(p) - 1
    rc = sp.retention_curve(p)
    worst_block, worst_sum = 0.0, 0.0
    for L in range(len(rc["lags"])):
        loss, alt = sp.block_losses(p, sp.dyadic_partition(N, L))
        worst_block = max(worst_block, float(np.abs(loss - alt).max()))
        worst_sum = max(worst_sum, abs(loss.sum() - rc["loss"][L]))
    return dict(tag=tag, n=N, C=C, S=S, U=U, D=D, rel_err_S_2min=abs(S - 2 * min(U, D)) / C,
                final_le_initial=bool(p[-1] <= p[0]), rel_err_S_2U=(abs(S - 2 * U) / C if p[-1] <= p[0] else np.nan),
                max_SP_minus_S=float((rc["S_P"] - S).max() / C), max_increase_nested=float(np.diff(rc["S_P"]).max() / C),
                rel_err_block=worst_block / C, rel_err_block_sum=worst_sum / C)


for i in io.LAB_IDS:
    h = io.load_lab(i)["h"]
    sig = {"R": dsp.detrend(h), "F": dsp.highpass(h, io.LAB_FS_H)}
    wv, meta = events.lab_waves(i)
    s, n = events.event_slices(wv["t_crest"], meta["T"], io.LAB_FS_H)
    for cond, x in sig.items():
        e = int(dsp.EDGE_S * io.LAB_FS_H)
        rows.append(dict(record=i, cond=cond, kind="record", **check(x[e:-e], f"rec{i}")))
        for k in range(len(s)):
            rows.append(dict(record=i, cond=cond, kind="event", **check(x[s[k]: s[k] + n + 1], f"rec{i}_w{k}")))
    print(i, flush=True)
T = pd.DataFrame(rows)
T.to_csv(f"{RES}/identity_tests.csv", index=False)
cols = ["rel_err_S_2min", "rel_err_S_2U", "max_SP_minus_S", "max_increase_nested", "rel_err_block", "rel_err_block_sum"]
summ = T.groupby(["cond", "kind"])[cols].max()
summ["n_trajectories"] = T.groupby(["cond", "kind"]).size()
summ.to_csv(f"{RES}/identity_tests_summary.csv")
print(summ.to_string())
assert (T[["rel_err_S_2min", "rel_err_block", "rel_err_block_sum"]].max() < 1e-9).all()
assert T["max_SP_minus_S"].max() <= 1e-12 and T["max_increase_nested"].max() <= 1e-12
print("all identities hold;", len(T), "trajectories")
