#!/usr/bin/env python3
"""DG-RULER frozen scorer. Deterministic: reads the runner's raw_<condition>.json files and prints the outcomes JSON
(sorted keys) to stdout. The verdict word is one of RESULT / FAIL / VOID, as fixed in PREREG.md.

usage: python3 -I score_dg.py STUDY_DIR [DATA_DIR]
DATA_DIR defaults to <Phoenix_Egg>/RUNS/DG-RULER-2026-10-20 (the held-out run); controls.py passes synthetic dirs.
"""
import json, math, pathlib, sys

CONDS = ["cv_movable", "cv_immovable", "cl_movable", "cl_immovable"]
PUBLISHED = {"level_k0": 0.24, "slope": 0.043}       # Zhang, Goldstein & Levin: 0.24 / 0.29 / 0.32 / 0.37 for 0-3 frozen cells
HALF_SLOPE = 0.0215                                  # half the published slope per frozen cell
LEVEL_MARGIN = 0.05                                  # the k = 0 level must exceed 0.24 + 0.05
Z = 1.96                                             # normal approximation for 95 % intervals


def ols(xs, ys):
    n = len(xs); mx = sum(xs) / n; my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs); sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx; a = my - b * mx
    rss = sum((y - a - b * x) ** 2 for x, y in zip(xs, ys)); se = math.sqrt(rss / (n - 2) / sxx)
    return {"slope": round(b, 6), "se": round(se, 6), "lo": round(b - Z * se, 6), "hi": round(b + Z * se, 6), "n": n}


def mean_ci(v):
    n = len(v)
    if n < 2:
        return {"mean": None, "lo": float("-inf"), "hi": float("inf"), "n": n}
    m = sum(v) / n; sd = math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1)); se = sd / math.sqrt(n)
    return {"mean": round(m, 6), "lo": round(m - Z * se, 6), "hi": round(m + Z * se, 6), "n": n}


def score(data_dir):
    raw = {c: json.loads((data_dir / f"raw_{c}.json").read_text())["rows"] for c in CONDS}
    out = {"study_id": "DG-RULER-2026-10-20", "n_per_condition": {c: len(raw[c]) for c in CONDS}}
    # must-pass controls on the held-out data
    cv0 = [r for r in raw["cv_movable"] if r["frozen"] == 0]
    mp_a = sum(r["final_inv"] == 0 for r in cv0) / len(cv0)
    cl0 = [r for c in ("cl_movable", "cl_immovable") for r in raw[c] if r["frozen"] == 0]
    mp_b = all(r["n_swaps"] == r["initial_inv"] for r in cl0)
    out["MP_a_cv_movable_k0_sorted_fraction"] = round(mp_a, 4)
    out["MP_b_classical_k0_swaps_equal_initial_inversions"] = mp_b
    controls_ok = mp_a >= 0.95 and mp_b
    # P1: the ruler theorem on every experiment; identity S = 2B on adjacent descents
    allrows = [r for c in CONDS for r in raw[c]]
    p1_inv = all(r["S_inv"] == 0 and r["inv_steps_not_minus1"] == 0 for r in allrows)
    p1_adj = all(r["S_adj"] > 0 for r in allrows)
    ident = [r for r in allrows if r["final_inv"] <= r["initial_inv"]]
    p1_id = all(r["S_adj"] == 2 * r["B_adj"] for r in ident if r["Cstar_adj"] == (r["C_adj"] - r["S_adj"]))
    out["P1"] = {"S_inv_zero_and_every_swap_removes_one_inversion": p1_inv, "S_adj_positive_every_experiment": p1_adj,
                 "identity_S_adj_equals_2B_adj": p1_id, "holds": p1_inv and p1_adj and p1_id}
    # P2 / P3: the movable condition (the committed code), official and corrected statistic
    for key, stat in (("P2", "DG_official"), ("P3", "DG_corrected")):
        rows = raw["cv_movable"]
        sl = ols([r["frozen"] for r in rows], [r[stat] for r in rows])
        lv = mean_ci([r[stat] for r in rows if r["frozen"] == 0])
        by_k = {k: round(sum(r[stat] for r in rows if r["frozen"] == k) / max(1, sum(r["frozen"] == k for r in rows)), 4) for k in range(4)}
        out[key] = {"statistic": stat, "slope": sl, "level_k0": lv, "mean_by_frozen": by_k,
                    "slope_upper_below_half_published": sl["hi"] < HALF_SLOPE,
                    "level_k0_lower_above_published_plus_margin": lv["lo"] > PUBLISHED["level_k0"] + LEVEL_MARGIN}
        out[key]["holds"] = out[key]["slope_upper_below_half_published"] and out[key]["level_k0_lower_above_published_plus_margin"]
    out["P3"]["n_runs_official_differs_from_corrected"] = sum(abs(r["DG_official"] - r["DG_corrected"]) > 1e-12 for c in CONDS for r in raw[c])
    # P4: a textbook algorithm with immovable obstacles shows the rise without any cell-level policy
    rows = raw["cl_immovable"]; sl = ols([r["frozen"] for r in rows], [r["DG_official"] for r in rows])
    out["P4"] = {"slope": sl, "mean_by_frozen": {k: round(sum(r["DG_official"] for r in rows if r["frozen"] == k) / max(1, sum(r["frozen"] == k for r in rows)), 4) for k in range(4)},
                 "holds": sl["lo"] > HALF_SLOPE}
    # descriptive (not graded): the cell-view immovable slope
    rows = raw["cv_immovable"]; out["D1_cv_immovable_slope"] = ols([r["frozen"] for r in rows], [r["DG_official"] for r in rows])
    if not controls_ok:
        v = "VOID: a must-pass control failed"
    elif out["P1"]["holds"] and out["P2"]["holds"] and out["P4"]["holds"]:
        v = "RESULT: P1, P2 and P4 hold (DG is zero on the inversion ruler; the published movable-cell trend and level do not reproduce on the committed code; a textbook sort with immovable obstacles shows the rise)"
    else:
        failed = [p for p in ("P1", "P2", "P4") if not out[p]["holds"]]
        v = "FAIL: " + ", ".join(failed) + " did not hold"
    out["verdict"] = v
    return out


if __name__ == "__main__":
    study = pathlib.Path(sys.argv[1]).resolve()
    data = pathlib.Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else study.parents[1] / "RUNS" / "DG-RULER-2026-10-20"
    sys.stdout.write(json.dumps(score(data), sort_keys=True, indent=1) + "\n")
