#!/usr/bin/env python3
"""DG-RULER control battery, run BEFORE the freeze on synthetic data only (no held-out draw exists yet).

MP1  ruler must-pass: textbook bubble sort on 200 random arrays: every swap removes exactly one inversion (S_inv = 0).
MF1  ruler must-fail: a 'wandering' sorter that, with probability 0.2 per step, swaps a random IN-ORDER adjacent pair
     must show S_inv > 0 in at least 95 % of 200 runs (the inversion ruler can see backward travel when it exists).
MP2  identity: on every trace whose end is not above its start, S = C - C* equals 2B (B = total of rises).
SC1-SC4  scorer self-tests on constructed raw files: a published-trend world must score FAIL (P2); a flat world with a
     textbook immovable rise must score RESULT; a theorem-violating world must score FAIL (P1); an unsorted world VOID.

usage: python3 -I controls.py OUT_JSON
"""
import json, pathlib, random, subprocess, sys, tempfile

sys.dont_write_bytecode = True
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_dg import inversions, backward_travel, classical_bubble_frozen  # noqa: E402


def trace_inv(snaps):
    return [inversions(s) for s in snaps]


def wandering_sort(vals, rng, p=0.2, cap=20000):
    a = list(vals); snaps = [list(a)]
    while inversions(a) > 0 and len(snaps) < cap:
        n = len(a)
        if rng.random() < p:
            ok = [i for i in range(n - 1) if a[i] < a[i + 1]]
        else:
            ok = [i for i in range(n - 1) if a[i] > a[i + 1]]
        if ok:
            i = rng.choice(ok); a[i], a[i + 1] = a[i + 1], a[i]; snaps.append(list(a))
    return snaps


def fake_rows(cond, level, slope, rng, sorted_ok=True, s_inv=0):
    rows = []
    for k in range(4):
        for e in range(100):
            dg = level + slope * k + rng.gauss(0, 0.03)
            rows.append({"condition": cond, "frozen": k, "exp": e, "DG_official": dg, "DG_corrected": dg, "ends_on_increase": False,
                         "S_adj": 600, "B_adj": 300, "C_adj": 2000, "Cstar_adj": 1400, "S_inv": s_inv, "B_inv": s_inv // 2,
                         "inv_steps_not_minus1": 0 if s_inv == 0 else 2, "initial_inv": 2500, "final_inv": 0 if sorted_ok else 3,
                         "n_swaps": 2500})
    return rows


def world(d, cv_level, cv_slope, cl_imm_slope, rng, **kw):
    d.mkdir(parents=True, exist_ok=True)
    spec = {"cv_movable": (cv_level, cv_slope), "cv_immovable": (0.39, 0.024), "cl_movable": (0.08, 0.008), "cl_immovable": (0.08, cl_imm_slope)}
    for c, (lv, sl) in spec.items():
        (d / f"raw_{c}.json").write_text(json.dumps({"condition": c, "rows": fake_rows(c, lv, sl, rng, **kw)}))


def run_scorer(d):
    r = subprocess.run([sys.executable, "-I", str(HERE / "score_dg.py"), str(HERE), str(d)], capture_output=True, text=True)
    return json.loads(r.stdout)["verdict"].split(":")[0]


def main():
    rng = random.Random(20261020); res = {}
    s_inv = [backward_travel(trace_inv(classical_bubble_frozen(rng.sample(range(40), 40), [False] * 40, True)))["S"] for _ in range(200)]
    res["MP1_textbook_S_inv_zero_all"] = all(s == 0 for s in s_inv)
    w = [backward_travel(trace_inv(wandering_sort(rng.sample(range(20), 20), rng)))["S"] for _ in range(200)]
    res["MF1_wandering_S_inv_positive_fraction"] = sum(s > 0 for s in w) / len(w)
    res["MF1_pass"] = res["MF1_wandering_S_inv_positive_fraction"] >= 0.95
    ok = True
    for _ in range(500):
        e = [rng.randint(0, 50)]
        for _ in range(60):
            e.append(max(0, e[-1] + rng.choice([-2, -1, -1, 0, 1])))
        if e[-1] <= e[0]:
            b = backward_travel(e); ok &= (b["S"] == 2 * b["B"])
    res["MP2_identity_S_equals_2B"] = ok
    with tempfile.TemporaryDirectory() as t:
        t = pathlib.Path(t)
        world(t / "pub", 0.24, 0.043, 0.046, rng); res["SC1_published_world"] = run_scorer(t / "pub")
        world(t / "flat", 0.39, -0.002, 0.046, rng); res["SC2_flat_world"] = run_scorer(t / "flat")
        world(t / "viol", 0.39, -0.002, 0.046, rng, s_inv=4); res["SC3_theorem_violation"] = run_scorer(t / "viol")
        world(t / "uns", 0.39, -0.002, 0.046, rng, sorted_ok=False); res["SC4_unsorted"] = run_scorer(t / "uns")
    res["SC_pass"] = (res["SC1_published_world"], res["SC2_flat_world"], res["SC3_theorem_violation"], res["SC4_unsorted"]) == ("FAIL", "RESULT", "FAIL", "VOID")
    res["all_controls_pass"] = res["MP1_textbook_S_inv_zero_all"] and res["MF1_pass"] and res["MP2_identity_S_equals_2B"] and res["SC_pass"]
    pathlib.Path(sys.argv[1]).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print(json.dumps(res, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
