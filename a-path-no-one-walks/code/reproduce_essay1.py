#!/usr/bin/env python3
"""Deterministic pipeline for 'The Eagle, the Mole and the Journey to B'.

Recomputes every number in the essay that is not quoted from another paper.
Standard library only; fixed seeds; no clock, network or threads.
Usage:  python3 code/reproduce_essay1.py   (writes results_essay1.json and prints its SHA-256)
In the arXiv bundle of "Does the Eagle Know What Is in the Pit?" it supplies the three
choosers and the "never worse" shares of Section 3.4.
Run it twice: the two hashes must be equal.
Inputs: data/raw_<condition>.json, the per-run summaries of the pre-registered
October study DG-RULER-2026-10-20 (1,600 runs on the authors' code).
"""
import hashlib, itertools, json, math, random, statistics
from functools import lru_cache
from pathlib import Path
HERE = Path(__file__).resolve().parent

# ---------- the two rulers and the one move ----------
def inv(a):  return sum(x > y for i, x in enumerate(a) for y in a[i+1:])      # the Eagle
def des(a):  return sum(x > y for x, y in zip(a, a[1:]))                       # the Mole
def foot(a): return sum(abs(v - i) for i, v in enumerate(sorted(range(len(a)), key=a.__getitem__)))
def moves(a):                       # legal swaps (position, change in the Mole's count)
    for i in range(len(a) - 1):
        x, y = a[i], a[i+1]
        if x > y:
            left  = i > 0 and y < a[i-1] < x
            right = i + 2 < len(a) and y < a[i+2] < x
            yield i, -1 + left + right
def swap(a, i): return a[:i] + (a[i+1], a[i]) + a[i+2:]
def walk(a, positions):
    out = [tuple(a)]
    for p in positions:
        assert out[-1][p] > out[-1][p+1]; out.append(swap(out[-1], p))
    return out
def surplus(e):                     # travel minus direct distance on a record
    return sum(abs(y - x) for x, y in zip(e, e[1:])) - abs(e[-1] - e[0])
def score(e):                       # the published delayed-gratification index
    runs = []
    for x, y in zip(e, e[1:]):
        d = y - x
        if not d: continue
        if runs and d * runs[-1] > 0: runs[-1] += d
        else: runs.append(d)
    g = [(-r - b) / b for b, r in zip(runs, runs[1:]) if b > 0]
    return statistics.mean(g) if g else 0.0

R = {}

# ---------- 1. hand examples ----------
def record(a, positions):
    w = walk(a, positions)
    return {"orders": ["".join(map(str, s)) for s in w], "mole": [des(s) for s in w], "eagle": [inv(s) for s in w],
            "surplus_mole": surplus([des(s) for s in w]), "surplus_eagle": surplus([inv(s) for s in w])}
R["four_stage_2413"] = record((2, 4, 1, 3), [1, 2, 0])
R["route_I_2431"]    = record((2, 4, 3, 1), [1, 2, 1, 0])
R["route_II_2431"]   = record((2, 4, 3, 1), [2, 1, 2, 0])
wall = (2, 4, 1, 3, 5, 7, 6)
for name, order in (("wall_right_first", [5, 1, 0, 2]), ("wall_left_first", [1, 5, 0, 2])):
    e = [des(s) for s in walk(wall, order)]
    R[name] = {"mole": e, "score": score(e), "surplus": surplus(e)}

# ---------- 2. every route, small sizes ----------
def census(n):
    @lru_cache(None)
    def f(a):                       # routes, routes with no rise, min rises, max rises
        sub = []
        for i, d in moves(a):
            c, clean, lo, hi = f(swap(a, i)); up = int(d > 0)
            sub.append((c, clean * (1 - up), lo + up, hi + up))
        if not sub: return 1, 1, 0, 0
        c, clean, lo, hi = zip(*sub)
        return sum(c), sum(clean), min(lo), max(hi)
    t = {a: f(a) for a in itertools.permutations(range(n))}
    rev = t[tuple(reversed(range(n)))]
    return {"starts": math.factorial(n), "can_finish_without_a_rise": sum(v[1] > 0 for v in t.values()),
            "starts_whose_routes_differ_in_rises": sum(v[3] > v[2] for v in t.values()),
            "reversed_routes": rev[0], "reversed_routes_without_a_rise": rev[1]}
R["census"] = {str(n): census(n) for n in range(3, 10)}

# ---------- 3. exact checks of the lemmas, all permutations ----------
checks = {"swaps_tested": 0, "eagle_always_minus_one": True, "footrule_never_rises": True,
          "mole_change_in_minus1_0_plus1": True, "window_rises_iff_w_below_floor_half": True}
def window(a, w): return sum(a[i] > a[j] for i in range(len(a)) for j in range(i+1, min(len(a), i+w+1)))
for n in range(2, 9):
    rises = set()
    for a in itertools.permutations(range(n)):
        for i, d in moves(a):
            b = swap(a, i); checks["swaps_tested"] += 1
            checks["eagle_always_minus_one"] &= inv(b) - inv(a) == -1
            checks["footrule_never_rises"]   &= foot(b) <= foot(a)
            checks["mole_change_in_minus1_0_plus1"] &= des(b) - des(a) == d and d in (-1, 0, 1)
            rises |= {w for w in range(1, n) if window(b, w) > window(a, w)}
    checks["window_rises_iff_w_below_floor_half"] &= rises == set(range(1, n // 2))
R["lemma_checks_n2_to_8"] = checks
def official(arr, fixed):           # the authors' averaging, with and without the early-exit repair
    t = [arr[0]] + [y for x, y in zip(arr, arr[1:]) if y != x]
    d = [y - x for x, y in zip(t, t[1:])]; runs = []
    for k in d:
        if runs and k * runs[-1] > 0: runs[-1] += k
        else: runs.append(k)
    i = next((j for j, x in enumerate(runs) if x > 0), len(runs)); res = n = 0
    while i < len(runs):
        j = i + 1
        if not (j < len(runs)) or runs[j] > 0: return (res / n if n else 0) if fixed else res
        res += (-(runs[j] + runs[i])) / runs[i]; n += 1; i += 2
    return res / n if n else 0
R["early_exit_example_10_12_6_9_3_5"] = {"as_published": official([10, 12, 6, 9, 3, 5], False), "repaired": official([10, 12, 6, 9, 3, 5], True)}

# ---------- 4. three choosers and the 'never worse' rule, 200 paired starts ----------
def route(start, rule, seed):
    a, rng = tuple(start), random.Random(seed); e = [des(a)]
    while True:
        opts = list(moves(a))
        if rule == "veto": opts = [(i, d) for i, d in opts if d <= 0]
        if not opts: return e, a
        if rule in ("low", "high"):
            target = (min if rule == "low" else max)(d for _, d in opts)
            opts = [(i, d) for i, d in opts if d == target]
        i, d = rng.choice(opts); a = swap(a, i); e.append(e[-1] + d)
rows = {r: [] for r in ("low", "random", "high", "veto")}
for k in range(200):
    a = list(range(100)); random.Random(180000 + k).shuffle(a); need = inv(a)
    for j, rule in enumerate(rows):
        e, end = route(a, rule, 190000 + 1000 * j + k)
        rows[rule].append((need, len(e) - 1, sum(y > x for x, y in zip(e, e[1:])), score(e), des(end) == 0))
R["choosers"] = {r: {"mean_moves_needed": statistics.mean(x[0] for x in v), "mean_moves_made": statistics.mean(x[1] for x in v),
                     "mean_rises": statistics.mean(x[2] for x in v), "mean_score": round(statistics.mean(x[3] for x in v), 6),
                     "finished": sum(x[4] for x in v)} for r, v in rows.items()}

# ---------- 4b. carried history: each child's number of moves is fixed by the start ----------
def per_child(start, seed):
    a, rng = tuple(start), random.Random(seed); n = [0] * len(a)
    while True:
        opts = [i for i, _ in moves(a)]
        if not opts: return n
        i = rng.choice(opts); n[a[i]] += 1; n[a[i+1]] += 1; a = swap(a, i)
ok = True
for k in range(200):
    a = list(range(40)); random.Random(200000 + k).shuffle(a)
    deg = [sum((a[i] > a[j]) for j in range(i + 1, 40)) + sum((a[j] > a[i]) for j in range(i)) for i in range(40)]
    want = [0] * 40
    for i, v in enumerate(a): want[v] = deg[i]
    ok &= all(per_child(a, 210000 + 10 * k + t) == want for t in range(3))
R["carried_history_moves_per_child_fixed_by_start_200_starts_3_routes"] = bool(ok)

# ---------- 5. equanimity: a fixed weight K tracking a random walk ----------
def tracker(K, q, r):               # steady-state error variance and step size relative to the world's
    P = ((1 - K) ** 2 * q + K ** 2 * r) / (1 - (1 - K) ** 2)
    return P, K * math.sqrt(P + q + r) / math.sqrt(q)
def best_weight(q, r):
    Pm = (q + math.sqrt(q * q + 4 * q * r)) / 2; return Pm / (Pm + r)
eq = {}
for q, r in ((1, 1), (1, 4), (4, 1), (0.2, 3)):
    K = best_weight(q, r); P, travel = tracker(K, q, r)
    rng = random.Random(20261218); x = xh = 0.0; wx = wh = 0.0
    for _ in range(200000):
        dx = rng.gauss(0, math.sqrt(q)); x += dx; y = x + rng.gauss(0, math.sqrt(r))
        dh = K * (y - xh); xh += dh; wx += abs(dx); wh += abs(dh)
    eq[f"q={q},r={r}"] = {"best_weight": round(K, 6), "error": round(P, 6), "steps_relative_to_world": round(travel, 6),
                          "simulated_steps_relative_to_world": round(wh / wx, 3)}
R["equanimity"] = eq

# ---------- 6. the October study, from its per-run summaries ----------
study, total = {}, 0
for c in ("cv_immovable", "cl_immovable", "cv_movable", "cl_movable"):
    rows_ = json.loads((HERE.parent / "data" / f"raw_{c}.json").read_text())["rows"]; assert len(rows_) == 400
    for r in rows_:
        assert r["S_inv"] == 0 and r["inv_steps_not_minus1"] == 0 and r["S_adj"] == 2 * r["B_adj"]
        assert r["initial_inv"] == r["final_inv"] + r["n_swaps"]; total += r["n_swaps"]
    for k in range(4):
        g = [r for r in rows_ if r["frozen"] == k]; assert len(g) == 100
        study[f"{c},k={k}"] = {"mean_score": round(statistics.mean(r["DG_official"] for r in g), 4),
                               "median_score": round(statistics.median(r["DG_official"] for r in g), 4),
                               "mean_rises": round(statistics.mean(r["B_adj"] for r in g), 2),
                               "mean_swaps": round(statistics.mean(r["n_swaps"] for r in g), 2),
                               "fully_sorted_runs": sum(r["final_inv"] == 0 for r in g)}
R["october_study"] = study; R["october_total_swaps_each_removing_one_inversion"] = total

text = json.dumps(R, indent=1, sort_keys=True)
(HERE.parent / "results_essay1.json").write_text(text + "\n")
print(text); print("SHA-256 of results_essay1.json:", hashlib.sha256((text + "\n").encode()).hexdigest())
