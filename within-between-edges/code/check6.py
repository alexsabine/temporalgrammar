"""Empirical illustration of Section 3. Standard library only. About ten seconds.

(1) The per-run records of 1,600 runs of 100 cells (data/raw_*.json; cv = cell-view, cl = textbook
    left-to-right bubble sort; immovable = frozen cells that cannot move, movable = frozen cells
    that an active neighbour can push). Each row holds the number of exchanges, the number of
    rises B_adj and the Surplus S_adj of the local count, the published score DG_official, and
    the inversion counts at the start and the end.
(2) Three rules for choosing among legal moves on the same 200 random lines of 100 elements.
(3) The hand example with a fixed 5 between 2413 and 76.
"""
import json, random, statistics as st
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent

def inv(a): return sum(x > y for i, x in enumerate(a) for y in a[i+1:])
def des(a): return sum(x > y for x, y in zip(a, a[1:]))
def moves(a):
    for i in range(len(a) - 1):
        x, y = a[i], a[i+1]
        if x > y:
            left = i > 0 and y < a[i-1] < x
            right = i + 2 < len(a) and y < a[i+2] < x
            yield i, -1 + left + right
def swap(a, i): return a[:i] + (a[i+1], a[i]) + a[i+2:]
def surplus(e): return sum(abs(y - x) for x, y in zip(e, e[1:])) - abs(e[-1] - e[0])
def score(e):
    runs = []
    for x, y in zip(e, e[1:]):
        d = y - x
        if not d: continue
        if runs and d * runs[-1] > 0: runs[-1] += d
        else: runs.append(d)
    g = [(-r - b) / b for b, r in zip(runs, runs[1:]) if b > 0]
    return st.mean(g) if g else 0.0

# (1) the recorded runs
total = 0; table = {}
for c in ("cv_immovable", "cv_movable", "cl_immovable", "cl_movable"):
    rows = json.loads((ROOT / "data" / f"raw_{c}.json").read_text())["rows"]; assert len(rows) == 400
    for r in rows:
        assert r["S_inv"] == 0 and r["inv_steps_not_minus1"] == 0      # the global count never rose
        assert r["S_adj"] == 2 * r["B_adj"]                             # S = 2U on every local trace
        assert r["initial_inv"] == r["final_inv"] + r["n_swaps"]; total += r["n_swaps"]
    for k in range(4):
        g = [r for r in rows if r["frozen"] == k]; assert len(g) == 100
        table[c, k] = (st.mean(r["DG_official"] for r in g), st.mean(r["B_adj"] for r in g), st.mean(r["n_swaps"] for r in g))
        print(f"{c:13s} frozen={k}  score {table[c,k][0]:.3f}  rises {table[c,k][1]:7.1f}  moves {table[c,k][2]:7.1f}")
print("exchanges, each lowering the inversion count by one:", total)
s0, b0, _ = table["cv_immovable", 0]; s3, b3, _ = table["cv_immovable", 3]
print(f"cell-view, cells that cannot move, 0 -> 3: score {100*(s3/s0-1):+.0f}%, rises per run {100*(b3/b0-1):+.0f}%")
print(f"textbook, cells that cannot move, 0 -> 3: score {table['cl_immovable',0][0]:.3f} -> {table['cl_immovable',3][0]:.3f}")
assert total == 3052978

# (2) three choosers on the same 200 lines
def route(start, rule, seed):
    a, rng = tuple(start), random.Random(seed); e = [des(a)]
    while True:
        opts = list(moves(a))
        if not opts: return e
        if rule in ("low", "high"):
            t = (min if rule == "low" else max)(d for _, d in opts); opts = [(i, d) for i, d in opts if d == t]
        i, d = rng.choice(opts); a = swap(a, i); e.append(e[-1] + d)
res = {r: [] for r in ("low", "random", "high")}
for k in range(200):
    a = list(range(100)); random.Random(180000 + k).shuffle(a)
    for j, rule in enumerate(("low", "random", "high", "veto")):
        if rule == "veto": continue
        e = route(a, rule, 190000 + 1000 * j + k)
        res[rule].append((len(e) - 1, sum(y > x for x, y in zip(e, e[1:])), score(e)))
for r, v in res.items():
    print(f"chooser {r:6s} moves {st.mean(x[0] for x in v):.1f}  rises {st.mean(x[1] for x in v):.1f}  score {st.mean(x[2] for x in v):.3f}")

# (3) the hand example
wall = (2, 4, 1, 3, 5, 7, 6)
for name, order in (("4 and 1 first", [1, 5, 0, 2]), ("7 and 6 first", [5, 1, 0, 2])):
    a = wall; e = [des(a)]
    for p in order: a = swap(a, p); e.append(des(a))
    print(name, e, "Surplus", surplus(e), "score", score(e))
