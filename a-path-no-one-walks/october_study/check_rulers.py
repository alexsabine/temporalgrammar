#!/usr/bin/env python3
"""Check 1 (fast, no threads): three rulers, the identity S = 2B, the partition lemma, the per-value swap count,\nand a textbook bubble sort with frozen cells scored with your DG, with its episode decomposition.

Your delayed-gratification functions are loaded from YOUR clone of cell_research (nothing of yours is copied here).
usage:  python3 check_rulers.py --clone /path/to/cell_research [--exps 100] [--seed 1]
needs:  python >= 3.8, numpy
"""
import argparse, ast, copy, pathlib, random
import numpy as np


def load_authors_functions(clone):
    """Execute only the named function definitions of analysis/delay_gratification_analysis.py (module body not run)."""
    names = ["get_monotonicity", "dedup", "get_discrepency_arr", "get_first_pos", "avg_wandering_range"]
    path = pathlib.Path(clone) / "analysis" / "delay_gratification_analysis.py"
    tree = ast.parse(path.read_text())
    mod = ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names], type_ignores=[])
    ns = {"np": np, "copy": copy, "print": lambda *a, **k: None}   # silence a debug print inside avg_wandering_range
    exec(compile(mod, str(path), "exec"), ns)
    return ns


def inversions(a):
    """Ruler 1: number of pairs i < j with a[i] > a[j] (Kendall distance to sorted)."""
    return sum(1 for i in range(len(a)) for j in range(i + 1, len(a)) if a[i] > a[j])


def inversion_trace(snaps):
    """Inversion count along a trajectory: a full count at the start, then each step that swaps one adjacent pair
    changes it by exactly -1 or +1 (decided by that pair); any other kind of step is recounted in full."""
    out = [inversions(snaps[0])]
    for prev, cur in zip(snaps, snaps[1:]):
        diff = [i for i in range(len(cur)) if cur[i] != prev[i]]
        if len(diff) == 2 and diff[1] == diff[0] + 1:
            out.append(out[-1] + (-1 if prev[diff[0]] > prev[diff[1]] else 1))
        else:
            out.append(inversions(cur))
    return out


def descents(a):
    """Ruler 2: number of adjacent pairs a[i] > a[i+1] (the paper's monotonicity error; same as get_monotonicity)."""
    return sum(1 for i in range(len(a) - 1) if a[i] > a[i + 1])


def footrule(a):
    """Ruler 3: Spearman footrule, sum |a[i] - i| (your get_spearman_distance, for values 0..n-1)."""
    return sum(abs(v - i) for i, v in enumerate(a))


def episodes(fn, mono):
    """Your DG episodes: after de-duplication, runs of same-sign changes; from the first rise, each rise d_i > 0 is
    paired with the following fall d_(i+1) < 0. Returns the list of (setback, recovery) = (d_i, -d_(i+1))."""
    d = fn["get_discrepency_arr"](mono); i = fn["get_first_pos"](d); out = []
    while i + 1 < len(d) and d[i + 1] < 0:
        out.append((d[i], -d[i + 1])); i += 2
    return out


def partition_prediction(vals, frozen):
    """Lemma 4: immovable cells cut the array into segments that never exchange values; sorting each segment
    internally gives the final arrangement, so the final inversion count is fixed by the initial arrangement."""
    a, start = list(vals), 0
    for i in range(len(a) + 1):
        if i == len(a) or frozen[i]:
            a[start:i] = sorted(a[start:i]); start = i + 1
    return inversions(a)


def swaps_per_value(snaps):
    """How many swaps each value takes part in, read from consecutive snapshots."""
    count = {v: 0 for v in snaps[0]}
    for prev, cur in zip(snaps, snaps[1:]):
        for i in range(len(cur)):
            if cur[i] != prev[i]:
                count[cur[i]] += 1
    return {v: c // 1 for v, c in count.items()}


def surplus(trace):
    """C = total travel, C* = net change, B = total of the rises, S = C - C*."""
    d = np.diff(np.asarray(trace, dtype=np.int64))
    C, Cs, B = int(np.abs(d).sum()), int(abs(trace[-1] - trace[0])), int(d[d > 0].sum())
    return C, Cs, B, C - Cs


def textbook_bubble(vals, frozen, movable):
    """Left-to-right bubble passes. A frozen cell never initiates a swap.
    movable=True : an active left neighbour may swap a frozen cell (what the committed BubbleSortCell allows);
    movable=False: a frozen cell is never swapped (a true immovable obstacle)."""
    a, frz, n = list(vals), list(frozen), len(vals)
    snaps = [list(a)]
    for _ in range(n):
        changed = False
        for i in range(n - 1):
            if frz[i] or (frz[i + 1] and not movable):
                continue
            if a[i] > a[i + 1]:
                a[i], a[i + 1] = a[i + 1], a[i]; frz[i], frz[i + 1] = frz[i + 1], frz[i]
                snaps.append(list(a)); changed = True
        if not changed:
            break
    return snaps


def ols_slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    b = np.cov(x, y, bias=True)[0, 1] / np.var(x)
    se = np.sqrt(np.sum((y - y.mean() - b * (x - x.mean())) ** 2) / (len(x) - 2) / np.sum((x - x.mean()) ** 2))
    return b, b - 1.96 * se, b + 1.96 * se


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--clone", required=True)
    ap.add_argument("--exps", type=int, default=100); ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(); fn = load_authors_functions(a.clone); rng = random.Random(a.seed)

    inv_not_minus_one = foot_rises = identity_fail = n_steps = 0
    partition_fail = partition_n = lemma5_fail = lemma5_n = 0
    results = {}
    for movable in (True, False):
        xs, dgs, decomp = [], [], {k: [] for k in range(4)}
        for k in range(4):
            for _ in range(a.exps):
                vals = list(range(100)); rng.shuffle(vals)
                frozen = [False] * 100
                for i in [rng.randint(0, 99) for _ in range(k)]:   # placed with replacement, as in your driver
                    frozen[i] = True
                snaps = textbook_bubble(vals, frozen, movable)
                inv = inversion_trace(snaps); mono = [descents(s) for s in snaps]; foot = [footrule(s) for s in snaps]
                assert mono == [fn["get_monotonicity"](s) for s in snaps]      # ruler 2 is your get_monotonicity
                inv_not_minus_one += int(np.sum(np.diff(inv) != -1)); foot_rises += int(np.sum(np.diff(foot) > 0))
                n_steps += len(inv) - 1
                C, Cs, B, S = surplus(mono)
                if mono[-1] <= mono[0] and S != 2 * B:
                    identity_fail += 1
                if not movable:                                            # Lemma 4 (partition)
                    partition_n += 1; partition_fail += int(inv[-1] != partition_prediction(vals, frozen))
                if k == 0 and inv[-1] == 0:                                # Lemma 5 (per-value swap count)
                    lemma5_n += 1
                    pos = {v: i for i, v in enumerate(vals)}
                    deg = {v: sum(1 for w in vals if w != v and (pos[v] < pos[w]) == (v > w)) for v in vals}
                    lemma5_fail += int(swaps_per_value(snaps) != deg)
                xs.append(k); dgs.append(float(fn["avg_wandering_range"](mono)))
                decomp[k].extend(episodes(fn, mono))
        means = [np.mean([d for x, d in zip(xs, dgs) if x == k]) for k in range(4)]
        results["movable" if movable else "immovable"] = (means, ols_slope(xs, dgs), decomp)

    print(f"Ruler 1 (inversions): swaps that did not remove exactly one inversion: {inv_not_minus_one} of {n_steps}")
    print(f"Ruler 3 (footrule): swaps that raised the footrule: {foot_rises} of {n_steps}")
    print(f"Identity S = 2B on the descent trace (where it ends no higher than it starts): failures = {identity_fail}")
    print(f"Lemma 4 (partition): final inversions differ from the segment-sorted prediction in {partition_fail} of {partition_n} immovable runs")
    print(f"Lemma 5 (swaps of each value = its initial inversion degree): failures in {lemma5_fail} of {lemma5_n} sorted runs")
    print("Your avg_wandering_range on the descent trace of a TEXTBOOK bubble sort (no cell-level policy):")
    for name, (means, (b, lo, hi), dec) in results.items():
        print(f"  frozen cells {name:9s}: DG by 0/1/2/3 frozen = " + " / ".join(f"{m:.3f}" for m in means)
              + f"   slope {b:+.4f} [{lo:+.4f}, {hi:+.4f}]")
        print(f"    episodes per run / mean setback / mean recovery, 0 -> 3 frozen: "
              + "  ".join(f"{len(dec[k]) / a.exps:.0f}/{np.mean([e[0] for e in dec[k]]):.2f}/{np.mean([e[1] for e in dec[k]]):.2f}" for k in range(4)))
    print("Published (cell-view bubble): 0.24 / 0.29 / 0.32 / 0.37, slope about +0.043")


if __name__ == "__main__":
    main()
