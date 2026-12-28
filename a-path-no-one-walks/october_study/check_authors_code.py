#!/usr/bin/env python3
"""Check 2: your committed cell-view BubbleSortCell (cell_research @ 1fd2bd5), run as your frozen-cell driver runs it,
scored with your own avg_wandering_range, plus the same run with frozen cells made truly immovable.
Also: Check 3, a three-line demonstration of the early-exit behaviour of avg_wandering_range.

Everything of yours is imported from YOUR clone at run time; nothing is copied.
usage:  python3 check_authors_code.py --clone /path/to/cell_research [--exps 25] [--poll 1.0] [--seed 1]
        (--poll 0.05 polls faster than your driver; then some runs stop on a rise and the early exit fires)
needs:  python >= 3.8, numpy.  Runs one thread per cell, so expect a few seconds per experiment.
"""
import argparse, ast, copy, pathlib, random, sys, threading, time
import numpy as np


def load_authors_functions(clone):
    names = ["get_monotonicity", "dedup", "get_discrepency_arr", "get_first_pos", "avg_wandering_range"]
    path = pathlib.Path(clone) / "analysis" / "delay_gratification_analysis.py"
    tree = ast.parse(path.read_text())
    mod = ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names], type_ignores=[])
    ns = {"np": np, "copy": copy, "print": lambda *a, **k: None}
    exec(compile(mod, str(path), "exec"), ns)
    return ns


def corrected(fn):
    """Your avg_wandering_range with its early `return res` changed to return the mean, res / n."""
    def f(arr):
        d = fn["get_discrepency_arr"](arr); i = fn["get_first_pos"](d); res, n = 0, 0
        if i >= len(d) - 1:
            return 0
        while i < len(d):
            j = i + 1
            if not (j < len(d)) or d[j] > 0:
                return res / n if n else 0
            res += (-(d[j] + d[i])) / d[i]; n += 1; i += 2
        return res / n if n else 0
    return f


def run_cells(clone, vals, frozen_idx, immovable, poll):
    sys.path.insert(0, str(clone))
    from modules.multithread.StatusProbe import StatusProbe
    from modules.multithread.BubbleSortCell import BubbleSortCell
    from modules.multithread.CellGroup import CellGroup, GroupStatus
    from modules.multithread.MultiThreadCell import CellStatus

    class ImmovableBubbleSortCell(BubbleSortCell):
        """One-line variant: the committed should_move_to accepts an ACTIVE *or FREEZE* target; here only ACTIVE."""
        def should_move_to(self, target_position, check_right):
            t = self.cells[int(target_position[0])] if self.within_boundary(target_position) else None
            if not (self.status == CellStatus.ACTIVE and t is not None and t.status == CellStatus.ACTIVE):
                return False
            return self.value > t.value if check_right else self.value < t.value

    Cls = ImmovableBubbleSortCell if immovable else BubbleSortCell
    lock, probe, n = threading.Lock(), StatusProbe(), len(vals)
    left, right, cells = (0, 1), (n - 1, 1), []
    for i in range(n):
        cells.append(Cls(i + 1, vals[i], lock, (i, 1), cells, left, right, probe, disable_visualization=True))
    group = CellGroup(cells, cells, 0, left, right, GroupStatus.ACTIVE, lock, 1000000000, 1000000000)
    for c in cells:
        c.group = group
    for i in frozen_idx:
        cells[i].set_cell_to_freeze()

    def no_cells_should_move():                       # your driver's stopping rule
        return not any(c.status == CellStatus.SLEEP or (c.status == CellStatus.ACTIVE and c.should_move()) for c in cells)

    lock.acquire()
    for c in cells:
        if c.status != CellStatus.FREEZE:
            c.daemon = True; c.start()
    group.daemon = True; group.start(); lock.release()
    t0 = time.time()
    while not no_cells_should_move() and time.time() - t0 < 600:
        time.sleep(poll)
    lock.acquire()
    for c in cells:
        c.status = CellStatus.INACTIVE
    group.status = GroupStatus.MERGED; lock.release()
    return [list(vals)] + [list(s) for s in probe.sorting_steps], [c.value for c in cells]


def episodes(fn, mono):
    """Your DG episodes as (setback, recovery) pairs (see check_rulers.py)."""
    d = fn["get_discrepency_arr"](mono); i = fn["get_first_pos"](d); out = []
    while i + 1 < len(d) and d[i + 1] < 0:
        out.append((d[i], -d[i + 1])); i += 2
    return out


def inversions(a):
    return sum(1 for i in range(len(a)) for j in range(i + 1, len(a)) if a[i] > a[j])


def slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    b = np.sum((x - x.mean()) * (y - y.mean())) / np.sum((x - x.mean()) ** 2)
    se = np.sqrt(np.sum((y - y.mean() - b * (x - x.mean())) ** 2) / (len(x) - 2) / np.sum((x - x.mean()) ** 2))
    return b, b - 1.96 * se, b + 1.96 * se


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--clone", required=True)
    ap.add_argument("--exps", type=int, default=25); ap.add_argument("--poll", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(); fn = load_authors_functions(a.clone); fix = corrected(fn); rng = random.Random(a.seed)

    # Check 3: the early exit. A trace whose last run is a rise: two complete episodes, then a final rise.
    trace = [10, 12, 6, 9, 3, 5]          # runs: +2, -6, +3, -6, +2  -> episodes (6-2)/2 = 2.0 and (6-3)/3 = 1.0
    print(f"Check 3  trace {trace}: avg_wandering_range = {fn['avg_wandering_range'](trace)}  (mean of episodes = {fix(trace)})")

    for immovable in (False, True):
        xs, dg, dgc, unsorted, ends_up = [], [], [], 0, 0
        dec = {k: [] for k in range(4)}
        for k in range(4):
            for _ in range(a.exps):
                vals = list(range(100)); rng.shuffle(vals)
                frozen_idx = [rng.randint(0, 99) for _ in range(k)]   # with replacement, as your driver
                snaps, final = run_cells(a.clone, vals, frozen_idx, immovable, a.poll)
                mono = [fn["get_monotonicity"](s) for s in snaps]
                xs.append(k); dg.append(fn["avg_wandering_range"](mono)); dgc.append(fix(mono)); dec[k].extend(episodes(fn, mono))
                unsorted += final != sorted(final)
                ends_up += dg[-1] != dgc[-1]
        label = "immovable (one-line variant)" if immovable else "as committed (frozen cells can be swapped)"
        m = [np.mean([d for x, d in zip(xs, dg) if x == k]) for k in range(4)]
        b, lo, hi = slope(xs, dg)
        print(f"Check 2  {label}: DG by 0/1/2/3 frozen = " + " / ".join(f"{v:.3f}" for v in m)
              + f"; slope {b:+.4f} [{lo:+.4f}, {hi:+.4f}]; runs ending unsorted {unsorted}/{len(xs)};"
              + f" runs where the early exit changed DG {ends_up}/{len(xs)}")
        print("         episodes per run / mean setback / mean recovery, 0 -> 3 frozen: "
              + "  ".join(f"{len(dec[k]) / a.exps:.0f}/{np.mean([e[0] for e in dec[k]]):.2f}/{np.mean([e[1] for e in dec[k]]):.2f}" for k in range(4)))
    print("Published (cell-view bubble): 0.24 / 0.29 / 0.32 / 0.37")


if __name__ == "__main__":
    main()
