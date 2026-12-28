#!/usr/bin/env python3
"""DG-RULER (2026-10-20) runner. Generates the held-out trajectories AFTER the freeze, its Bitcoin attestation and the
owner-signed tag. Adapted from MP-REBUS C7 (checks/c7_authors_code_runner.py on claude/busy-franklin-yvjak0): the
authors' cell-view bubble sort (Zhangtaining/cell_research @ 1fd2bd5) is imported at run time by path from a clone
outside Phoenix and never copied; their analysis functions are executed from their file by parsing.

Draw rule (fixed before data): the seed of experiment e at frozen count k in condition c is
  int(sha256(f"{BLOCK_HASH}|{c}|{k}|{e}").hexdigest()[:16], 16)
where BLOCK_HASH is the hash of the Bitcoin block at height H_draw = (height of the block attesting FREEZE.json) + 6,
read from two independent explorers that must agree. Shuffle and frozen placement use random.Random(seed).

usage: python3 -I run_dg.py --clone CLONE --out RUNS_DIR --block-hash HASH --height H [--exps 100] [--smoke]
Writes RUNS_DIR/raw_<condition>.json (per-experiment metrics) and RUNS_DIR/run_provenance.json.
"""
import argparse, ast, hashlib, json, os, pathlib, random, sys, threading, time
import numpy as np

def sha256(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def extract_functions(path, names):
    """execute only the named top-level function definitions of a file (the module body is not run)."""
    tree = ast.parse(pathlib.Path(path).read_text())
    mod = ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names], type_ignores=[])
    ns = {"np": np, "copy": __import__("copy")}
    exec(compile(mod, str(path), "exec"), ns)
    return {k: ns[k] for k in names}


# ---------- rulers ----------
def inversions(a):
    n = len(a); c = 0
    for i in range(n):
        ai = a[i]
        for j in range(i + 1, n):
            if ai > a[j]:
                c += 1
    return c


def path_stats(e):
    e = np.asarray(e, float)
    C = float(np.abs(np.diff(e)).sum()); Cs = float(abs(e[-1] - e[0]))
    return {"C": C, "Cstar": Cs, "S": C - Cs}


def episode_diagnostics(mono_trace, frozen_pos_trace, steps_cell_types):
    """decompose the authors' DG: runs of +1 / -1 after dedup; which +1 swaps occur within one cell of a frozen position."""
    arr = []
    idx = []
    for k, x in enumerate(mono_trace):
        if not arr or arr[-1] != x:
            arr.append(x); idx.append(k)
    diffs = [arr[i] - arr[i - 1] for i in range(1, len(arr))]
    runs, run_idx = [], []
    if diffs:
        x = diffs[0]; start = 0
        for i in range(1, len(diffs)):
            if diffs[i - 1] * diffs[i] > 0:
                x += diffs[i]
            else:
                runs.append(x); run_idx.append(start); x = diffs[i]; start = i
        runs.append(x); run_idx.append(start)
    first = next((k for k, d in enumerate(runs) if d > 0), len(runs))
    episodes = []
    i = first
    while i < len(runs) - 1:
        j = i + 1
        if runs[j] > 0:
            break
        episodes.append({"inc": float(runs[i]), "dec": float(-runs[j]), "change": float((-runs[j] - runs[i]) / runs[i])})
        i += 2
    # +1 swaps near frozen cells: a swap at snapshot k is "near frozen" if any frozen position is within 1 of a changed position
    near, tot = 0, 0
    if steps_cell_types is not None and len(steps_cell_types) == len(mono_trace):
        prev_vals = None
        for k in range(1, len(mono_trace)):
            if mono_trace[k] - mono_trace[k - 1] == 1:
                tot += 1
                vals_k = [c[2] for c in steps_cell_types[k]]; vals_p = [c[2] for c in steps_cell_types[k - 1]]
                changed = [p for p in range(len(vals_k)) if vals_k[p] != vals_p[p]]
                frozen = [p for p, c in enumerate(steps_cell_types[k]) if c[3] == 1]
                if any(abs(p - f) <= 1 for p in changed for f in frozen):
                    near += 1
    return {"n_episodes": len(episodes), "mean_inc": float(np.mean([e["inc"] for e in episodes])) if episodes else 0.0,
            "mean_dec": float(np.mean([e["dec"] for e in episodes])) if episodes else 0.0,
            "last_episode_share": float(episodes[-1]["change"] / sum(e["change"] for e in episodes)) if episodes and sum(e["change"] for e in episodes) != 0 else 0.0,
            "frac_plus1_swaps_near_frozen": (near / tot) if tot else 0.0, "n_plus1_swaps": tot}


# ---------- conventional baselines (Phoenix's; not the authors') ----------
def classical_bubble_frozen(vals, frozen, movable):
    """left-to-right passes; a frozen cell never initiates; movable: an active left neighbour may swap it; immovable: never swapped."""
    a = list(vals); frz = list(frozen); n = len(a)
    snaps = [list(a)]
    for _ in range(n):
        changed = False
        for i in range(n - 1):
            if frz[i]:
                continue
            if frz[i + 1] and not movable:
                continue
            if a[i] > a[i + 1]:
                a[i], a[i + 1] = a[i + 1], a[i]; frz[i], frz[i + 1] = frz[i + 1], frz[i]; changed = True
                snaps.append(list(a))
        if not changed:
            break
    return snaps


# ---------- the authors' threaded run ----------
def run_authors_bubble(clone, vals, frozen_idx, immovable, poll=1.0):
    sys.path.insert(0, str(clone))
    from modules.multithread.StatusProbe import StatusProbe
    from modules.multithread.BubbleSortCell import BubbleSortCell
    from modules.multithread.CellGroup import CellGroup, GroupStatus
    from modules.multithread.MultiThreadCell import CellStatus

    class ImmovableBubbleSortCell(BubbleSortCell):
        """documented variant: a frozen target cannot be swapped (the committed code allows ACTIVE or FREEZE targets)."""
        def should_move_to(self, target_position, check_right):
            if not (self.status == CellStatus.ACTIVE and self.within_boundary(target_position)
                    and self.cells[int(target_position[0])].status == CellStatus.ACTIVE):
                return False
            return self.value > self.cells[int(target_position[0])].value if check_right else self.value < self.cells[int(target_position[0])].value

    Cls = ImmovableBubbleSortCell if immovable else BubbleSortCell
    lock = threading.Lock(); probe = StatusProbe()
    n = len(vals); left, right = (0, 1), (n - 1, 1); cells = []
    for i in range(n):
        cells.append(Cls(i + 1, vals[i], lock, (i, 1), cells, left, right, probe, disable_visualization=True))
    group = CellGroup(cells, cells, 0, left, right, GroupStatus.ACTIVE, lock, 1000000000, 1000000000)
    for c in cells:
        c.group = group
    for i in frozen_idx:
        cells[i].set_cell_to_freeze()
    # the driver's no_cells_should_move
    def no_cells_should_move():
        for c in cells:
            if c.status == CellStatus.SLEEP:
                return False
            if c.status == CellStatus.ACTIVE and c.should_move():
                return False
        return True
    lock.acquire()
    for c in cells:
        if c.status != CellStatus.FREEZE:
            c.daemon = True; c.start()
    group.daemon = True; group.start()
    lock.release()
    t0 = time.time()
    while not no_cells_should_move():
        time.sleep(poll)
        if time.time() - t0 > 600:
            break
    lock.acquire()
    for c in cells:
        c.status = CellStatus.INACTIVE
    group.status = GroupStatus.MERGED
    lock.release()
    for c in cells:
        if c.is_alive():
            c.join(timeout=2)
    group.join(timeout=2)
    final = [c.value for c in cells]
    return {"steps": [vals] + [list(s) for s in probe.sorting_steps], "cell_types": [[[0, 0, v, 1 if i in frozen_idx else 0] for i, v in enumerate(vals)]] + probe.cell_types,  # index 0: the initial state in the authors' snapshot format
            "swap_count": probe.swap_count, "compare_and_swap_count": probe.compare_and_swap_count,
            "frozen_attempts": probe.frozen_swap_attempts, "final": final, "seconds": time.time() - t0}



FN_NAMES = ["get_monotonicity", "dedup", "get_discrepency_arr", "get_first_pos", "avg_wandering_range", "get_max_delay_gratification"]


def corrected_avg_wandering_range(fn):
    """the authors' avg_wandering_range with its two early `return res` exits changed to return the mean (res / n)."""
    def f(arr):
        d_arr = fn["get_discrepency_arr"](arr); i = fn["get_first_pos"](d_arr); res = 0; n = 0
        if i >= len(d_arr) - 1:
            return 0
        while i < len(d_arr):
            j = i + 1
            if not (j < len(d_arr)) or d_arr[j] > 0:
                return res / n if n else 0
            res += (-(d_arr[j] + d_arr[i])) / d_arr[i]; n += 1; i += 2
        return res / n if n else 0
    return f


def backward_travel(e):
    """B = total of error-raising steps; C = sum |step|; C* = |end - start|; S = C - C*."""
    e = np.asarray(e, dtype=np.int64); d = np.diff(e)
    C = int(np.abs(d).sum()); Cs = int(abs(e[-1] - e[0])); B = int(d[d > 0].sum())
    return {"C": C, "Cstar": Cs, "S": C - Cs, "B": B}


def metrics(snaps, fn, fix):
    mono = [fn["get_monotonicity"](s) for s in snaps]
    inv = [inversions(s) for s in snaps]
    dg_off = float(fn["avg_wandering_range"](mono)) if len(mono) else 0.0
    dg_fix = float(fix(mono)) if len(mono) else 0.0
    d = fn["get_discrepency_arr"](mono)
    ba, bi = backward_travel(mono), backward_travel(inv)
    steps_inv = np.diff(np.asarray(inv, dtype=np.int64))
    return {"DG_official": dg_off, "DG_corrected": dg_fix, "ends_on_increase": bool(d and d[-1] > 0),
            "S_adj": ba["S"], "B_adj": ba["B"], "C_adj": ba["C"], "Cstar_adj": ba["Cstar"],
            "S_inv": bi["S"], "B_inv": bi["B"], "inv_steps_not_minus1": int((steps_inv != -1).sum()),
            "initial_inv": int(inv[0]), "final_inv": int(inv[-1]), "n_swaps": len(snaps) - 1}


def seed_for(block_hash, cond, k, e):
    return int(hashlib.sha256(f"{block_hash}|{cond}|{k}|{e}".encode()).hexdigest()[:16], 16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clone", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--block-hash", required=True); ap.add_argument("--height", type=int, required=True)
    ap.add_argument("--exps", type=int, default=100); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--conditions", default="cv_movable,cv_immovable,cl_movable,cl_immovable")
    ap.add_argument("--poll", type=float, default=1.0)
    a = ap.parse_args()
    clone = pathlib.Path(a.clone); out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    files = ["modules/multithread/BubbleSortCell.py", "modules/multithread/MultiThreadCell.py", "modules/multithread/CellGroup.py",
             "modules/multithread/StatusProbe.py", "analysis/delay_gratification_analysis.py", "multithread_cell_sorting_with_frozen_steps.py"]
    prov = {"clone_commit": os.popen(f"git -C {clone} rev-parse HEAD").read().strip(), "sha256": {f: sha256(clone / f) for f in files},
            "python": sys.version.split()[0], "numpy": np.__version__, "block_height": a.height, "block_hash": a.block_hash,
            "exps": 1 if a.smoke else a.exps, "poll_seconds": a.poll, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    fn = extract_functions(clone / "analysis/delay_gratification_analysis.py", FN_NAMES)
    fix = corrected_avg_wandering_range(fn)
    import builtins
    exps = 1 if a.smoke else a.exps
    for cond in a.conditions.split(","):
        rows = []
        for k in (0, 1, 2, 3):
            for e in range(exps):
                rng = random.Random(seed_for(a.block_hash, cond, k, e))
                vals = list(range(100)); rng.shuffle(vals)
                frozen_idx = [rng.randint(0, 99) for _ in range(k)]  # with replacement, as the authors' driver
                if cond.startswith("cv"):
                    r = run_authors_bubble(clone, vals, frozen_idx, immovable=(cond == "cv_immovable"), poll=a.poll); snaps = r["steps"]
                else:
                    frozen = [False] * 100
                    for i in frozen_idx:
                        frozen[i] = True
                    snaps = classical_bubble_frozen(vals, frozen, movable=(cond == "cl_movable"))
                _p = builtins.print; builtins.print = lambda *x, **y: None   # the authors' function prints negative segments
                try:
                    m = metrics(snaps, fn, fix)
                finally:
                    builtins.print = _p
                m.update({"condition": cond, "frozen": k, "exp": e}); rows.append(m)
            print(cond, k, "done", flush=True)
        (out / f"raw_{cond}.json").write_text(json.dumps({"condition": cond, "rows": rows}, sort_keys=True, indent=0))
    prov["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out / "run_provenance.json").write_text(json.dumps(prov, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
