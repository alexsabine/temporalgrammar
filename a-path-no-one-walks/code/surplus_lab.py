"""surplus_lab: the computations behind "How the Mole Became the Eagle" (Sabine, 2026b)
and "Does the Eagle Know What Is in the Pit?".

A line of n elements ("children" in the code) is a permutation of 1..n. A move swaps two neighbours
standing in the wrong order. The Eagle's count is the number of inversions,
the Mole's count is the number of descents. A route is a sequence of moves
from a start to the sorted line. Surplus on a ruler is travel minus direct
distance: S = sum |delta| - |end - start|.

Everything here is exact (enumeration or dynamic programming) except
`random_route_surplus`, which samples one route with a random scheduler.
"""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import permutations
from math import factorial


# ---------------------------------------------------------------- rulers
def des(p):
    """The Mole's count: neighbours out of order."""
    return sum(p[i] > p[i + 1] for i in range(len(p) - 1))


def inv(p):
    """The Eagle's count: pairs out of order, however far apart."""
    return sum(p[i] > p[j] for i in range(len(p)) for j in range(i + 1, len(p)))


def inv_fast(a):
    """Inversions by merge sort, for long lines."""
    def rec(x):
        if len(x) < 2:
            return x, 0
        m = len(x) // 2
        l, a1 = rec(x[:m]); r, a2 = rec(x[m:])
        out, i, j, c = [], 0, 0, a1 + a2
        while i < len(l) and j < len(r):
            if l[i] <= r[j]:
                out.append(l[i]); i += 1
            else:
                out.append(r[j]); j += 1; c += len(l) - i
        return out + l[i:] + r[j:], c
    return rec(list(a))[1]


def surplus(trace):
    travel = sum(abs(b - a) for a, b in zip(trace, trace[1:]))
    return travel - abs(trace[-1] - trace[0])


# ---------------------------------------------------------------- moves
def children(p):
    """Lines reachable from p in one move."""
    out = []
    for i in range(len(p) - 1):
        if p[i] > p[i + 1]:
            q = list(p); q[i], q[i + 1] = q[i + 1], q[i]
            out.append(tuple(q))
    return out


@lru_cache(maxsize=None)
def n_routes(p):
    """Number of routes from p to the sorted line (reduced words of p)."""
    ch = children(p)
    return 1 if not ch else sum(n_routes(q) for q in ch)


def staircase_count(n):
    """Stanley's formula for the routes from the reversed line: the number of
    standard Young tableaux of staircase shape (n-1, n-2, ..., 1)."""
    N = n * (n - 1) // 2
    hooks = 1
    for i in range(n - 1):                       # row i has n-1-i boxes
        for j in range(n - 1 - i):
            arm = n - 2 - i - j
            leg = n - 2 - i - j
            hooks *= arm + leg + 1
    return factorial(N) // hooks


# ---------------------------------------------------------------- every route of one start
def enumerate_routes(start):
    """Walk every route. Returns the multiset of Mole traces, the multiset of
    Eagle traces, and whether every route used exactly the start's inversion pairs."""
    start = tuple(start)
    pairs = frozenset((start[i], start[j]) for i in range(len(start))
                      for j in range(i + 1, len(start)) if start[i] > start[j])
    mole, eagle = Counter(), Counter()
    same_moves = True

    def dfs(p, mt, et, used):
        nonlocal same_moves
        ch = [i for i in range(len(p) - 1) if p[i] > p[i + 1]]
        if not ch:
            if frozenset(used) != pairs or len(used) != len(pairs):
                same_moves = False
            mole[tuple(mt)] += 1; eagle[tuple(et)] += 1
            return
        for i in ch:
            q = list(p); q[i], q[i + 1] = q[i + 1], q[i]; q = tuple(q)
            used.append((p[i], p[i + 1]))
            dfs(q, mt + [des(q)], et + [inv(q)], used)
            used.pop()

    dfs(start, [des(start)], [inv(start)], [])
    return mole, eagle, same_moves


# ---------------------------------------------------------------- the averaged journey, exactly
def averaged_journey(start):
    """Mean Mole count after each move, over all routes weighted equally,
    computed by dynamic programming (Lemma A6). Also returns the mean route Surplus."""
    start = tuple(start)
    L, total = inv(start), n_routes(start)
    layer = {start: 1}
    mean = [float(des(start))]
    exp_rises = 0.0
    for _ in range(L):
        nxt = defaultdict(int)
        for q, w in layer.items():
            dq = des(q)
            for r in children(q):
                nxt[r] += w
                rise = des(r) - dq
                if rise > 0:
                    exp_rises += w * n_routes(r) * rise / total
        layer = nxt
        mean.append(sum(w * n_routes(q) * des(q) for q, w in layer.items()) / total)
    return mean, 2 * exp_rises, total


def min_max_surplus(start):
    """Smallest and largest Mole Surplus over all routes of a start."""
    @lru_cache(maxsize=None)
    def best(q):
        ch = children(q)
        if not ch:
            return (0, 0)
        lo, hi = 10 ** 9, -1
        for r in ch:
            rise = max(0, des(r) - des(q))
            a, b = best(r)
            lo, hi = min(lo, rise + a), max(hi, rise + b)
        return (lo, hi)
    lo, hi = best(tuple(start))
    return 2 * lo, 2 * hi


def census(n, eps=1e-9):
    """Every start of n elements: how much Surplus does averaging keep?"""
    c = Counter(); ratios = []
    for p in permutations(range(1, n + 1)):
        if inv(p) == 0:
            continue
        mean, mS, _ = averaged_journey(p)
        aS = surplus(mean)
        lo, hi = min_max_surplus(p)
        assert aS <= mS + 1e-7                   # Lemma A5 (averaging never adds Surplus)
        c["starts"] += 1
        c["routes_differ_in_surplus"] += hi > lo
        if mS > eps:
            c["some_route_steps_back"] += 1
            c["averaged_surplus_zero"] += aS < eps
            ratios.append(aS / mS)
        if lo > 0:
            c["every_route_steps_back"] += 1
            c["average_smoother_than_every_route"] += aS < lo - 1e-7
    out = dict(c)
    out["mean_share_kept"] = sum(ratios) / len(ratios) if ratios else None
    return out


# ---------------------------------------------------------------- long lines, sampled
def random_route_surplus(start, rng):
    """One route chosen by a random scheduler: at each step swap a uniformly
    chosen out-of-order neighbour pair. Returns (Mole Surplus, moves)."""
    a = list(start); n = len(a)
    desc = [i for i in range(n - 1) if a[i] > a[i + 1]]
    pos = {i: k for k, i in enumerate(desc)}
    rises = moves = 0

    def add(i):
        if i not in pos and 0 <= i < n - 1 and a[i] > a[i + 1]:
            pos[i] = len(desc); desc.append(i)

    def drop(i):
        k = pos.pop(i, None)
        if k is not None:
            last = desc.pop()
            if last != i:
                desc[k] = last; pos[last] = k

    while desc:
        i = desc[rng.randrange(len(desc))]
        before = len(desc)
        for j in (i - 1, i, i + 1):
            drop(j)
        a[i], a[i + 1] = a[i + 1], a[i]
        for j in (i - 1, i, i + 1):
            add(j)
        rises += max(0, len(desc) - before)
        moves += 1
    return 2 * rises, moves


def left_to_right_surplus(start):
    """Textbook bubble passes, left to right. Returns (Mole Surplus, moves)."""
    a = list(start); n = len(a); rises = moves = 0
    swapped = True
    while swapped:
        swapped = False
        for i in range(n - 1):
            if a[i] > a[i + 1]:
                lo, hi = max(0, i - 1), min(n - 1, i + 2)
                before = sum(a[j] > a[j + 1] for j in range(lo, hi))
                a[i], a[i + 1] = a[i + 1], a[i]
                after = sum(a[j] > a[j + 1] for j in range(lo, hi))
                rises += max(0, after - before); moves += 1; swapped = True
    return 2 * rises, moves
