#!/usr/bin/env python3
"""checks_layers.py (first published as extra_checks.py): checks for the bubble-sort
mathematics that the two essays' own code does not already cover. In the paper
these give Result R2, Result R3, Corollary 2 and Lemmas A10-A11,
including the worked case that follows Lemma A11.

Covers: hand examples used in "Meeting at the Edges"; what averaging removes
at each move (Corollary 1); the random scheduler on every start of 4 to 7
elements; a spread of moments versus a record of routes; Bradley-Terry on a
contested comparison; the tracker under faster drift and under echo.

Standard library only. Exact arithmetic (fractions) wherever the claim is
exact; simulations use fixed seeds. Writes results_layers.json in the folder above code/.
Run:  python3 code/checks_layers.py        (about 2-4 minutes, most of it n = 7)
"""
import itertools, json, math, os, random, sys, time
from fractions import Fraction as F

OUT = {}
def say(*a): print(*a, flush=True)

# ------------------------------------------------------------------ rulers
def inv(p): return sum(1 for i in range(len(p)) for j in range(i + 1, len(p)) if p[i] > p[j])
def des(p): return sum(1 for i in range(len(p) - 1) if p[i] > p[i + 1])
def moves(p): return [i for i in range(len(p) - 1) if p[i] > p[i + 1]]
def swap(p, i): return p[:i] + (p[i + 1], p[i]) + p[i + 2:]
def travel(t): return sum(abs(t[k + 1] - t[k]) for k in range(len(t) - 1))
def surplus(t): return travel(t) - abs(t[-1] - t[0])

# ------------------------------------------------------------------ 1. hand examples
a, b = (2, 4, 1, 3), swap((2, 4, 1, 3), 1)
OUT["one_move_two_stories"] = {"before": a, "after": b,
    "eagle_before_after": [inv(a), inv(b)], "mole_before_after": [des(a), des(b)]}
assert (inv(a), inv(b), des(a), des(b)) == (3, 2, 1, 2)

dee, eli = [3, 8], [8, 3]                                   # January, June
avg = [(x + y) / 2 for x, y in zip(dee, eli)]
OUT["dee_and_eli"] = {"average_jan_jun": avg, "each_moved": [abs(dee[1] - dee[0]), abs(eli[1] - eli[0])],
                      "average_moved": abs(avg[1] - avg[0])}
assert avg == [5.5, 5.5]

steps = [+1] * 50 + [-1] * 50                              # half up one, half down one
OUT["back_of_envelope"] = {"mean_absolute_step": sum(abs(s) for s in steps) / 100,
                           "absolute_mean_step": abs(sum(steps) / 100)}

# ------------------------------------------------------------------ exact route counting
def lines(n): return list(itertools.permutations(range(1, n + 1)))

def routes_to_sorted(n):
    """N(q): number of routes from q to the sorted line, for every line q."""
    N = {}
    for q in sorted(lines(n), key=inv):
        m = moves(q)
        N[q] = 1 if not m else sum(N[swap(q, i)] for i in m)
    return N

def routes_from(w):
    """N(w -> q) for every q reachable from w, level by level."""
    level, out = {w: 1}, {w: 1}
    while level:
        nxt = {}
        for q, c in level.items():
            for i in moves(q):
                r = swap(q, i); nxt[r] = nxt.get(r, 0) + c
        out.update(nxt); level = nxt
    return out

# ------------------------------------------------------------------ 2. Corollary 1 on every start, n <= 6
def uniform_step_stats(w, N):
    """Per move k: E[step+], E[step-], E|step|, |E step| under the uniform measure on routes of w."""
    fw = routes_from(w); L = inv(w); tot = N[w]
    up = [F(0)] * L; dn = [F(0)] * L
    for q, c in fw.items():
        k = L - inv(q)
        for i in moves(q):
            r = swap(q, i); d = des(r) - des(q); wgt = F(c * N[r], tot)
            if d > 0: up[k] += wgt * d
            elif d < 0: dn[k] -= wgt * d
    return up, dn

ok = True; checked = 0
for n in range(3, 7):
    N = routes_to_sorted(n)
    for w in lines(n):
        if inv(w) == 0: continue
        up, dn = uniform_step_stats(w, N)
        mean = []; fw = routes_from(w); L = inv(w)
        m = [F(0)] * (L + 1)
        for q, c in fw.items(): m[L - inv(q)] += F(c * N[q], N[w]) * des(q)
        ES = 2 * sum(up)                                          # E S = 2 sum E step+
        loss = sum(2 * min(u, d) for u, d in zip(up, dn))         # Corollary 1
        ok &= (ES - surplus(m) == loss) and loss >= 0
        checked += 1
OUT["corollary1_every_start_n3_to_6"] = {"starts_checked": checked, "holds_exactly": ok}
assert ok
say("corollary 1:", checked, "starts, exact")

# ------------------------------------------------------------------ 3. random scheduler, every start n = 4..7
def scheduler_census(n):
    P = lines(n); idx = {p: j for j, p in enumerate(P)}
    D = [des(p) for p in P]; I = [inv(p) for p in P]
    MV = [[(idx[swap(p, i)], des(swap(p, i)) - des(p)) for i in moves(p)] for p in P]
    minrise = [0] * len(P)                                       # least rises to finish, per line
    for j in sorted(range(len(P)), key=lambda j: I[j]):
        if MV[j]: minrise[j] = min(max(d, 0) + minrise[r] for r, d in MV[j])
    some_back = forced = smoother = 0; kept = []
    rev = None
    for w in range(len(P)):
        if I[w] == 0: continue
        L = I[w]; m = [F(0)] * (L + 1); EU = F(0)
        level = {w: F(1)}
        for k in range(L + 1):
            nxt = {}
            for q, pr in level.items():
                m[k] += pr * D[q]
                if not MV[q]: continue
                share = pr / len(MV[q])
                for r, d in MV[q]:
                    if d > 0: EU += share * d
                    nxt[r] = nxt.get(r, 0) + share
            level = nxt
        avgS = surplus(m); ES = 2 * EU
        assert avgS <= ES                                         # Lemma A5 (averaging never adds Surplus)
        if ES > 0:
            some_back += 1; kept.append(avgS / ES)
        if minrise[w] > 0:
            forced += 1
            if avgS < 2 * minrise[w]: smoother += 1
        if P[w] == tuple(range(n, 0, -1)):
            rev = {"averaged_surplus": str(avgS), "averaged_surplus_float": float(avgS),
                   "mean_route_surplus": float(ES), "rises_in_average": sum(1 for k in range(L) if m[k + 1] > m[k])}
    return {"starts": len(P) - 1, "some_route_steps_back": some_back,
            "mean_share_kept": round(float(sum(kept) / len(kept)), 4),
            "force_a_step_back": forced, "average_smoother_than_every_route": smoother,
            "reversed_line": rev}

OUT["random_scheduler"] = {}
for n in range(4, 8):
    t0 = time.time(); OUT["random_scheduler"][str(n)] = scheduler_census(n)
    say("random scheduler n =", n, OUT["random_scheduler"][str(n)], f"{time.time() - t0:.0f}s")
for n in (3, 8):                                                   # reversed line only
    w = tuple(range(n, 0, -1)); L = inv(w); m = [F(0)] * (L + 1); level = {w: F(1)}
    for k in range(L + 1):
        nxt = {}
        for q, pr in level.items():
            m[k] += pr * des(q); mv = moves(q)
            for i in mv:
                r = swap(q, i); nxt[r] = nxt.get(r, 0) + pr / len(mv)
        level = nxt
    OUT["random_scheduler"].setdefault("reversed_only", {})[str(n)] = {
        "rises_in_average": sum(1 for k in range(L) if m[k + 1] > m[k]), "averaged_surplus": str(surplus(m))}
say("reversed only:", OUT["random_scheduler"]["reversed_only"])

# ------------------------------------------------------------------ 4. a spread of moments is not a record of routes
n = 6; w = tuple(range(n, 0, -1)); L = inv(w); N = routes_to_sorted(n); fw = routes_from(w); tot = N[w]
marg = [dict() for _ in range(L + 1)]                              # distribution of the count at each move
pair = [dict() for _ in range(L)]                                  # joint distribution of consecutive counts
for q, c in fw.items():
    k = L - inv(q); marg[k][des(q)] = marg[k].get(des(q), 0) + F(c * N[q], tot)
    for i in moves(q):
        r = swap(q, i); key = (des(q), des(r))
        pair[k][key] = pair[k].get(key, 0) + F(c * N[r], tot)
# (a) independent draws at each move, ends fixed
E_travel = F(0)
for k in range(L):
    E_travel += sum(pa * pb * abs(x - y) for x, pa in marg[k].items() for y, pb in marg[k + 1].items())
prob = {des(w): F(1)}                                              # P(never steps back), by DP on values
for k in range(1, L + 1):
    prob = {y: sum(pr for x, pr in prob.items() if y <= x) * pb for y, pb in marg[k].items()}
indep = {"mean_surplus": float(E_travel - des(w)), "share_never_step_back": float(sum(prob.values()))}
# (b) a chain that keeps each consecutive pair's distribution
E_up = sum(pr * max(0, y - x) for k in range(L) for (x, y), pr in pair[k].items())
prob = {des(w): F(1)}
for k in range(L):
    nxt = {}
    for (x, y), pr in pair[k].items():
        if y <= x and x in prob and marg[k][x] > 0:
            nxt[y] = nxt.get(y, 0) + prob[x] * pr / marg[k][x]
    prob = nxt
chain = {"mean_surplus": float(2 * E_up), "share_never_step_back": float(sum(prob.values()))}
real_S0 = None
OUT["spread_vs_record_reversed6"] = {"independent_moments_exact": indep, "pair_chain_exact": chain,
    "note": "The essays' simulation of (a) with 2x10^5 walks gave 3.6% and 4.69; this is the exact value."}
say("spread vs record:", OUT["spread_vs_record_reversed6"])

# ------------------------------------------------------------------ 5. Bradley-Terry
def bt_mle(p):
    """Maximise p log s(d) + (1-p) log(1-s(d)) by bisection on its derivative p - s(d)."""
    lo, hi = -50.0, 50.0
    for _ in range(200):
        mid = (lo + hi) / 2; s = 1 / (1 + math.exp(-mid))
        lo, hi = (mid, hi) if p - s > 0 else (lo, mid)
    return (lo + hi) / 2
OUT["bradley_terry"] = {f"{k}_of_100": {"mle": round(bt_mle(k / 100), 6), "log_odds": round(math.log(k / (100 - k)), 6)}
                        for k in (50, 60, 75, 90)}
OUT["bradley_terry"]["contested_equals_indifferent"] = abs(bt_mle(0.5)) < 1e-9
say("Bradley-Terry:", OUT["bradley_terry"])

# ------------------------------------------------------------------ 6. the tracker: drift and echo
def E(K, Q=1.0, R=1.0): return ((1 - K) ** 2 * Q + K ** 2 * R) / (K * (2 - K))
def Kstar(Q=1.0, R=1.0): return (math.sqrt(Q * Q + 4 * Q * R) - Q) / (2 * R)
def V(K, Q=1.0, R=1.0): return K * (Q + 2 * R * K) / (2 - K)

tr = {"K_star_Q_eq_R": Kstar(), "golden": (math.sqrt(5) - 1) / 2,
      "step_variance_at_K_star_equals_Q": abs(V(Kstar()) - 1.0) < 1e-12}
tr["drift"] = {f"Q/R={rho}": {"K_star": round(Kstar(rho), 4), "echo_threshold_1_minus_K_star": round(1 - Kstar(rho), 4)}
               for rho in (0.1, 1, 10, 100)}
def best_error_with_echo(a, Q=1.0, R=1.0): return E(min(Kstar(Q, R), 1 - a), Q, R)
tr["echo_best_error_relative_to_no_echo_Q_eq_R"] = {f"{int(a*100)}%": round(best_error_with_echo(a) / E(Kstar()), 3)
                                                     for a in (0.0, 0.2, 0.38, 0.5, 0.7, 0.8, 0.9, 0.95)}

def simulate_echo(a, K, Q=1.0, R=1.0, steps=400_000, seed=7):
    rnd = random.Random(seed); x = xh = 0.0; s = 0.0; burn = 1000
    for t in range(steps + burn):
        x += rnd.gauss(0, math.sqrt(Q))
        y = (1 - a) * (x + rnd.gauss(0, math.sqrt(R))) + a * xh
        xh += K * (y - xh)
        if t >= burn: s += (x - xh) ** 2
    return s / steps
sims = {}
for a in (0.0, 0.5, 0.7, 0.9):
    K = min(1.0, Kstar() / (1 - a))                               # the best usable gain
    sims[f"{int(a*100)}%"] = {"simulated": round(simulate_echo(a, K), 4), "formula": round(E(K * (1 - a)), 4)}
tr["echo_simulation_vs_formula"] = sims
# the same comparison over five seeds, to state the agreement honestly
worst = 0.0
for a in (0.0, 0.5, 0.7, 0.9):
    K = min(1.0, Kstar() / (1 - a))
    for seed in (1, 2, 3, 4, 5):
        worst = max(worst, abs(simulate_echo(a, K, seed=seed) / E(K * (1 - a)) - 1))
tr["echo_simulation_worst_relative_gap_five_seeds"] = round(worst, 4)
# worked case after Lemma A11: the world read once every m steps, Q = R, 10% echo.
# The optimum is attainable while the best gain for drift mQ fits under the cap, K*(mQ, R) <= 1 - a,
# which is the same as mQ/R <= (1 - a)^2 / a.
a = 0.1
tr["every_m_steps_10pct_echo"] = {"limiting_ratio": round((1 - a) ** 2 / a, 4),
    **{f"m={m}": {"K_star": round(Kstar(m, 1.0), 4), "optimum_attainable": Kstar(m, 1.0) <= 1 - a} for m in (7, 8, 9, 10)}}
OUT["tracker"] = tr
say("tracker:", json.dumps(tr, indent=1))

json.dump(OUT, open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results_layers.json"), "w"), indent=1, default=str)
say("wrote results_layers.json")
