"""Recompute the numbers of "Does the Eagle Know What Is in the Pit?" (Appendix C).

    python3 code/reproduce.py       # writes results.json in the folder above code/

Checks Lemmas A1-A9 (the tracker lemmas A8-A9 by simulation) and Conjecture C1 for
n <= 8; recomputes Result R1 (Table 2), Result R4 and the October summaries of
Table 3. Standard library only. Paths are taken relative to this file. About two
minutes on a laptop. Random parts use fixed seeds. Lemma numbers follow the
paper's Appendix A. Figures are drawn separately by make_figs.py.
"""
import json
import pathlib
import random
import statistics as st
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import surplus_lab as lab  # noqa: E402

R = {}


# ------------------------------------------------------------ 1. the lemmas, checked
def check_lemmas():
    out = {}
    # A1/A2: every route of every start (n <= 5) and of the reversed six uses the
    # same moves, and S = 2U on the Mole's ruler.
    from itertools import permutations
    ok_moves = ok_s2u = True; routes_checked = 0
    starts = [p for n in range(2, 6) for p in permutations(range(1, n + 1))] + [tuple(range(6, 0, -1))]
    for p in starts:
        mole, eagle, same = lab.enumerate_routes(p)
        ok_moves &= same
        for t, c in mole.items():
            rises = sum(max(0, b - a) for a, b in zip(t, t[1:]))
            ok_s2u &= lab.surplus(t) == 2 * rises
            routes_checked += c
        ok_moves &= all(lab.surplus(t) == 0 for t in eagle)
    out["A1_same_moves_and_eagle_straight"] = ok_moves
    out["A2_S_equals_2U"] = ok_s2u
    # A3 (unit steps): every move of every line of up to 7 elements changes Des by -1, 0 or +1.
    out["A3_unit_steps_n_le_7"] = all(lab.des(q) - lab.des(p) in (-1, 0, 1)
                                   for n in range(2, 8) for p in permutations(range(1, n + 1)) for q in lab.children(p))
    out["routes_checked"] = routes_checked
    # A4: route counts from the reversed line equal Stanley's staircase formula.
    out["A4_route_counts"] = {n: [lab.n_routes(tuple(range(n, 0, -1))), lab.staircase_count(n)] for n in range(2, 9)}
    out["A4_agree"] = all(a == b for a, b in out["A4_route_counts"].values())
    # A7: reversal symmetry of the averaged journey from the reversed line.
    sym = {}
    for n in range(3, 9):
        m, _, _ = lab.averaged_journey(tuple(range(n, 0, -1)))
        L = len(m) - 1
        sym[n] = max(abs(m[k] + m[L - k] - (n - 1)) for k in range(L + 1))
    out["A7_symmetry_max_error"] = sym
    # Conjecture C1: from the reversed line the averaged journey never rises.
    rev = {}
    for n in range(3, 9):
        m, mS, total = lab.averaged_journey(tuple(range(n, 0, -1)))
        rev[n] = dict(routes=total, mean_route_surplus=mS, averaged_surplus=lab.surplus(m),
                      rises_in_average=sum(m[k + 1] > m[k] + 1e-12 for k in range(len(m) - 1)))
    out["C1_reversed_line"] = rev
    # A8/A9: the tracker, formulas against simulation.
    import math
    kal = []
    for Q, Rn in ((1.0, 1.0), (1.0, 4.0), (3.0, 0.5)):
        Ks = (math.sqrt(Q * Q + 4 * Q * Rn) - Q) / (2 * Rn)
        for K in (0.2, Ks, 0.9):
            rng = random.Random(7); x = xh = 0.0; steps = []; errs = []
            for t in range(400000):
                x += rng.gauss(0, math.sqrt(Q)); y = x + rng.gauss(0, math.sqrt(Rn))
                new = xh + K * (y - xh)
                if t > 1000:
                    steps.append(new - xh); errs.append((x - new) ** 2)
                xh = new
            kal.append(dict(Q=Q, R=Rn, K=K, K_star=Ks,
                            step_var_sim=st.pvariance(steps), step_var_formula=K * (Q + 2 * Rn * K) / (2 - K),
                            err_var_sim=st.mean(errs), err_var_formula=((1 - K) ** 2 * Q + K * K * Rn) / (K * (2 - K))))
    out["A8_A9_tracker"] = kal
    out["A8_golden_gain_when_Q_equals_R"] = (math.sqrt(5) - 1) / 2
    return out


# ------------------------------------------------------------ 2. two starts, every route
def exemplars():
    out = {}
    for name, start in (("2431", (2, 4, 3, 1)), ("654321", (6, 5, 4, 3, 2, 1))):
        mole, eagle, same = lab.enumerate_routes(start)
        total = sum(mole.values())
        mean, mS, _ = lab.averaged_journey(start)
        dist = {}
        for t, c in mole.items():
            s = lab.surplus(t); dist[s] = dist.get(s, 0) + c
        walks = sum(c for t, c in mole.items() if all(abs(a - b) < 1e-9 for a, b in zip(t, mean)))
        out[name] = dict(routes=total, moves=len(mean) - 1, distinct_mole_traces=len(mole),
                         distinct_eagle_traces=len(eagle), mole_surplus_distribution=dict(sorted(dist.items())),
                         mean_route_surplus=mS, averaged_journey=mean, averaged_journey_surplus=lab.surplus(mean),
                         routes_walking_the_average=walks,
                         nearest_route_max_gap=min(max(abs(a - b) for a, b in zip(t, mean)) for t in mole),
                         _traces=mole)
    for v in out.values():
        v.pop("_traces")
    return out


# ------------------------------------------------------------ 3. every start
def every_start():
    out = {n: lab.census(n) for n in range(3, 8)}
    return out


# ------------------------------------------------------------ 4. same start, many routes
def same_start():
    rng = random.Random(20261219)
    spread = {}
    for n, (k, reps) in {10: (12, 400), 25: (12, 400), 50: (10, 300), 100: (10, 300), 200: (8, 200)}.items():
        cvs, rate_r, rate_lr, pct = [], [], [], []
        for _ in range(k):
            s = list(range(n)); rng.shuffle(s); L = lab.inv_fast(s)
            S = []
            for _ in range(reps):
                x, mv = lab.random_route_surplus(s, rng); assert mv == L; S.append(x)
            slr, mv = lab.left_to_right_surplus(s); assert mv == L
            cvs.append(st.pstdev(S) / st.mean(S)); rate_r.append(st.mean(S) / L); rate_lr.append(slr / L)
            pct.append(sum(x < slr for x in S) / len(S))
        spread[n] = dict(starts=k, routes_per_start=reps, cv_within_start=st.mean(cvs),
                         surplus_per_move_random=st.mean(rate_r), surplus_per_move_left_to_right=st.mean(rate_lr),
                         left_to_right_percentile=st.mean(pct))
    rng = random.Random(1912)
    share = {}
    for n in (25, 50, 100, 200):
        groups = []
        for _ in range(40):
            s = list(range(n)); rng.shuffle(s)
            groups.append([lab.random_route_surplus(s, rng)[0] for _ in range(100)])

        def frac(gs):
            return st.mean(st.pvariance(g) for g in gs) / st.pvariance([x for g in gs for x in g])
        boots = sorted(frac([groups[rng.randrange(40)] for _ in range(40)]) for _ in range(1000))
        share[n] = dict(share_from_order=frac(groups), ci95=[boots[25], boots[974]])
    return dict(spread=spread, share=share)


# ------------------------------------------------------------ 5. the October 2026 records, read again
def october():
    def corr(x, y):
        mx, my = st.mean(x), st.mean(y)
        sx = sum((a - mx) ** 2 for a in x) ** .5; sy = sum((b - my) ** 2 for b in y) ** .5
        return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy)
    out = {}
    for c in ("cv_movable", "cv_immovable", "cl_movable", "cl_immovable"):
        rows = json.load(open(ROOT / "data" / f"raw_{c}.json"))["rows"]
        for k in range(4):
            r = [x for x in rows if x["frozen"] == k]
            sw = [x["n_swaps"] for x in r]; B = [x["B_adj"] for x in r]; S = [x["S_adj"] for x in r]
            dg = [x["DG_official"] for x in r]; br = [b / w for b, w in zip(B, sw)]
            out[f"{c}|{k}"] = dict(runs=len(r), swaps=st.mean(sw), rises_per_move=st.mean(br),
                                   surplus_per_move=st.mean([s / w for s, w in zip(S, sw)]), score=st.mean(dg),
                                   r_score_rises=corr(dg, br), r_surplus_work=corr(S, sw),
                                   sorted=sum(x["final_inv"] == 0 for x in r),
                                   S_equals_2B=all(x["S_adj"] == 2 * x["B_adj"] for x in r))
    return out


if __name__ == "__main__":
    R["lemmas"] = check_lemmas(); print("lemmas", R["lemmas"], flush=True)
    R["exemplars"] = exemplars(); print("exemplars done", flush=True)
    R["every_start"] = every_start(); print("every start", R["every_start"], flush=True)
    R["same_start"] = same_start(); print("same start", R["same_start"], flush=True)
    R["october"] = october(); print("october done", flush=True)
    (ROOT / "results.json").write_text(json.dumps(R, indent=1))
