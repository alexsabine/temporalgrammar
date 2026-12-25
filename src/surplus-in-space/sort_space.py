"""B6. Bubble sort: is the Mole's Surplus written into where the children went?
Each child's walk along the line: travel = swaps it took part in, direct = |end place - start place|.
Claim: total (travel - direct) = 2 Inv(w) - F(w) for every route from w (F = Spearman's footrule).
Usage: python3 -I sort_space.py   (exhaustive over every start and every route, n = 3..6)"""
import itertools, json, statistics as st
from functools import lru_cache
def inv(p): return sum(p[i] > p[j] for i in range(len(p)) for j in range(i + 1, len(p)))
def des(p): return sum(p[i] > p[i + 1] for i in range(len(p) - 1))
def foot(p): return sum(abs(v - 1 - i) for i, v in enumerate(p))
out = {}
for n in range(3, 7):
    bad = 0; routes = 0; rows = []
    for w in itertools.permutations(range(1, n + 1)):
        target = 2 * inv(w) - foot(w); mole = []
        # depth-first over every route, carrying each child's travel and the Mole's rises
        stack = [(w, (0,) * n, 0)]
        while stack:
            p, trav, U = stack.pop()
            moves = [i for i in range(n - 1) if p[i] > p[i + 1]]
            if not moves:
                routes += 1; start = {v: i for i, v in enumerate(w)}
                S_space = sum(trav[v - 1] - abs((v - 1) - start[v]) for v in range(1, n + 1))
                bad += S_space != target; mole.append(2 * U); continue
            d0 = des(p)
            for i in moves:
                q = list(p); a, b = q[i], q[i + 1]; q[i], q[i + 1] = b, a; t = list(trav); t[a - 1] += 1; t[b - 1] += 1
                stack.append((tuple(q), tuple(t), U + max(0, des(q) - d0)))
        rows.append((target, st.mean(mole), min(mole), max(mole)))
    xs = [r[0] for r in rows]; ys = [r[1] for r in rows]
    mx, my = st.mean(xs), st.mean(ys); den = (sum((a - mx) ** 2 for a in xs) * sum((b - my) ** 2 for b in ys)) ** .5; r = sum((a - mx) * (b - my) for a, b in zip(xs, ys)) / den if den else float('nan')
    w0 = tuple(range(n, 0, -1)); k = list(itertools.permutations(range(1, n + 1))).index(w0)
    out[n] = dict(starts=len(rows), routes=routes, routes_where_identity_fails=bad, starts_whose_routes_differ_in_mole_surplus=sum(r[2] != r[3] for r in rows),
                  corr_across_starts_space_surplus_vs_mean_mole_surplus=round(r, 3), reversed_line=dict(space_surplus=rows[k][0], mean_mole_surplus=round(rows[k][1], 3), mole_min=rows[k][2], mole_max=rows[k][3]))
    print(n, out[n], flush=True)
json.dump(out, open('sort_space_results.json', 'w'), indent=1)
