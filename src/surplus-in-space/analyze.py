"""C0, B1-B4 of BETS.md on one species of the Fungal Network Grazer Analysis dataset (Zenodo 10.5281/zenodo.14931953).
Usage: python3 -I analyze.py <extract.pkl> <species label> <out.json>"""
import sys, re, json, pickle, heapq, collections, numpy as np
RING = 5.0; DAYS = [1, 2, 4, 8]; CTRL = ('ctrl1', 'ctrl2')
med = lambda a: float(np.median(a)) if len(a) else float('nan')
def frame(x):
    mpp = x['G']['micron_per_pixel'] / 1000.0; idx = {int(i): k for k, i in enumerate(x['nid'])}; n = len(x['nid'])
    root = x['ntype'].index('F1'); xy = x['xy'] * mpp; D = np.hypot(*(xy - xy[root]).T)
    isE = np.array([t == 'E' for t in x['ntype']]); a = np.array([idx[int(i)] for i in x['ea']]); b = np.array([idx[int(i)] for i in x['eb']])
    eE = np.array([t == 'E' for t in x['etype']]); w = np.where(eE, x['elen'] / 1000.0, np.hypot(*(xy[a] - xy[b]).T))
    adj = [[] for _ in range(n)]
    for i, j, l in zip(a, b, w): adj[i].append((j, l)); adj[j].append((i, l))
    P = np.full(n, np.inf); P[root] = 0; h = [(0.0, root)]
    while h:
        d, v = heapq.heappop(h)
        if d > P[v]: continue
        for o, l in adj[v]:
            if d + l < P[o]: P[o] = d + l; heapq.heappush(h, (P[o], o))
    ok = isE & np.isfinite(x['rf']) & np.isfinite(P) & (D > 0)
    agree = med(np.abs(P[ok] / D[ok] / x['rf'][ok] - 1))
    Dn = x['dist'][ok] / 1000.0; s = Dn * (x['rf'][ok] - 1)                      # Surplus in space of each node, mm (the software's route factor)
    L = float(w[eE].sum()); ed = (D[a] + D[b]) / 2; nr = int(np.ceil(max(D.max(), 1) / RING)) + 1
    ring = np.bincount((ed[eE] // RING).astype(int), weights=w[eE], minlength=nr)
    par = list(range(n))                                                          # minimum spanning tree; the wood block counts as one piece
    def find(i):
        while par[i] != i: par[i] = par[par[i]]; i = par[i]
        return i
    mst = 0.0
    for k in np.argsort(np.where(eE, w, 0)):
        i, j = find(a[k]), find(b[k])
        if i != j: par[i] = j; mst += w[k] if eE[k] else 0
    A = np.vstack([np.ones_like(Dn), Dn]).T; coef = np.linalg.lstsq(A, s, rcond=None)[0]
    return dict(L=L, ring=ring, D=Dn, s=s, agree=agree, centre=xy[root], X=L - mst, tips=x['G']['ntips'], loops=x['G']['cyclomatic'], slope=float(coef[1]), mean_s=float(s.mean()),
                rf_mean=float(np.mean(x['rf'][ok])), R90=float(np.percentile(Dn, 90)), area=x['G']['mycelial_area'])
frames = [x for x in pickle.load(open(sys.argv[1], 'rb')) if 'error' not in x]; sp = sys.argv[2]; T = collections.defaultdict(dict)
for x in frames:
    m = re.match(r'(\w+?)_(\w+)_d(\d+)_(\d+)$', x['name']); T[(m.group(2), int(m.group(4)))][int(m.group(3))] = frame(x)
full = {k: v for k, v in T.items() if all(d in v for d in DAYS)}; say = print; R = dict(species=sp, frames=len(frames), trays=len(T), trays_with_all_four_days=len(full))
say(f'== {sp}: {len(frames)} frames, {len(T)} trays, {len(full)} with all four days')
ag = [f['agree'] for v in T.values() for f in v.values()]; mv = [max(np.hypot(*(v[d]['centre'] - v[1]['centre'])) for d in DAYS[1:]) for v in full.values()]
R['C0a_median_abs_diff_route_factor'] = med(ag); R['C0a_worst'] = float(max(ag)); R['C0b_share_trays_centre_moves_under_3mm'] = float(np.mean(np.array(mv) < 3))
say(f"C0a my route factor against the software's: median abs difference {med(ag):.4f}, worst frame {max(ag):.4f}   {'PASS' if med(ag) < 0.02 else 'FAIL'}")
say(f"C0b wood centre moves under 3 mm between frames in {100 * np.mean(np.array(mv) < 3):.0f}% of trays (median move {med(mv):.2f} mm)   {'PASS' if np.mean(np.array(mv) < 3) >= 0.8 else 'FAIL'}")
say('\nBy treatment and day (median over trays): length mm | mean Surplus s(v) mm | mean route factor | loops | tips | tree excess X mm')
tab = {}
for tr in sorted({k[0] for k in T}):
    row = []
    for d in DAYS:
        fs = [v[d] for k, v in T.items() if k[0] == tr and d in v]
        row.append([med([f[q] for f in fs]) for q in ('L', 'mean_s', 'rf_mean', 'loops', 'tips', 'X')])
    tab[tr] = row; say(f'  {tr:6}' + ''.join(f'  d{d}: {r[0]:6.0f} | {r[1]:5.2f} | {r[2]:.3f} | {r[3]:4.0f} | {r[4]:4.0f} | {r[5]:5.0f}' for d, r in zip(DAYS, row)))
R['by_treatment_day'] = tab
# B1 the record stays put
rows = []
for k, v in sorted(full.items()):
    Ro = np.floor(v[1]['R90'] / RING) * RING; nk = int(Ro / RING); g = lambda d: v[d]['ring'][:nk].sum(); sm = lambda d: v[d]['s'][v[d]['D'] <= Ro].mean()
    rows.append(dict(tray=f'{k[0]}_{k[1]}', ctrl=k[0] in CTRL, old_radius=Ro, len_ratio=g(8) / g(1), s_ratio=sm(8) / sm(1), all_len_ratio=v[8]['L'] / v[1]['L'], area_ratio=v[8]['area'] / v[1]['area']))
c = [r for r in rows if r['ctrl']]; a, b = med([r['len_ratio'] for r in c]), med([r['s_ratio'] for r in c]); inr = lambda z: 0.8 <= z <= 1.25
say(f"\nB1 controls, old ground (median radius {med([r['old_radius'] for r in c]):.0f} mm), day 8 / day 1, by tray:")
for r in c: say(f"  {r['tray']:9} length {r['len_ratio']:.2f}   mean s(v) {r['s_ratio']:.2f}   (whole tray length {r['all_len_ratio']:.2f}, mycelial area {r['area_ratio']:.2f})")
say(f"B1a length ratio, median {a:.2f}: stored-in-place {'HOLDS' if inr(a) else 'FAILS'}      B1b mean s(v) ratio, median {b:.2f}: {'HOLDS' if inr(b) else 'FAILS'}")
R['B1'] = dict(trays=rows, median_len_ratio_ctrl=a, median_s_ratio_ctrl=b, a_holds=inr(a), b_holds=inr(b))
# B2 erasure, B4 coarse time
for r, (k, v) in zip(rows, sorted(full.items())):
    n = max(len(v[d]['ring']) for d in DAYS); Q = np.array([np.pad(v[d]['ring'], (0, n - len(v[d]['ring']))) for d in DAYS]); dq = np.diff(Q, axis=0)
    r['loss_share'] = float(-dq[dq < 0].sum() / v[1]['L']); r['gain_share'] = float(dq[dq > 0].sum() / v[1]['L'])
    Ls = np.array([v[d]['L'] for d in DAYS]); r['S_whole'] = float(np.abs(np.diff(Ls)).sum() - abs(Ls[-1] - Ls[0])); r['S_rings'] = float((np.abs(dq).sum(0) - np.abs(Q[-1] - Q[0])).sum())
lc, lg = med([r['loss_share'] for r in rows if r['ctrl']]), med([r['loss_share'] for r in rows if not r['ctrl']])
say(f"\nB2 ring-resolved loss over days 1-8 as a share of day-1 length: controls median {lc:.3f}, grazed median {lg:.3f}   {'PASS' if lg > lc else 'FAIL'}")
for tr in sorted({r['tray'].rsplit('_', 1)[0] for r in rows}): q = [r for r in rows if r['tray'].rsplit('_', 1)[0] == tr]; say(f"  {tr:6} loss {med([r['loss_share'] for r in q]):.3f}   gain {med([r['gain_share'] for r in q]):.3f}   (n={len(q)})")
R['B2'] = dict(control_median_loss=lc, grazed_median_loss=lg, passed=bool(lg > lc))
viol = sum(r['S_whole'] > r['S_rings'] + 1e-6 for r in rows); ratio = [r['S_whole'] / r['S_rings'] for r in rows if r['S_rings'] > 0]
say(f"\nB4 Surplus of the length trace: whole tray never above the sum over rings: violations {viol}/{len(rows)}   {'PASS' if viol == 0 else 'FAIL'}; median whole/rings {med(ratio):.2f}   {'PASS' if med(ratio) < 0.5 else 'FAIL'} (bet: under 0.5)")
R['B4'] = dict(violations=int(viol), median_ratio=med(ratio))
# B3 Surplus per distance
sl = {d: [v[d]['slope'] for k, v in full.items() if k[0] in CTRL] for d in DAYS}; ch = [v[8]['slope'] / v[1]['slope'] for k, v in full.items() if k[0] in CTRL]
say('\nB3 Surplus per mm of direct distance (slope b), controls, median by day: ' + '  '.join(f'd{d}: {med(sl[d]):.3f}' for d in DAYS) + f"   median tray day8/day1 {med(ch):.2f}")
g1 = all(0.05 <= med(sl[d]) <= 0.25 for d in DAYS); g2 = abs(med(ch) - 1) < 0.25; say(f"   guess 0.05-0.25: {'RIGHT' if g1 else 'WRONG'};  guess changes under 25%: {'RIGHT' if g2 else 'WRONG'}")
R['B3'] = dict(median_slope_by_day={d: med(sl[d]) for d in DAYS}, median_change=med(ch), guess_range_right=bool(g1), guess_stable_right=bool(g2))
json.dump(R, open(sys.argv[3], 'w'), indent=1, default=float)
