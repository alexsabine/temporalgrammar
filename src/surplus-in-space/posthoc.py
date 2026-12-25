"""Checks added AFTER the first results were seen (not bets). Usage: python3 -I posthoc.py <extract.pkl> <label>
1. Is the last number in a file name the tray? Within a treatment, rank the trays by length on each day. If the number is the
   tray, ranks on successive days agree (Spearman near 1); against that, the same with tray numbers shuffled.
2. Tree excess X as a share of length L, by treatment and day.
3. B4 restated correctly: the loss seen in the whole-tray length trace is never more than the loss summed over rings.
4. Any later day in the set (Pv has day 16): old ground against day 1, controls."""
import sys, re, pickle, collections, numpy as np
src = open(__file__.replace('posthoc.py', 'analyze.py')).read().split("frames = [x for x")[0]; ns = {'sys': sys}; exec(src, ns); frame = ns['frame']; RING = 5.0
T = collections.defaultdict(dict)
for x in pickle.load(open(sys.argv[1], 'rb')):
    if 'error' in x: continue
    m = re.match(r'(\w+?)_(\w+)_d(\d+)_(\d+)$', x['name']); T[(m.group(2), int(m.group(4)))][int(m.group(3))] = frame(x)
days = sorted({d for v in T.values() for d in v}); trs = sorted({k[0] for k in T}); rng = np.random.default_rng(1)
rank = lambda a: np.argsort(np.argsort(a)).astype(float)
def rho(shuffle):
    out = []
    for tr in trs:
        for d0, d1 in zip(days, days[1:]):
            ks = [k for k in T if k[0] == tr and d0 in T[k] and d1 in T[k]]
            if len(ks) < 4: continue
            a = np.array([T[k][d0]['L'] for k in ks]); b = np.array([T[k][d1]['L'] for k in ks])
            if shuffle: b = rng.permutation(b)
            out.append(np.corrcoef(rank(a), rank(b))[0, 1])
    return np.array(out)
r = rho(False); sh = np.concatenate([rho(True) for _ in range(200)])
print(f'== {sys.argv[2]}; days present: {days}\n1. rank agreement of tray lengths between successive days, within treatment: median {np.median(r):.2f} over {len(r)} pairs of days (tray numbers shuffled: median {np.median(sh):.2f}, 95th percentile {np.percentile(sh, 95):.2f})')
print('2. X / L by treatment, median over trays, by day:')
for tr in trs: print(f'   {tr:6}' + ''.join(f'  {np.median([v[d]["X"] / v[d]["L"] for k, v in T.items() if k[0] == tr and d in v]):.3f}' for d in days))
viol = n = 0; ratio = []
for k, v in T.items():
    if not all(d in v for d in (1, 2, 4, 8)): continue
    m = max(len(v[d]['ring']) for d in (1, 2, 4, 8)); Q = np.array([np.pad(v[d]['ring'], (0, m - len(v[d]['ring']))) for d in (1, 2, 4, 8)]); dq = np.diff(Q, axis=0)
    whole = -np.minimum(dq.sum(1), 0).sum(); rings = -dq[dq < 0].sum(); n += 1; viol += whole > rings + 1e-6; ratio.append(whole / rings if rings > 0 else np.nan)
print(f'3. loss in the whole-tray trace above loss summed over rings: {viol}/{n} trays; median whole/rings {np.nanmedian(ratio):.2f}; trays whose whole-tray trace shows no loss at all: {int(np.sum(np.array(ratio) == 0))}/{n}')
for d in [d for d in days if d > 8]:
    rows = []
    for k, v in sorted(T.items()):
        if k[0] not in ('ctrl1', 'ctrl2') or 1 not in v or d not in v: continue
        Ro = np.floor(v[1]['R90'] / RING) * RING; nk = int(Ro / RING); rows.append((v[d]['ring'][:nk].sum() / v[1]['ring'][:nk].sum(), v[d]['s'][v[d]['D'] <= Ro].mean() / v[1]['s'][v[1]['D'] <= Ro].mean(), v[d]['L'] / v[1]['L'], v[d]['slope']))
    a = np.array(rows); print(f'4. day {d} against day 1, controls, old ground (n={len(a)}): length ratio median {np.median(a[:, 0]):.2f} (range {a[:, 0].min():.2f}-{a[:, 0].max():.2f}); mean s(v) ratio median {np.median(a[:, 1]):.2f}; whole-tray length ratio median {np.median(a[:, 2]):.2f}; slope b median {np.median(a[:, 3]):.3f}')
