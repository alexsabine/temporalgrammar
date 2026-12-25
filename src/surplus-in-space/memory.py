"""M1-M3 of MEMORY_BETS.md. Usage: python3 -I memory.py <label>=<extract.pkl> [...] | tee memory_output.txt"""
import sys, re, json, pickle, collections, numpy as np
src = open(__file__.replace('memory.py', 'analyze.py')).read().split("frames = [x for x")[0]; ns = {'sys': sys}; exec(src, ns); frame = ns['frame']
DAYS = (1, 2, 4, 8); CTRL = ('ctrl1', 'ctrl2'); rows = []
for arg in sys.argv[1:]:
    sp, path = arg.split('='); T = collections.defaultdict(dict); bad = 0
    for x in pickle.load(open(path, 'rb')):
        if 'error' in x: bad += 1; continue
        m = re.match(r'(\w+?)_(\w+)_d(\d+)_(\d+)$', x['name'])
        if m and int(m.group(3)) in DAYS: T[(m.group(2), int(m.group(4)))][int(m.group(3))] = frame(x)
    n0 = len(rows)
    for (tr, k), v in sorted(T.items()):
        if not all(d in v for d in DAYS): continue
        n = max(len(v[d]['ring']) for d in DAYS); dq = np.diff(np.array([np.pad(v[d]['ring'], (0, n - len(v[d]['ring']))) for d in DAYS]), axis=0)
        rows.append(dict(sp=sp, tr=tr, ctrl=tr in CTRL, S=v[1]['rf_mean'] - 1, XL=v[1]['X'] / v[1]['L'], logL=np.log(v[1]['L']), regrow=dq[dq > 0].sum() / v[1]['L'], loss=-dq[dq < 0].sum() / v[1]['L'], net=np.log(v[8]['L'] / v[1]['L'])))
    print(f'{sp}: {len(T)} trays, {len(rows) - n0} with all four days, {bad} unreadable frames')
rng = np.random.default_rng(1)
def test(R, pred, out):
    g = np.array([r['sp'] + r['tr'] for r in R]); G = [np.flatnonzero(g == u) for u in np.unique(g)]; G = [i for i in G if len(i) >= 3]; keep = np.concatenate(G)
    def dm(k): a = np.array([r[k] for r in R], float); b = a.copy(); [b.__setitem__(i, a[i] - a[i].mean()) for i in G]; return b
    x, y, c = dm(pred), dm(out), dm('logL')
    def slope(xv):
        A = np.vstack([xv[keep] / xv[keep].std(), c[keep] / c[keep].std()]).T; return np.linalg.lstsq(A, y[keep] / y[keep].std(), rcond=None)[0][0]
    b = slope(x); perm = []
    for _ in range(5000):
        xp = x.copy(); [xp.__setitem__(i, rng.permutation(x[i])) for i in G]; perm.append(slope(xp))
    return b, float(np.mean(np.abs(perm) >= abs(b))), len(keep), len(G), float(np.corrcoef(x[keep], y[keep])[0, 1])
out = {}
for name, R in (('GRAZED', [r for r in rows if not r['ctrl']]), ('CONTROL', [r for r in rows if r['ctrl']])):
    print(f'\n{name}: standardised slope of the outcome on the day-1 measure, at equal starting length, within species-and-treatment groups')
    for pred, pl in (('S', 'Surplus (route factor - 1)'), ('XL', 'X / L (loops)')):
        for o in ('regrow', 'net', 'loss'):
            b, p, n, k, r = test(R, pred, o); out[f'{name}_{pred}_{o}'] = dict(slope=b, p=p, n=n, groups=k, plain_r=r)
            print(f'   {pl:26} -> {o:7}  slope {b:+.2f}   p {p:.3f}   (plain correlation {r:+.2f}; {n} trays in {k} groups)')
m = out['GRAZED_S_regrow']; print(f"\nM1 memory shows (slope >= 0.3, p < 0.05): {'YES' if m['slope'] >= .3 and m['p'] < .05 else 'NO'}; my guess (|slope| < 0.3, p > 0.05): {'RIGHT' if abs(m['slope']) < .3 and m['p'] > .05 else 'WRONG'}")
m = out['GRAZED_XL_regrow']; print(f"M2 with X / L: memory shows: {'YES' if m['slope'] >= .3 and m['p'] < .05 else 'NO'}; my guess of nothing: {'RIGHT' if abs(m['slope']) < .3 and m['p'] > .05 else 'WRONG'}")
for sp in sorted({r['sp'] for r in rows}):
    R = [r for r in rows if r['sp'] == sp and not r['ctrl']]
    if len(R) >= 10: b, p, n, k, r = test(R, 'S', 'regrow'); print(f'   by species, grazed, Surplus -> regrowth: {sp} slope {b:+.2f}, p {p:.3f}, {n} trays')
json.dump(out, open('memory_results.json', 'w'), indent=1)
