"""W0-W4 of web_BETS.md on Tempel et al. 2014 (VizieR J/MNRAS/438/3465).
Fetch (any VizieR mirror):
  .../viz-bin/asu-tsv?-source=J/MNRAS/438/3465/table2&-out=ID,IDpt,x,y,z,D&-out.max=unlimited  -> t2.tsv
  .../viz-bin/asu-tsv?-source=J/MNRAS/438/3465/table1&-out=ID,Npts,Len,Ng1&-out.max=unlimited  -> t1.tsv
Usage: python3 -I web.py <folder with t1.tsv, t2.tsv> | tee web_output.txt"""
import sys, json, numpy as np
def load(f):
    rows = [l.split('\t') for l in open(f) if l.strip() and not l.startswith('#')][3:]
    return np.array([[float(v) for v in r] for r in rows if len(r) > 1 and r[0].strip()])
d = sys.argv[1]; P = load(d + '/t2.tsv'); T = load(d + '/t1.tsv'); cat = {int(r[0]): r for r in T}
ids = P[:, 0].astype(int); cut = np.flatnonzero(np.diff(ids)) + 1; F = []
for seg in np.split(np.arange(len(P)), cut):
    xyz = P[seg, 2:5]; L = np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum(); e = xyz[-1] - xyz[0]; D = np.linalg.norm(e); mid = xyz.mean(0)
    cosang = abs(e @ mid) / (D * np.linalg.norm(mid)); c = cat[int(ids[seg[0]])]
    F.append((L, D, c[2], P[seg, 5].mean(), np.degrees(np.arccos(min(1, cosang))), c[3]))
L, D, Lc, dist, ang, ng = np.array(F).T; s = L - D; rf = L / D; med = np.median; R = {}
agree = med(np.abs(L / Lc - 1)); print(f'{len(L)} filaments. W0 my length against the catalogue: median abs difference {agree:.4f}   {"PASS" if agree < 0.02 else "FAIL"}')
b, a = np.polyfit(D, s, 1); print(f'W1 s = a + b D: b = {b:.4f}, a = {a:.3f} Mpc/h; median route factor {med(rf):.4f}; median length {med(L):.1f}, longest {L.max():.1f} Mpc/h   guess 0.02-0.15: {"RIGHT" if 0.02 <= b <= 0.15 else "WRONG"}')
def classes(key, k=4): o = np.argsort(key); return np.array_split(o, k)
c = classes(L); m = [med(rf[i]) for i in c]; rise = m[-1] / m[0] - 1
print('W2 median route factor by length class (median length Mpc/h): ' + '  '.join(f'{med(L[i]):.1f}: {x:.4f}' for i, x in zip(c, m)) + f'   rise {100 * rise:.1f}%   guess under 10%: {"RIGHT" if rise < 0.10 else "WRONG"}')
print('   Surplus above 1 (route factor - 1) by class: ' + '  '.join(f'{x - 1:.4f}' for x in m))
c = classes(dist); m = [med(rf[i]) for i in c]; den = [med(ng[i] / L[i]) for i in c]; ch = m[-1] / m[0] - 1; dn = den[-1] / den[0] - 1
print('W3 by distance from us (median Mpc/h): ' + '  '.join(f'{med(dist[i]):.0f}: rf {x:.4f}, galaxies/Mpc {g:.2f}, length {med(L[i]):.1f}' for i, x, g in zip(c, m, den)))
print(f'   route factor changes {100 * ch:+.1f}% (guess under 5%: {"RIGHT" if abs(ch) < 0.05 else "WRONG"}); galaxies per Mpc {100 * dn:+.0f}% (guess falls by over a third: {"RIGHT" if dn < -1 / 3 else "WRONG"})')
los, acr = ang <= 30, ang >= 60; q = s / D; x, y = med(q[los]), med(q[acr]); diff = x / y - 1
print(f'W4 Surplus per Mpc (s/D), median: along the line of sight {x:.4f} (n={los.sum()}), across it {y:.4f} (n={acr.sum()}); difference {100 * diff:+.1f}%   guess over 10%: {"RIGHT" if abs(diff) > 0.10 else "WRONG"}')
print(f'   filaments expected in each group if directions were random: along {len(L) * (1 - np.cos(np.radians(30))):.0f}, across {len(L) * np.cos(np.radians(60)):.0f}; median length along {med(L[los]):.1f}, across {med(L[acr]):.1f} Mpc/h')
json.dump(dict(n=len(L), W0=agree, W1_b=b, W1_a=a, median_rf=med(rf), W2_rise=rise, W3_rf_change=ch, W3_density_change=dn, W4_along=x, W4_across=y, W4_n_along=int(los.sum()), W4_n_across=int(acr.sum())), open('web_results.json', 'w'), indent=1, default=float)
