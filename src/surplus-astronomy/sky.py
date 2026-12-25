"""A1-A7 of BETS.md. Needs: pip install ephem numpy. Usage: python3 sky.py | tee sky_output.txt"""
import ephem, json, numpy as np
D0, D1 = ephem.Date('1900/1/1'), ephem.Date('2100/1/1'); days = np.arange(int(D1 - D0) + 1); DEG = 180 / np.pi
names = ['Sun', 'Moon', 'Mercury', 'Venus', 'Mars', 'Jupiter', 'Saturn', 'Uranus', 'Neptune', 'Pluto']
geo = {n: np.empty(len(days)) for n in names}; hel = {n: np.empty((len(days), 3)) for n in names}
for i, k in enumerate(days):
    d = ephem.Date(D0 + int(k))
    for n in names:
        b = getattr(ephem, n)(); b.compute(d); geo[n][i] = float(ephem.Ecliptic(b, epoch=d).lon)
        hel[n][i] = (float(b.hlon), float(b.hlat), b.earth_distance if n == 'Sun' else (0 if n == 'Moon' else b.sun_distance))
unwrap = lambda a: np.unwrap(a) * DEG
def surplus(t): st = np.diff(t); return float(np.abs(st).sum() - abs(t[-1] - t[0])), float(-st[st < 0].sum()), abs(float(t[-1] - t[0]))
def spells(t): back = np.diff(t) < 0; return int(np.sum(back[1:] & ~back[:-1]) + back[0])
R = {}; guess4 = dict(Mercury=630, Venus=125, Mars=94, Jupiter=183, Saturn=193, Uranus=198, Neptune=199, Pluto=199)
guess5 = dict(Mercury=(.20, .30), Venus=(.04, .07), Mars=(.05, .10), Jupiter=(.5, .7), Saturn=(.9, 1.2), Uranus=(1.6, 2.1), Neptune=(2.2, 2.9))
print('body      Eagle S   Mole S (deg)  direct (deg)  S/direct  spells  mean arc back  share of days back  |S - 2 x back|   S read every 30 d   every 365 d')
for n in names:
    g = unwrap(geo[n]); S, U, C = surplus(g); h = unwrap(hel[n][:, 0]); Sh = surplus(h)[0] if n != 'Moon' else float('nan'); k = spells(g)
    S30 = surplus(g[::30][: (len(g) - 1) // 30 + 1])[0]; S365 = surplus(g[::365])[0]
    # same ends for the theorem: compare over the stretch the 30-day reading covers
    last = ((len(g) - 1) // 30) * 30; Sd = surplus(g[: last + 1])[0]
    R[n] = dict(eagle_S=Sh, mole_S=S, direct=C, S_per_degree=S / C, spells=k, mean_arc=U / k if k else 0, share_back=float(np.mean(np.diff(g) < 0)), lemma2_gap=abs(S - 2 * U), S_30=S30, S_daily_same_ends=Sd, S_365=S365)
    print(f"{n:8} {Sh:8.4f}  {S:10.2f}   {C:10.1f}    {S / C:7.4f}   {k:4d}     {U / k if k else 0:6.2f}          {np.mean(np.diff(g) < 0):.3f}           {abs(S - 2 * U):.1e}        {S30:10.2f}       {S365:8.2f}")
P = names[2:]
print('\nA1 Eagle sees no Surplus (Mercury to Pluto):', 'PASS' if all(R[n]['eagle_S'] < 1e-6 for n in P) else 'FAIL')
print('A2 Sun and Moon from Earth, S = 0:', 'PASS' if R['Sun']['mole_S'] < 1e-6 and R['Moon']['mole_S'] < 1e-6 else 'FAIL')
print('A3 S = 2 x backward arcs:', 'PASS' if all(R[n]['lemma2_gap'] < 1e-6 for n in names) else 'FAIL')
print('A4 spells, found / guessed:', '  '.join(f"{n} {R[n]['spells']}/{guess4[n]}" for n in P), '  ', sum(abs(R[n]['spells'] - guess4[n]) <= 2 for n in P), 'of 8 within 2')
print('A5 S per degree, found (guessed range):', '  '.join(f"{n} {R[n]['S_per_degree']:.3f} ({a}-{b}){'' if a <= R[n]['S_per_degree'] <= b else ' WRONG'}" for n, (a, b) in guess5.items()))
out = ['Mars', 'Jupiter', 'Saturn', 'Uranus', 'Neptune']; print('   rising at every step from Mars to Neptune:', 'yes' if all(R[a]['S_per_degree'] < R[b]['S_per_degree'] for a, b in zip(out, out[1:])) else 'no', f"   (Pluto {R['Pluto']['S_per_degree']:.3f})")
print('A6 30-day reading never above daily (same ends):', 'PASS' if all(R[n]['S_30'] <= R[n]['S_daily_same_ends'] + 1e-9 for n in names) else 'FAIL', '; share of Surplus still seen at 30 days:', '  '.join(f"{n} {R[n]['S_30'] / R[n]['S_daily_same_ends']:.2f}" for n in P))
print('   read every 365 days, no Surplus for Jupiter to Pluto:', '  '.join(f"{n} {R[n]['S_365']:.2f}" for n in P[3:]), '  ', 'RIGHT' if all(R[n]['S_365'] < 1e-6 for n in P[3:]) else 'WRONG')
# A7 another watcher
def xyz(n): lon, lat, r = hel[n].T; return np.array([r * np.cos(lat) * np.cos(lon), r * np.cos(lat) * np.sin(lon)])
earth = xyz('Sun'); mars = xyz('Mars'); jup = xyz('Jupiter'); view = lambda target, frm: unwrap(np.arctan2(*(target - frm)[::-1]))
je = view(jup, earth); gap = np.abs((je - unwrap(geo['Jupiter']) + 180) % 360 - 180).max(); jm = view(jup, mars); em = view(earth, mars); se = view(0 * earth, earth)
r = lambda t: surplus(t)[0] / surplus(t)[2]
print(f"\nA7 instrument: Jupiter from Earth, built from heliocentric places, against the library: largest gap {gap:.3f} deg   {'PASS' if gap < 0.1 else 'FAIL'}")
print(f"   Jupiter, S per degree: from Earth {r(je):.3f}, from Mars {r(jm):.3f}   {'RIGHT' if r(jm) > r(je) else 'WRONG'}")
print(f"   Earth seen from Mars: S per degree {r(em):.3f}, {spells(em)} spells; Sun seen from Earth: {r(se):.3f}   {'RIGHT' if r(em) > 0 and r(se) < 1e-9 else 'WRONG'}")
R['A7'] = dict(instrument_gap_deg=float(gap), jupiter_from_earth=r(je), jupiter_from_mars=r(jm), earth_from_mars=r(em), earth_from_mars_spells=spells(em))
json.dump(R, open('sky_results.json', 'w'), indent=1)
