"""G0-G6 of BETS.md on nebius/SWE-agent-trajectories. Needs pyarrow, numpy, scipy.
Fetch: https://huggingface.co/api/datasets/nebius/SWE-agent-trajectories/parquet/default/train/<k>.parquet
Usage: python3 agents.py <shard.parquet> [more shards] | tee agents_output.txt"""
import sys, re, json, collections, numpy as np, pyarrow.parquet as pq
from scipy.stats import rankdata
ST = re.compile(r'\(Open file: (.*?)\)\s*\n\(Current directory: (.*?)\)'); DIFF = re.compile(r'^diff --git a/(\S+) b/', re.M)
parts = lambda p: [x for x in p.split('/') if x]
def tree(a, b):
    c = 0
    while c < len(a) and c < len(b) and a[c] == b[c]: c += 1
    return len(a) + len(b) - 2 * c
def surplus(t): st = np.diff(t); return float(np.abs(st).sum() - abs(t[-1] - t[0])), float(st[st > 0].sum())
rows = []; nobs = nread = nruns = nempty = 0
for f in sys.argv[1:]:
    pf = pq.ParquetFile(f)
    for g in range(pf.num_row_groups):
        for r in pf.read_row_group(g, columns=['instance_id', 'model_name', 'target', 'trajectory', 'generated_patch']).to_pylist():
            nruns += 1; files = DIFF.findall(r['generated_patch'] or '')
            if not files: nempty += 1; continue
            places = []; root = None
            for m in r['trajectory'][2:]:
                if m['role'] != 'user': continue
                nobs += 1; s = ST.search(m['text'] or '')
                if not s: continue
                nread += 1; root = root or s.group(2); places.append(s.group(1) if s.group(1) != 'n/a' else s.group(2))
            if len(places) < 3: continue
            dest = [parts(root + '/' + x) for x in files]; d = np.array([min(tree(parts(p), q) for q in dest) for p in places], float)
            S, away = surplus(d); k = (len(d) - 1) // 5 * 5; S5 = surplus(d[:k + 1][::5])[0] if k >= 5 else np.nan; Sk = surplus(d[:k + 1])[0] if k >= 5 else np.nan
            out = [not (p == root or p.startswith(root + '/')) for p in places]
            rows.append(dict(id=r['instance_id'], model=r['model_name'], ok=bool(r['target']), n=len(d), S=S, gap=abs(S - 2 * away) if d[-1] <= d[0] else 0.0, hit=bool((d == 0).any()), S5=S5, Sk=Sk, out=any(out), travel=float(np.abs(np.diff(d)).sum()), dmax=float(d.max())))
A = lambda k: np.array([r[k] for r in rows]); ok, S, n = A('ok'), A('S'), A('n'); med = np.median; say = print
def auc(x, fail): rk = rankdata(x); a, b = fail.sum(), (~fail).sum(); return (rk[fail].sum() - a * (a + 1) / 2) / (a * b)
say(f'{nruns} runs; {nempty} with an empty patch left out; {len(rows)} used; resolved {ok.sum()} ({100 * ok.mean():.1f}%), failed {(~ok).sum()}')
say(f'G0 place read at {100 * nread / nobs:.1f}% of steps ({"PASS" if nread / nobs >= .95 else "FAIL"}); destination visited in {100 * A("hit").mean():.1f}% of runs ({"PASS" if A("hit").mean() >= .9 else "FAIL"}); largest |S - 2 x moves away| where the run ends no further than it began: {A("gap").max():.1e}')
say(f'   median run: {med(n):.0f} steps, travel {med(A("travel")):.0f}, Surplus {med(S):.0f}, furthest from destination {med(A("dmax")):.0f} tree steps')
say(f'G1 median Surplus: failed {med(S[~ok]):.1f}, resolved {med(S[ok]):.1f}; means {S[~ok].mean():.2f}, {S[ok].mean():.2f}   {"RIGHT" if med(S[~ok]) > med(S[ok]) else "WRONG"}')
o = np.argsort(n, kind='stable'); wins = 0; say('G2 by length class (median steps): failed / resolved median Surplus [mean]')
for c in np.array_split(o, 4):
    a, b = S[c][~ok[c]], S[c][ok[c]]; w = med(a) > med(b); wins += w; say(f'   {med(n[c]):4.0f} steps: {med(a):5.1f} / {med(b):5.1f}   [{a.mean():.2f} / {b.mean():.2f}]   n = {len(a)} / {len(b)}   {"failed higher" if w else "not higher"}')
say(f'   failed higher in {wins} of 4   guess at least 3: {"RIGHT" if wins >= 3 else "WRONG"}')
by = collections.defaultdict(lambda: ([], []))
for r in rows: by[r['id']][r['ok']].append(r['S'])
diffs = np.array([np.mean(v[0]) - np.mean(v[1]) for v in by.values() if v[0] and v[1]]); share = (diffs > 0).mean()
say(f'G3 issues with both a failed and a resolved run: {len(diffs)}; failed minus resolved Surplus above zero in {100 * share:.1f}% (below zero {100 * (diffs < 0).mean():.1f}%, equal {100 * (diffs == 0).mean():.1f}%); median difference {med(diffs):.2f}   guess over 55%: {"RIGHT" if share > .55 else "WRONG"}')
dn = np.array([np.mean([x for x in []] or [0]) for _ in []])  # placeholder kept empty
byn = collections.defaultdict(lambda: ([], []))
for r in rows: byn[r['id']][r['ok']].append(r['n'])
dl = np.array([np.mean(v[0]) - np.mean(v[1]) for v in byn.values() if v[0] and v[1]]); say(f'   same issues, run length: failed minus resolved above zero in {100 * (dl > 0).mean():.1f}%; median difference {med(dl):.1f} steps')
aS, aN, aR = auc(S, ~ok), auc(n, ~ok), auc(S / n, ~ok)
say(f'G4 chance a failed run ranks above a resolved one: by Surplus {aS:.3f}, by length {aN:.3f}, by Surplus per step {aR:.3f}   guess Surplus 0.55-0.65: {"RIGHT" if .55 <= aS <= .65 else "WRONG"}; no better than length: {"RIGHT" if aS <= aN + .03 else "WRONG"}')
S5, Sk = A('S5'), A('Sk'); v = np.isfinite(S5) & (Sk > 0); viol = int((S5[np.isfinite(S5)] > Sk[np.isfinite(S5)] + 1e-9).sum()); keep = med(S5[v] / Sk[v])
say(f'G5 every 5th step above every step: {viol} runs ({"PASS" if viol == 0 else "FAIL"}); share of Surplus kept, median run {keep:.2f}   guess under half: {"RIGHT" if keep < .5 else "WRONG"}')
out = A('out'); say(f'G6 runs that leave the starting directory at least once: {100 * out.mean():.1f}% (guess 5-30%: {"RIGHT" if .05 <= out.mean() <= .30 else "WRONG"}); failure rate {100 * (~ok)[out].mean():.1f}% among them, {100 * (~ok)[~out].mean():.1f}% among the rest   {"RIGHT" if (~ok)[out].mean() > (~ok)[~out].mean() else "WRONG"}')
say(f'   median Surplus: runs that left {med(S[out]):.0f}, runs that did not {med(S[~out]):.0f}; median steps {med(n[out]):.0f}, {med(n[~out]):.0f}')
json.dump(dict(runs=nruns, used=len(rows), resolved=int(ok.sum()), G1=[med(S[~ok]), med(S[ok])], G2_wins=int(wins), G3_share=share, G3_n=len(diffs), G4=dict(S=aS, n=aN, rate=aR), G5_keep=keep, G6=dict(left=out.mean(), fail_left=(~ok)[out].mean(), fail_rest=(~ok)[~out].mean())), open('agents_results.json', 'w'), indent=1, default=float)
