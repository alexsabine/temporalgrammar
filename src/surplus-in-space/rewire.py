"""B7. Same nodes, rewired: Delaunay triangulation and its minimum spanning tree. Slope b of Surplus against distance.
Needs scipy. Usage: python3 rewire.py <extract.pkl> <label>"""
import sys, re, pickle, collections, numpy as np
from scipy.spatial import Delaunay
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra, minimum_spanning_tree
ns = {'sys': sys}; exec(open(__file__.replace('rewire.py', 'analyze.py')).read().split('frames = [x for x')[0], ns); frame = ns['frame']
def slopes(x):
    mpp = x['G']['micron_per_pixel'] / 1000.0; xy = x['xy'] * mpp; root = x['ntype'].index('F1'); n = len(xy)
    use = np.array([t == 'E' for t in x['ntype']]); rim = np.array([t == 'P' for t in x['ntype']]); D = np.hypot(*(xy - xy[root]).T)
    pts = np.where(use | rim)[0]; jit = xy[pts] + np.random.default_rng(0).normal(0, 1e-6, (len(pts), 2)); tri = Delaunay(jit).simplices
    e = np.unique(np.sort(np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [0, 2]]]), axis=1), axis=0); a, b = pts[e[:, 0]], pts[e[:, 1]]
    keep = ~(rim[a] & rim[b]); a, b = a[keep], b[keep]; w = np.hypot(*(xy[a] - xy[b]).T) + 1e-9
    spoke = np.where(rim)[0]; sa = np.concatenate([a, spoke]); sb = np.concatenate([b, np.full(len(spoke), root)]); sw = np.concatenate([w, D[spoke]])
    G = coo_matrix((sw, (sa, sb)), shape=(n, n)).tocsr(); out = {}
    Gm = coo_matrix((np.concatenate([w, np.full(len(spoke), 1e-9)]), (sa, sb)), shape=(n, n)).tocsr(); T = minimum_spanning_tree(Gm).tocoo()
    Tm = coo_matrix((np.hypot(*(xy[T.row] - xy[T.col]).T) + 1e-9, (T.row, T.col)), shape=(n, n)).tocsr()
    for name, g in (('delaunay', G), ('tree', Tm)):
        P = dijkstra(g, directed=False, indices=root); ok = use & np.isfinite(P) & (D > 0); s = P[ok] - D[ok]
        out[name] = float(np.linalg.lstsq(np.vstack([np.ones(ok.sum()), D[ok]]).T, s, rcond=None)[0][1]); out[name + '_len'] = float(g.sum() - (D[spoke].sum() if name == 'delaunay' else 0))
    out['fungus'] = frame(x)['slope']; return out       # exactly as in analyze.py (nodes the network does not reach are left out)
R = collections.defaultdict(dict)
for x in pickle.load(open(sys.argv[1], 'rb')):
    m = re.match(r'(\w+?)_(\w+)_d(\d+)_(\d+)$', x['name'])
    if m.group(2) in ('ctrl1', 'ctrl2'): R[(m.group(2), int(m.group(4)))][int(m.group(3))] = slopes(x)
days = sorted({d for v in R.values() for d in v}); print(f'== {sys.argv[2]}: slope b (Surplus per mm of direct distance), control trays, median by day')
for k in ('delaunay', 'fungus', 'tree'): print(f'   {k:9}' + ''.join(f'  d{d}: {np.median([v[d][k] for v in R.values() if d in v]):.3f}' for d in days) + '   day8/day1, median tray: %.2f' % np.median([v[8][k] / v[1][k] for v in R.values() if 1 in v and 8 in v]))
for tr in ('ctrl1', 'ctrl2'): print(f'   fungus, {tr} alone' + ''.join(f'  d{d}: {np.median([v[d]["fungus"] for k, v in R.items() if k[0] == tr and d in v]):.3f}' for d in days))
between = sum(v[d]['delaunay'] < v[d]['fungus'] < v[d]['tree'] for v in R.values() for d in v); tot = sum(len(v) for v in R.values()); print(f'   fungus between the two rewirings in {between}/{tot} frames')
