"""Read the Nodes, Edges and Graph sheets of every <frame>-results.xlsx in a folder into one compact file.
Usage: python3 -I extract.py <folder of xlsx> <out.pkl>"""
import sys, os, glob, pickle, openpyxl, numpy as np
from multiprocessing import Pool
def one(f):
    try:
        wb = openpyxl.load_workbook(f, read_only=True)
        def rows(n, cols):
            it = wb[n].iter_rows(values_only=True); h = list(next(it)); ix = [h.index(c) for c in cols]
            return [[r[i] for i in ix] for r in it if r[ix[0]] is not None]
        N = rows('Nodes', ['node_ID', 'node_Type', 'node_X_pix', 'node_Y_pix', 'node_Degree', 'node_Distance', 'node_RF'])
        E = rows('Edges', ['EndNodes_1', 'EndNodes_2', 'Type', 'Length'])
        it = wb['Graph'].iter_rows(values_only=True); G = dict(zip(next(it), next(it)))
        return dict(name=G['name'], G=G, nid=np.array([n[0] for n in N]), ntype=[n[1] for n in N], xy=np.array([[n[2], n[3]] for n in N], float), deg=np.array([n[4] for n in N]),
                    dist=np.array([n[5] if n[5] is not None else np.nan for n in N], float), rf=np.array([n[6] if n[6] is not None else np.nan for n in N], float),
                    ea=np.array([e[0] for e in E]), eb=np.array([e[1] for e in E]), etype=[e[2] for e in E], elen=np.array([e[3] for e in E], float))
    except Exception as ex:
        return dict(name=os.path.basename(f), error=repr(ex))
if __name__ == '__main__':
    fs = sorted(glob.glob(os.path.join(sys.argv[1], '*-results.xlsx')))
    with Pool(4) as p: out = p.map(one, fs, chunksize=2)
    pickle.dump(out, open(sys.argv[2], 'wb')); print(len(out), 'frames;', sum('error' in o for o in out), 'unreadable:', [o['name'] for o in out if 'error' in o])
