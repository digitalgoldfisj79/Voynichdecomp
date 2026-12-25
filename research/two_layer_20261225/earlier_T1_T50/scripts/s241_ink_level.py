"""T35 step 2: the ink of a line as a level that runs down and jumps at a dip.  Hidden level on a grid; inside a vord it drifts down, with a small chance of a dip per window; at a space, a larger one.
Fitted on the ink alone (no labels, no links).  Glyphs, page and place on the page are taken out by regression, repeated with the fitted level removed.
Usage: python3 s241_ink_level.py fit    -> work/T35/level.pkl   (chance of a dip at every space; the same with the ink within 1.2 letters of the space not used)"""
import sys, json, pickle, re, collections, math, numpy as np
from scipy.optimize import minimize
U_ = re.compile(r'c[ktpf]h|ch|sh|[a-z]').findall
def data():
    W = pickle.load(open('work/T35/win.pkl', 'rb')); K = pickle.load(open('work/T33_inkkey_nodraw.pkl', 'rb')); P = json.load(open('work/T14_pages_scale.json')); by = collections.defaultdict(dict); [by[k['f'], k['line']].__setitem__(k['i'], (i, k)) for i, k in K.items() if P[k['f']]['cw'] >= 13]; L = []
    for (f, ln), d in sorted(by.items()): v = [(None, d[1][1]['L'], W[d[1][0]][0])] + [(d[i][0], d[i][1]['R'], W[d[i][0]][1]) for i in sorted(d)]; L.append(dict(f=f, line=ln, H=d[1][1]['H'], vords=v))
    return L
def widths(L):
    """letter widths of each glyph, by least squares on the vord widths (in windows)"""
    A, y = [], []; g = collections.Counter(x for l in L for _, w, z in l['vords'] for x in U_(re.sub('[^a-z]', '', w))); G = [k for k, n in g.items() if n >= 40]; ix = {k: i for i, k in enumerate(G)}
    for l in L:
        for _, w, z in l['vords']:
            u = U_(re.sub('[^a-z]', '', w))
            if z and u and all(x in ix for x in u): r = np.zeros(len(G)); [r.__setitem__(ix[x], r[ix[x]] + 1) for x in u]; A.append(r); y.append(len(z))
    b = np.linalg.lstsq(np.array(A), np.array(y, float), rcond=None)[0]; return {k: max(.35, float(b[i])) for k, i in ix.items()}
def table(L):
    """one row per window"""
    wd = widths(L); R = []
    for li, l in enumerate(L):
        for vi, (sid, w, z) in enumerate(l['vords']):
            u = U_(re.sub('[^a-z]', '', w)) or ['?']
            if not z: R.append((li, vi, 0, 0, np.nan, 0, l['f'], '?', '?', '?', 0., 0.)); continue
            c = np.cumsum([wd.get(x, .8) for x in u]); c = c / c[-1]; n = len(z)
            for j, (d, k, x, y) in enumerate(z): q = min(int(np.searchsorted(c, (j + .5) / n)), len(u) - 1); R.append((li, vi, j, n, d, k, l['f'], u[q], u[q - 1] if q else '^', u[q + 1] if q + 1 < len(u) else '$', x, y))
    return R
def dummies(cols, y, least=30):
    """sparse additive fit by sweeps; returns the fitted part"""
    e = y.copy(); ok = np.isfinite(e); C = []
    for c in cols: n = collections.Counter(x for x, o in zip(c, ok) if o); g = collections.defaultdict(list); [g[x if n[x] >= least else 'rare'].append(i) for i, x in enumerate(c) if ok[i]]; C.append([np.array(v) for v in g.values()])
    f = np.zeros(len(y))
    for _ in range(15):
        for G in C:
            for v in G: m = (e[v] - f[v]).mean(); f[v] += m
    return f
import ctypes
SO = ctypes.CDLL('work/T35/s242_level.so'); SO.level.restype = ctypes.c_double; dp = np.ctypeslib.ndpointer(float, flags='C'); ip = np.ctypeslib.ndpointer(np.int32, flags='C')
NAMES = ['drift', 'log drift spread', 'log wobble', 'wobble inside', 'wobble at space', 'dip inside', 'dip at space', 'fresh level', 'log fresh spread', 'log noise', 'start level', 'log start spread']
P0 = np.array([.01, math.log(.04), math.log(.12), -3., -2., -4., -1.6, .15, math.log(.15), math.log(.07), 0., math.log(.2)])
def level(p, st, y, kind, full=False):
    if not full: return SO.level(np.ascontiguousarray(p, float).ctypes.data_as(ctypes.c_void_p), len(st) - 1, st.ctypes.data_as(ctypes.c_void_p), y.ctypes.data_as(ctypes.c_void_p), kind.ctypes.data_as(ctypes.c_void_p), None, None, None)
    o = [np.zeros(len(y)) for _ in range(3)]; ll = SO.level(np.ascontiguousarray(p, float).ctypes.data_as(ctypes.c_void_p), len(st) - 1, st.ctypes.data_as(ctypes.c_void_p), y.ctypes.data_as(ctypes.c_void_p), kind.ctypes.data_as(ctypes.c_void_p), *(x.ctypes.data_as(ctypes.c_void_p) for x in o)); return (ll, *o)
def steps_of(R): kind = np.array([3 if (r[1] == 0 and r[2] == 0) else (2 if r[2] == 0 else 1) for r in R], np.int32); st = np.array([i for i, r in enumerate(R) if r[1] == 0 and r[2] == 0] + [len(R)], np.int32); return kind, st
sg = lambda v: 1 / (1 + math.exp(-v))
def show(p): return f'runs down {p[0]:+.4f} a window (spread {math.exp(p[1]):.3f}) | wobble {math.exp(p[2]):.3f}, per window {sg(p[3]):.3f}, at a space {sg(p[4]):.3f} | DIP per window inside a vord {sg(p[5]):.4f}, at a space {sg(p[6]):.3f} | fresh level {p[7]:+.2f} (SD {math.exp(p[8]):.2f}) | noise {math.exp(p[9]):.3f}'
if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'fit':
    L = data(); R = table(L); y = np.array([r[4] for r in R], float); pg = [r[6] for r in R]; g = [r[7] for r in R]; tri = [(r[8], r[7], r[9]) for r in R]; edge = [(r[2] == 0, r[2] == r[3] - 1) for r in R]; ge = list(zip(g, edge)); xy = np.array([[r[10], r[11]] for r in R]); lev = np.zeros(len(y)); p = P0.copy(); kind, st = steps_of(R); print(len(st) - 1, 'lines', len(R), 'windows', flush=True)
    for it in range(5):
        z = y - lev; f = dummies([pg, g, tri, ge, [r[8] for r in R], [r[9] for r in R]], z); r = z - f          # page, glyph, neighbours, edges
        for q in sorted(set(pg)): k = np.array([a == q for a in pg]) & np.isfinite(r); Z = np.c_[np.ones(k.sum()), (xy[k] - xy[k].mean(0)) / 500]; b = np.linalg.lstsq(Z, r[k], rcond=None)[0]; f[k] += Z @ b
        res = y - f; lo = np.array([0, -5, -3.5, -7, -7, -9, -6, -.4, -4, -4, -1, -4]); hi = np.array([.08, -2., -.7, 0, 0, -1.5, 1.5, .8, -.5, -1.5, 1, 0]); obj = lambda v: -level(np.clip(v, lo, hi), st, res, kind) + 1e3 * float((np.maximum(v - hi, 0) + np.maximum(lo - v, 0)).sum())
        for _ in range(2 if it == 0 else 1): o = minimize(obj, p, method='Nelder-Mead', options=dict(maxiter=900 if it == 0 else 450, xatol=2e-3, fatol=.3, adaptive=True)); p = np.clip(o.x, lo, hi)
        ll, D, DM, lev = level(p, st, res, kind, True); print(f'round {it}: log-likelihood {ll:.1f} | {show(p)} | mean chance at spaces {D[kind == 2].mean():.3f}, inside per window {D[kind == 1].mean():.4f}', flush=True)
    out = {}
    for i, r in enumerate(R):
        if r[2] == 0 and r[1] > 0: out[L[r[0]]['vords'][r[1]][0]] = (float(D[i]), float(DM[i]), float(lev[i - 1]), float(lev[i]))
    pickle.dump(dict(p=p.tolist(), names=NAMES, dip=out, D=D.astype(np.float32), res=res.astype(np.float32), lev=lev.astype(np.float32), kind=kind, start=st, rows=[(L[r[0]]['f'], L[r[0]]['line'], r[1], r[2], r[3]) for r in R]), open('work/T35/level.pkl', 'wb')); print('saved', len(out), 'spaces')
