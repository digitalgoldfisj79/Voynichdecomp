"""T32 Stage A: split the link between neighbouring vords into what the touching glyphs carry and what the others carry.
Conditional choice model with ridge: which vord of the page follows this one?  Scored on held-out pages, bits a junction.
Usage: python3 s191_links.py dev | period | herbal"""
import sys, os, re, json, pickle, collections, numpy as np
from scipy.optimize import minimize
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); os.chdir('/home/claude'); UNIT = re.compile(r'c[ktpf]h|ch|sh|[a-z]'); U = UNIT.findall; LEN = lambda w: min(len(w), 7)
def left(w): return (w[-1], (w[0] if len(w) > 1 else '-'), (w[-2] if len(w) > 1 else '-'), LEN(w))            # touching, first, last but one, length
def right(w): return (w[0], (w[1] if len(w) > 1 else '-'), (w[-1] if len(w) > 1 else '-'), LEN(w))             # touching, second, last, length
import ctypes; LIB = ctypes.CDLL('/home/claude/work/liblinks.so'); _i = np.ctypeslib.ndpointer(np.int32, flags='C'); _d = np.ctypeslib.ndpointer(np.float64, flags='C'); LIB.ll.restype = ctypes.c_double; LIB.ll.argtypes = [_i, ctypes.c_int, _i, _i, ctypes.c_int, _d, _d, ctypes.c_int]; LIB.gain.argtypes = [_i, ctypes.c_int, _i, _i, ctypes.c_int, _d, _d]; LIB.gain.restype = None
class Links:
    """pairs = list of (page, left vord units, right vord units)"""
    def __init__(s, pairs, folds=10, seed=0):
        s.pg = np.unique([p[0] for p in pairs], return_inverse=True)[1]; s.n = len(pairs); s.A, s.KA = s.code([left(p[1]) for p in pairs]); s.B, s.KB = s.code([right(p[2]) for p in pairs]); s.fold = np.random.default_rng(seed).permutation(s.pg.max() + 1)[s.pg] % folds; s.folds = folds; s.cache = {}
    @staticmethod
    def code(F): c = [np.unique([str(x[k]) for x in F], return_inverse=True)[1] for k in range(4)]; return np.array(c), [int(x.max()) + 1 for x in c]
    def rows(s, same):
        """every junction with every candidate partner on its page (same first glyph only, if asked)"""
        if same not in s.cache:
            I, J = [], []
            for p in range(s.pg.max() + 1):
                ix = np.where(s.pg == p)[0]
                for i in ix: c = ix[s.B[0, ix] == s.B[0, i]] if same else ix; I.append(np.full(len(c), i)); J.append(c)
            I = np.concatenate(I); J = np.concatenate(J); s.cache[same] = (I, J, np.r_[0, np.where(np.diff(I))[0] + 1], (I == J))
        return s.cache[same]
    def score(s, tabs, same, ridges, warm=None):
        """log2 gain of the real partner over a random one of its candidates, for every junction, from pages left out of the fit.  ridges: one per table.  warm: starting values per fold"""
        I, J, st, hit = s.rows(same); off = 0; X = []; rv = []
        for (a, b), r in zip(tabs, ridges): X.append(off + s.A[a][I] * s.KB[b] + s.B[b][J]); m = s.KA[a] * s.KB[b]; off += m; rv.append(np.full(m, float(r)))
        X = np.ascontiguousarray(np.array(X).T, dtype=np.int32); rv = np.concatenate(rv); T = X.shape[1]; sz = np.diff(np.r_[st, len(I)]); g = np.zeros(s.n); s.th = []; hr = np.where(hit)[0]; who = I[st]; fo = s.fold[who]          # the blocks run page by page: who = the junction each block belongs to
        for k in range(s.folds):
            def sub(js): rows = np.concatenate([np.arange(st[j], st[j] + sz[j]) for j in js]) if len(js) else np.zeros(0, int); ss = np.r_[0, np.cumsum(sz[js])].astype(np.int32); return np.ascontiguousarray(X[rows]), ss, (ss[:-1] + (hr[js] - st[js])).astype(np.int32)
            key = ('sub', same, tuple(tabs), k)
            if key not in s.cache: s.cache[key] = (sub(np.where(fo != k)[0]), sub(np.where(fo == k)[0]))
            (Xt, stt, ht), (Xe, ste, he) = s.cache[key]
            def f(th): gr = np.zeros(off); v = LIB.ll(Xt, T, stt, ht, len(ht), th, gr, off); return -(v - .5 * (rv * th) @ th), -(gr - rv * th)
            th = minimize(f, np.zeros(off) if warm is None else warm[k], jac=True, method='L-BFGS-B', options=dict(maxiter=60)).x; o = np.zeros(len(he)); LIB.gain(Xe, T, ste, he, len(he), th, o); g[who[fo == k]] = o; s.th.append(th)
        return g
    TOUCH = [(0, 0)]; LFAR = [(1, 0), (2, 0), (3, 0)]; RFAR = [(0, 1), (0, 2), (0, 3)]; BFAR = [(a, b) for a in (1, 2, 3) for b in (1, 2, 3)]
    def best(s, tabs, same, fixed, grid):
        """the last tables' ridge chosen from the grid by the held-out gain; fixed: ridges of the tables before them"""
        o = []; w = None
        for r in grid: g = s.score(tabs, same, list(fixed) + [r] * (len(tabs) - len(fixed)), w); w = s.th; o.append((g.mean(), r, g))
        return max(o, key=lambda x: x[0])
    def split(s):
        _, rt, t = s.best(s.TOUCH, False, [], (1, 3, 10, 30)); _, rl, lf = s.best(s.TOUCH + s.LFAR, False, [rt], (10, 30, 100, 300)); _, rr, rf = s.best(s.RFAR, True, [], (10, 30, 100, 300)); _, rb, bf = s.best(s.RFAR + s.BFAR, True, [rr] * 3, (30, 100, 300, 1000)); s.r = (rt, rl, rr, rb); return dict(touch=t, left=lf - t, right=rf, both=bf - rf)
def summary(L, S, rg, n=1000):
    pg = L.pg; P = pg.max() + 1; o = {}; tot = {k: np.bincount(pg, weights=v, minlength=P) for k, v in S.items()}; c = np.bincount(pg, minlength=P); ix = rg.integers(0, P, (n, P)); far = tot['left'] + tot['right'] + tot['both']
    for k, v in tot.items(): b = v[ix].sum(1) / c[ix].sum(1); o[k] = (float(v.sum() / c.sum()), float(b.std()))
    b = far[ix].sum(1) / c[ix].sum(1); o['far'] = (float(far.sum() / c.sum()), float(b.std())); return o
def share(o): return o['touch'][0] / max(o['touch'][0] + max(o['left'][0], 0) + max(o['right'][0], 0) + max(o['both'][0], 0), 1e-9)
def regroup(lines, npages=86, per=32):
    """inside junctions of a running text, cut to herbal A's size: npages groups of per"""
    P = [(list(l[i]), list(l[i + 1])) for l in lines for i in range(1, len(l) - 2)][:npages * per]; return [(k // per, a, b) for k, (a, b) in enumerate(P)]
def herbal_pairs():
    """herbal A, plain spaces inside the line, the 2,740 of T31b; widths returned separately and not looked at here"""
    src = open('scripts/s147_row_test.py').read().split("rg = np.random.default_rng(20262600")[0]; ns = {'__name__': 'R'}; av = sys.argv; sys.argv = ['x', 'real']; exec(compile(src, 's147', 'exec'), ns); sys.argv = av; OK = {p for p, _, _ in ns['herbalA']('ZLZB')}
    MK = pickle.load(open('work/s76_mymarks.pkl', 'rb')); R = pickle.load(open('work/s76_breaks.pkl', 'rb'))['rows']; nl = collections.Counter((r['f'], r['ln']) for r in R)
    X = [r for r in R if r['f'] in OK and 'P' in r['u'] and r['kind'] == 0 and MK.get((r['f'], r['ln'], r['i'])) == 1 and 0 < r['i'] < nl[(r['f'], r['ln'])] - 1 and re.fullmatch('[a-z]+', r['L']) and re.fullmatch('[a-z]+', r['R'])]; return [(r['f'], U(r['L']), U(r['R'])) for r in X], X
def period(names=None):
    T = pickle.load(open('work/T28_texts.pkl', 'rb'))['T']; return {k: [l for b in v['blocks'] for l in b] for k, v in T.items() if names is None or k in names}
def one(a): k, P = a; L = Links(P); S = L.split(); return k, summary(L, S, np.random.default_rng(1)), L.n, L.r
if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor; M = sys.argv[1]
    def contact_only(b, seed, sd):
        """known answer: Notation Four's vords, partners redrawn on the page by last and first glyph alone"""
        P = regroup([[U(w) for w in l['vords']] for p in b for l in p['lines']]); rg = np.random.default_rng(seed); fs = sorted({x[2][0] for x in P}); ls = sorted({x[1][-1] for x in P}); W = rg.normal(0, sd, (len(ls), len(fs))); Q = []
        for g in range(86):
            ix = [x for x in P if x[0] == g]; Rs = [x[2] for x in ix]
            for x in ix: w = np.exp([W[ls.index(x[1][-1]), fs.index(r[0])] for r in Rs]); Q.append((g, x[1], Rs[int(rg.choice(len(Rs), p=w / w.sum()))]))
        return Q
    def show(k, o, n, r): print(f"{k[:36]:36s} n {n:5d} | touch {o['touch'][0]:+.4f} ({o['touch'][1]:.4f}) | left-far {o['left'][0]:+.4f} | right-far {o['right'][0]:+.4f} | both-far {o['both'][0]:+.4f} | far together {o['far'][0]:+.4f} ({o['far'][1]:.4f}) | share at the touch {share(o):.0%} | ridges {r}", flush=True)
    used = {g: [o['text'] for o in json.load(open('work/T28_bounds.json')) if o['group'] == g] for g in ('prose', 'verse by the line', 'records')}; OUT = {}
    if M in ('dev', 'heldout'):
        J = []
        for d in ((0,) if M == 'dev' else (2, 3)): b = pickle.load(open(f'work/T25_build_n4lean_{d}.pkl', 'rb'))['BUILT']; J += [(f'contact only, spread {sd}, build {d}', contact_only(b, 40 + d, sd)) for sd in ((.4, .8) if M == 'dev' else (.5, .7))]
        T = period(used['prose'][:4] if M == 'dev' else used['prose'][4:8]); J += [(k, regroup(v)) for k, v in T.items()]
    elif M == 'period': J = [(k, regroup(v)) for g in used for k, v in period(used[g]).items()]; J = [x for x in J if len(x[1]) >= 2000]
    with ProcessPoolExecutor(2) as ex:
        for k, o, n, r in ex.map(one, J): OUT[k] = dict(o, n=n, share=share(o), ridges=r); show(k, o, n, r)
    json.dump(OUT, open(f'work/T32A_{M}.json', 'w'), indent=1)
