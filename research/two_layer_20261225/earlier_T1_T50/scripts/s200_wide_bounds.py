"""T33 bounds: what carries the slope in the rest of the vord, and does the answer hold elsewhere?   python3 s200_wide_bounds.py a | b"""
import sys; PART = sys.argv[1] if len(sys.argv) > 1 else 'none'; _a = sys.argv; sys.argv = ['x', 'none']; exec(compile(open('/home/claude/scripts/s199_wide_real.py').read().rsplit("if __name__ ==", 1)[0], 's199', 'exec'), globals()); sys.argv = _a
FE = feats; SETS = {'all': None, 'second glyph only': {'a', 'ka'}, 'last glyph only': {'z', 'kz'}, 'length only': {'n', 'kn'}, 'tall sign only': {'t', 'kt'}, 'all but length': {'a', 'ka', 'z', 'kz', 't', 'kt'}}
def only(S):
    def f(w, end): a, b = FE(w, end); return a, [x for x in b if S is None or x[0] in S]
    return f
def scale(L, places, rg, reps=100):
    """planted curve -> (slope, intercept) for first glyph and rest, and how far 0 and 0.72 stand apart"""
    C = curve(L, places, rg, reps, (0, .72)); m0, m1 = C['0'].mean(0), C['0.72'].mean(0); return (m1 - m0) / .72, m0, (m1 - m0) / np.maximum(C['0'].std(0), C['0.72'].std(0))
def weight(L, ix, places, sc, rg, m):
    A = L.rows(ix, places); b = boot(A, L.page[ix], rg)[m]; c = lambda v: (v - sc[1][m]) / sc[0][m]; return c(lam(A)[m]), b.std() / sc[0][m], *c(np.quantile(b, [.025, .975])), sc[2][m]
def fifths(e, k=5): r = np.argsort(np.argsort(e)); return np.minimum(r * k // len(e), k - 1)
def held(R, LS, g, k, rg, m=1, end=False):
    """each width class against all the OTHER plain spaces, towards line starts (or ends)"""
    out = []
    for j in range(k):
        t = g == j; inn = [v for v, z in zip(R, t) if not z]; w = [v for v, z in zip(R, t) if z]; L = Like(inn, LS, w, end=end); pl = np.array([v[2] for v in w]); sc = scale(L, np.minimum(np.maximum(pl, 3), 6) - 3, rg, 60); out.append(weight(L, np.arange(L.oth0, len(L.pool)), pl, sc, rg, m))
    return out
def line(nm, v): print(f'   {nm:44s} ' + '  '.join(f'{x[0]:+.2f} ({x[1]:.2f})' for x in v), flush=True)
if __name__ == '__main__':
    rg = np.random.default_rng(3200); pages = herbal_pages(); X, w, e, T, LS, LE, top, R, Lb, AP, BP = setup(pages); OUT = {}; g = fifths(e)
    if PART == 'a':
        print('HERBAL A by fifths of the space, narrowest to widest: weight towards line starts (SE)'); print('   median width: ' + '  '.join(f'{np.median(w[g == j]):.2f}' for j in range(5)))
        for nm, S in SETS.items(): feats = only(S); globals()['feats'] = feats; v = held(R, LS, g, 5, rg); line('the rest, ' + nm, v); OUT[nm] = [list(map(float, x)) for x in v]
        globals()['feats'] = FE; v = held(R, LS, g, 5, rg, 0); line('the first glyph', v); OUT['first glyph'] = [list(map(float, x)) for x in v]
        for nm, V in [(f'fifth {j + 1}', [r for r, z in zip(R, g) if z == j]) for j in range(5)] + [('after a drawing', AP), ('line starts', LS)]:
            n = np.array([len(v[1]) for v in V]); a = collections.Counter(v[1][1] if len(v[1]) > 1 else '-' for v in V); z = collections.Counter(v[1][-1] for v in V); print(f'   {nm:16s} n {len(V):4d} | glyphs per vord {n.mean():.2f} (SE {n.std() / len(n) ** .5:.2f}) | one or two glyphs {np.mean(n <= 2):.0%} | second glyph o {a["o"] / len(V):.0%} e {a["e"] / len(V):.0%} a {a["a"] / len(V):.0%} tall {sum(a[x] for x in TALL) / len(V):.0%} ch/sh {(a["ch"] + a["sh"]) / len(V):.0%} | ends y {z["y"] / len(V):.0%} n {z["n"] / len(V):.0%} r {z["r"] / len(V):.0%} l {z["l"] / len(V):.0%}'); OUT['table ' + nm] = [len(V), float(n.mean()), float(np.mean(n <= 2))]
        n = np.array([len(v[1]) for v in R], float); nl = np.array([len(v[1]) for v in Lb], float); k1 = [r['f'] for r in X]; k2 = [U(r['L'])[-1] for r in X]; k3 = [U(r['R'])[0] for r in X]
        for nm, x in (('vord after', n), ('vord before', nl)):
            xs = typical(x, k1); xr = x - np.array([np.mean(x[[i for i in idx]]) for idx in [None]][0]) if False else x.copy()
            for cat in (k1, k2, k3) * 6: d = collections.defaultdict(list); [d[c].append(i) for i, c in enumerate(cat)]; [xr.__setitem__(v, xr[v] - xr[v].mean()) for v in d.values()]
            er = e.copy()
            for cat in (k1, k2, k3) * 6: d = collections.defaultdict(list); [d[c].append(i) for i, c in enumerate(cat)]; [er.__setitem__(v, er[v] - er[v].mean()) for v in d.values()]
            b = (xr * er).sum() / (xr ** 2).sum(); P = sorted(set(k1)); pi = np.array([P.index(p) for p in k1]); bs = []
            num = np.bincount(pi, xr * er); den = np.bincount(pi, xr ** 2); ix = rg.integers(0, len(P), (2000, len(P))); bs = num[ix].sum(1) / den[ix].sum(1); print(f'   space per extra glyph in the {nm}: {b:+.4f} characters (SE {bs.std():.4f})'); OUT['per glyph ' + nm] = [float(b), float(bs.std())]
    json.dump(OUT, open(f'work/T33_bounds_{PART}.json', 'w'), indent=1)
