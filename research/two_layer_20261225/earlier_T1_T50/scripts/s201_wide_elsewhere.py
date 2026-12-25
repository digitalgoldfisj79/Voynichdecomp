"""T33 bounds: only vords of three glyphs and more; the very widest; all of hand 1; hands 2 and 3 by boxes and by ink; Takahashi's glyphs; widths freed of the line too."""
import sys; sys.argv = ['x', 'none']; exec(compile(open('/home/claude/scripts/s200_wide_bounds.py').read().rsplit("if __name__ ==", 1)[0], 's200', 'exec'), globals())
def take(R, LS, t, rg, end=False, reps=60):
    """weights (first/last glyph, rest) of the chosen spaces, learned on the others"""
    inn = [v for v, z in zip(R, t) if not z]; w = [v for v, z in zip(R, t) if z]; L = Like(inn, LS, w, end=end); pl = np.array([v[2] for v in w]); sc = scale(L, np.minimum(np.maximum(pl, 3), 6) - 3, rg, reps); return [weight(L, np.arange(L.oth0, len(L.pool)), pl, sc, rg, m) for m in (0, 1)], len(w)
def say(nm, v, n): print(f'   {nm:58s} n {n:4d} | first glyph {v[0][0]:+.2f} (SE {v[0][1]:.2f}, 95% {v[0][2]:+.2f} to {v[0][3]:+.2f}; power {v[0][4]:4.1f}) | the rest {v[1][0]:+.2f} (SE {v[1][1]:.2f}, 95% {v[1][2]:+.2f} to {v[1][3]:+.2f}; power {v[1][4]:4.1f})', flush=True); OUT[nm] = [n] + [list(map(float, x)) for x in v]
def slope(X, e, side, rg, least=1):
    """characters of space per extra glyph of the vord on one side, within page, last glyph before and first glyph after"""
    u = [U(r[side]) for r in X]; keep = [i for i, x in enumerate(u) if len(x) >= least]; x = np.array([len(u[i]) for i in keep], float); y = np.array([min(e[i], 3) for i in keep], float); cats = [[X[i]['f'] for i in keep], [U(X[i]['L'])[-1] for i in keep], [U(X[i]['R'])[0] for i in keep]]
    for v in (x, y):
        for _ in range(8):
            for c in cats: d = collections.defaultdict(list); [d[q].append(i) for i, q in enumerate(c)]; [v.__setitem__(j, v[j] - v[j].mean()) for j in d.values()]
    P = sorted(set(cats[0])); pi = np.array([P.index(p) for p in cats[0]]); a = np.bincount(pi, x * y); b = np.bincount(pi, x * x); ix = rg.integers(0, len(P), (2000, len(P))); bs = a[ix].sum(1) / b[ix].sum(1); return float(a.sum() / b.sum()), float(bs.std()), len(keep)
if __name__ == '__main__':
    rg = np.random.default_rng(3201); OUT = {}; pages = herbal_pages(); X, w, e, T, LS, LE, top, R, Lb, AP, BP = setup(pages); nb = NB; q = lambda e, a: e >= np.quantile(e, a); lo = e <= np.quantile(e, .2)
    print('HERBAL A, towards line starts'); say('widest fifth', *take(R, LS, top, rg)); say('widest tenth', *take(R, LS, q(e, .9), rg)); say('widest twentieth', *take(R, LS, q(e, .95), rg)); big = np.array([len(v[1]) >= 3 for v in R]); L3 = [v for v in LS if len(v[1]) >= 3]; R3 = [v for v, z in zip(R, big) if z]; e3 = e[big]; say('vords of 3+ glyphs only: widest fifth', *take(R3, L3, q(e3, .8), rg)); say('vords of 3+ glyphs only: narrowest fifth', *take(R3, L3, e3 <= np.quantile(e3, .2), rg)); say('vords of 3+ glyphs only: widest tenth', *take(R3, L3, q(e3, .9), rg))
    ln = [(r['f'], r['ln']) for r in X]; el = typical(w, ln, [U(r['L'])[-1] for r in X], [U(r['R'])[0] for r in X]); say('width freed of its own line: widest fifth', *take(R, LS, q(el, .8), rg)); er = typical(w, [r['f'] for r in X], [U(r['L'])[-1] for r in X]); say('width NOT freed of the next glyph: widest fifth', *take(R, LS, q(er, .8), rg)); say('width NOT freed of the next glyph: narrowest fifth', *take(R, LS, er <= np.quantile(er, .2), rg))
    TT = text(pages, 'IT'); Rt, et = [], []
    for r, x in zip(X, e):
        t = TT.get((r['f'], str(r['ln'])))
        if t and len(t['S']) == 1 and len(t['S'][0]) == NB[(r['f'], r['ln'])] + 1: Rt.append((r['f'], t['S'][0][r['i'] + 1], r['i'] + 2)); et.append(x)
    Lt = [(p, t['S'][0][0], 1) for (p, _), t in TT.items() if not t['first']]; et = np.array(et); say("Takahashi's glyphs: widest fifth", *take(Rt, Lt, q(et, .8), rg))
    print('HERBAL A, the vord before, towards line ends'); say('before: widest fifth', *take(Lb, LE, top, rg, True)); say('before: narrowest fifth', *take(Lb, LE, lo, rg, True)); say('before: widest tenth', *take(Lb, LE, q(e, .9), rg, True))
    print('   space per extra glyph, characters (SE): ' + ' | '.join(f'{nm} {a:+.3f} ({b:.3f}), n {n}' for nm, (a, b, n) in {'vord after': slope(X, w, 'R', rg), 'vord after, 3+ glyphs': slope(X, w, 'R', rg, 3), 'vord before': slope(X, w, 'L', rg), 'vord before, 3+ glyphs': slope(X, w, 'L', rg, 3)}.items()))
    IK = {k: v for k, v in pickle.load(open('work/T14_ink.pkl', 'rb')).items()} if os.path.exists('work/T14_ink.pkl') else None
    G93 = {}; exec(compile(open('scripts/s193_widths.py').read().rsplit("if __name__ ==", 1)[0], 's193', 'exec'), G93); S = G93['sets'](); print('\nsets in s193:', [(k, len(v)) for k, v in S.items()] if isinstance(S, dict) else [len(v) for v in S]); json.dump(OUT, open('work/T33_elsewhere_a.json', 'w'), indent=1)
