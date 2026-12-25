"""T35 extension: the links beyond the junction on the spaces left out so far (first and last of the line, doubtful, unmatched), alone and with the rest.   Usage: python3 s259_extend.py power | real"""
import sys, math; MODEX = sys.argv[1]; _x = sys.argv; sys.argv = ['x', 'none']; src = open('/home/claude/scripts/s254_beyond.py').read(); exec(compile(src.rsplit("if __name__ ==", 1)[0], 's254', 'exec'), globals()); sys.argv = _x
HELP = src.rsplit("if __name__ ==", 1)[1]; import textwrap; exec(textwrap.dedent('    ' + HELP[HELP.index('    def share('):HELP.index("    if MODEB in ('real', 'dry')")].lstrip()), globals())
def load_all():
    """every space with a chance of a dip, on the same pages, no drawings; width where load4 has it"""
    X4 = load4(); ok = {x['pg'] for x in X4}; e4 = {x['id']: x['e'] for x in X4}; ch = pickle.load(open('work/T35/chance.pkl', 'rb'))['T34']; K = pickle.load(open('work/T33_inkkey_nodraw.pkl', 'rb')); X = []
    for i, k in sorted(K.items(), key=lambda z: (z[1]['f'], z[1]['line'], z[1]['i'])):
        if k['f'] in ok and k['mark'] != 3 and int(i) in ch and U(k['L']) and U(k['R']): X.append(dict(id=int(i), pg=k['f'], H=k['H'], line=k['line'], i=k['i'], n=k['n'], L=U(k['L']), R=U(k['R']), e=e4.get(int(i), 0.), old=int(i) in e4))
    return X
class Ext(Beyond):
    def __init__(s):
        X = load_all(); K = pickle.load(open('work/T33_inkkey_nodraw.pkl', 'rb')); by = {(k['f'], k['line'], k['i']): k for k in K.values()}; C = {}; H = []
        for x in X:
            h = [None] * 6
            for d in range(6):
                k = by.get((x['pg'], x['line'], x['i'] - d))
                if k is None or not U(k['L']) or k['mark'] == 3 or (d and by[(x['pg'], x['line'], x['i'] - d + 1)]['L'] != k['R']): break
                h[d] = C.setdefault(k['L'], cut(U(k['L'])))
            H.append(h)
        s.X, s.H = X, H; s.pg = np.array([x['pg'] for x in X], dtype=object); PR = [cut(x['R']) for x in X]; l = rare([x['L'][-1] for x in X], 40); O = rare([p['opening'] for p in PR], 40); kind = ['last' if x['i'] == x['n'] else ('first' if x['i'] == 1 else 'inner') for x in X]; s.held = np.array([f'{a}|{b}|{c}' for a, b, c in zip(l, O, kind)], dtype=object); s.PR = {a: rare([p[a] for p in PR], 40) for a in RP}; s.B = sets_of(s.pg, s.held); s.T = {}; place = np.array([f"{min(x['i'], 6)}" for x in X], dtype=object); end = np.array([f"{min(x['n'] - x['i'], 4)}" for x in X], dtype=object); s.e = np.clip([x['e'] for x in X], -1, 1.5); s.base = [Tab(s.pg, v, s.PR[r], s.held) for v in (place, end) for r in RP]; own = [('tall', 'k'), ('tall', 't'), ('tall', '-'), ('bench', '-'), ('es', '0'), ('es', '1')]; s.own = np.array([[float(s.PR[a][i] == v) for a, v in own] for i in range(len(X))]); s.old = np.array([x['old'] for x in X])
def slopeR(Z, lagS, off, sel, P, q, mask=None):
    """slope of the strength; mask = rows that count (all rows stay as partners)"""
    m = np.ones(len(Z.X), bool) if mask is None else mask; w = P[m].mean(0); Pc = P - w; q = q - q[m].mean(); BB, TT, OO, SS = [], [], [], []
    for (p, ix), L, o, s_ in zip(Z.B, lagS, off, sel):
        r = np.where(m[ix])[0]
        if len(r) == 0: continue
        T_ = np.concatenate([L.sum(2)[:, :, None], (L * Pc[ix][:, None, :]).sum(2)[:, :, None], (L[:, :, 0] * Z.e[ix][:, None])[:, :, None], q[ix][:, None, None] * Z.own[ix][None, :, :]], 2)[r]; BB.append((p, r)); TT.append(T_); OO.append(o[r]); SS.append(np.asarray(s_)[r])
    b, se = cl(BB, TT, OO, np.r_[1e-6, 1e-6, 1., np.full(Z.own.shape[1], 1.)], SS, np.r_[1., np.zeros(2 + Z.own.shape[1])]); return b[1] / b[0], se[1] / b[0], b[0]
if __name__ == '__main__':
    CH = pickle.load(open('work/T35/chance.pkl', 'rb')); rg = np.random.default_rng(3590); Z = Ext(); OUT = {}; new = ~Z.old; print(len(Z.X), 'spaces,', int(new.sum()), 'of them new;', len(Z.B), 'sets of two or more'); by = collections.defaultdict(list); [by[p].append(i) for i, p in enumerate(Z.pg)]; ids = np.array([x['id'] for x in Z.X]); byp = collections.defaultdict(list); K = pickle.load(open('work/T33_inkkey_nodraw.pkl', 'rb')); [byp[K[i]['f']].append(i) for i in CH['T34']]; mix = lambda ch: {k: v for g in byp.values() for k, v in zip(g, np.array([ch.get(i, np.nan) for i in g])[rg.permutation(len(g))]) if v == v}
    for link in LINKS:
        lagS, off, w, real = setup(Z, LINKS[link], None); pbar = lambda Q: weightP(lagS, Q, Z.B)
        if MODEX == 'power':
            for b in (0., -.5, -1.):
                V, Vn = [], []
                for _ in range(16):
                    Q = between6(Z.X, mix(CH['T34'])); dip = rg.random(Q.shape) < Q; ins = rg.random(Q.shape) < INSIDE; cutd = (np.cumsum(dip | ins, 1) > 0).astype(float); mb = np.maximum(1 + b * Pof(Q).mean(0), .15); sel = [((L * ((1 + b * cutd[ix]) / mb)[:, None, :]).sum(2) + o + rg.gumbel(size=o.shape)).argmax(1) for (p, ix), L, o in zip(Z.B, lagS, off)]; V.append(slopeR(Z, lagS, off, sel, Pof(Q), Q[:, 0])[0]); Vn.append(slopeR(Z, lagS, off, sel, Pof(Q), Q[:, 0], new)[0])
                OUT[f'{link} {b}'] = [float(np.mean(V)), float(np.std(V)), float(np.mean(Vn)), float(np.std(Vn))]; print(f'   {link:6s} planted loss {b:+.1f}: all together {np.mean(V):+.2f} (SD {np.std(V):.2f}); new spaces alone {np.mean(Vn):+.2f} (SD {np.std(Vn):.2f})', flush=True)
        else:
            def say(nm, r, pb): sh = share(r[0], pb); lo, hi = share(r[0] - 1.96 * r[1], pb), share(r[0] + 1.96 * r[1], pb) if (r[0] + 1.96 * r[1]) * pb < 1 else np.inf; OUT[f'{link} | {nm}'] = [*map(float, r), pb, float(sh), float(lo), float(hi)]; print(f'   {link:6s} {nm:46s} slope {r[0]:+.2f} (SE {r[1]:.2f}) -> share lost at a dip {sh:+.2f} (95% {lo:+.2f} to {hi:+.2f}); strength {r[2]:.2f}', flush=True)
            Q = between6(Z.X, CH['T34']); pb = pbar(Q); say('all together (MAIN)', slopeR(Z, lagS, off, real, Pof(Q), Q[:, 0]), pb); say('new spaces alone', slopeR(Z, lagS, off, real, Pof(Q), Q[:, 0], new), pb); say('spaces used before', slopeR(Z, lagS, off, real, Pof(Q), Q[:, 0], ~new), pb); nul = []
            for _ in range(20): q = between6(Z.X, mix(CH['T34'])); nul.append(slopeR(Z, lagS, off, real, Pof(q), q[:, 0])[0])
            OUT[f'{link} | dealt'] = [float(np.mean(nul)), float(np.std(nul))]; print(f'   {link:6s} {"chances dealt afresh inside the page":46s} slope {np.mean(nul):+.2f} (SD {np.std(nul):.2f})', flush=True)
            for nm in ('new', 'away'): q = between6(Z.X, CH[nm]); say(f'reading: {nm} (side), all together', slopeR(Z, lagS, off, real, Pof(q), q[:, 0]), pbar(q))
            for how in ('later', 'earlier'): P = shifted(Z.X, CH['T34'], how); say(f'placebo, spaces just {how}', slopeR(Z, lagS, off, real, P, P[:, 0]), pb)
    json.dump(OUT, open(f'work/T35/extend_{MODEX}.json', 'w'), indent=1)
