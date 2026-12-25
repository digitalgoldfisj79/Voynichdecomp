"""T35, beside the links: after a dip, does he open a vord as he opens a line?  Score of an opening = log share at line starts / share inside lines (other pages).  Regressed on the chance of a dip, page, last glyph before and third of the space held.
0 = as anywhere inside a line, 1 = as at a line start.   Usage: python3 s257_linestart.py power | real"""
import sys, math; MODEL = sys.argv[1]; exec(compile(open('/home/claude/scripts/s251_memory.py').read().rsplit("if __name__ ==", 1)[0], 's251', 'exec'), globals())
def rows():
    """openings: at the starts of lines that do not open a paragraph as far as the text tells (first glyph not p or f), and at the 11,373 inner spaces"""
    K = pickle.load(open('work/T33_inkkey_nodraw.pkl', 'rb')); X = load4(); ok = {x['pg'] for x in X}; S = [(k['f'], U(k['L'])[0]) for k in K.values() if k['i'] == 1 and k['f'] in ok and U(k['L']) and U(k['L'])[0] not in ('p', 'f')]; return X, S
def scores(X, S):
    O = [x['R'][0] for x in X]; pg = [x['pg'] for x in X]; G = [g for g, n in collections.Counter(O + [b for _, b in S]).items() if n >= 30]; ix = {g: i for i, g in enumerate(G)}; f = lambda o: ix.get(o, len(G)); P = sorted(set(pg)); A = {p: np.zeros(len(G) + 1) for p in P}; B = {p: np.zeros(len(G) + 1) for p in P}
    for p, o in S: A[p][f(o)] += 1
    for p, o in zip(pg, O): B[p][f(o)] += 1
    a, b = sum(A.values()), sum(B.values()); W = {p: np.log((a - A[p] + 1) / (a - A[p] + 1).sum()) - np.log((b - B[p] + 1) / (b - B[p] + 1).sum()) for p in P}; return np.array([W[p][f(o)] for p, o in zip(pg, O)]), np.array([W[p][f(o)] for p, o in S]), G, W, f
def free(v, *C):
    v = np.array(v, float); v = v - v.mean(); I = []
    for c in C: d = collections.defaultdict(list); [d[x].append(i) for i, x in enumerate(c)]; I.append([np.array(z) for z in d.values()])
    for _ in range(20):
        for g in I:
            for z in g: v[z] -= v[z].mean()
    return v
def est(y, p, pg, l, cell): a, b = free(y, pg, l, cell), free(p, pg, l, cell); s = float(a @ b / (b @ b)); u = collections.defaultdict(float); [u.__setitem__(q, u[q] + z) for q, z in zip(pg, b * (a - s * b))]; return s, float(np.sqrt(sum(z * z for z in u.values())) / (b @ b))
if __name__ == '__main__':
    X, S = rows(); ys, yl, G, W, f = scores(X, S); CH = pickle.load(open('work/T35/chance.pkl', 'rb')); pg = [x['pg'] for x in X]; l = [x['L'][-1] for x in X]; e = np.array([x['e'] for x in X]); cell = thirds(e); full = yl.mean() - ys.mean(); rg = np.random.default_rng(3570); by = collections.defaultdict(list); [by[(p, c)].append(i) for i, (p, c) in enumerate(zip(pg, cell))]; by = [np.array(v) for v in by.values()]; print(f'{len(S)} line starts, {len(X)} inner spaces; score at line starts {yl.mean():+.2f}, inside {ys.mean():+.2f}; full distance {full:.2f}'); OUT = {}
    if MODEL == 'power':
        p0 = np.array([CH['T34'][x['id']] for x in X]); LS = [f(o) for _, o in S]
        for share_ in (0, .25, 1):
            V = []
            for _ in range(40):
                p = p0.copy(); [p.__setitem__(v, p0[v][rg.permutation(len(v))]) for v in by]; hit = rg.random(len(X)) < p * share_; y = ys.copy(); y[hit] = [W[pg[i]][LS[rg.integers(len(LS))]] for i in np.where(hit)[0]]; V.append(est(y, p, pg, l, cell)[0] / full)
            OUT[str(share_)] = [float(np.mean(V)), float(np.std(V))]; print(f'   planted: {share_:.0%} of dips open like a line -> {np.mean(V):+.2f} (SD {np.std(V):.2f})')
    else:
        for nm in ('T34', 'new', 'away', 'T34 all labels'):
            p = np.array([CH[nm].get(x['id'], np.nan) for x in X]); p = np.where(np.isfinite(p), p, np.nanmean(p)); s, se = est(ys, p, pg, l, cell); OUT[nm] = [s / full, se / full]; print(f'   {nm:16s} share of the way to a line start: {s / full:+.2f} (SE {se / full:.2f}; 95% {(s - 1.96 * se) / full:+.2f} to {(s + 1.96 * se) / full:+.2f})')
        p = np.array([CH['T34'][x['id']] for x in X]); O = np.array([x['R'][0] for x in X]); print('   opening: share at line starts | inside, all | change at a real dip (page, last glyph, space held)')
        for g in G: y = (O == g).astype(float); s, se = est(y, p, pg, l, cell); OUT[f'opening {g}'] = [float(np.mean([o == g for _, o in S])), float(y.mean()), s, se]; print(f'      {g:3s} {OUT[f"opening {g}"][0]:5.1%} | {y.mean():5.1%} | {s:+.1%} (SE {se:.1%})')
    json.dump(OUT, open(f'work/T35/linestart_{MODEL}.json', 'w'), indent=1)
