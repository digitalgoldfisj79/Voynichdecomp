"""T33 on the manuscript.  Usage: python3 s199_wide_real.py power | real   (herbal A)"""
import sys; MODE2 = sys.argv[1] if len(sys.argv) > 1 else 'none'; exec(compile(open('/home/claude/scripts/s198_wide.py').read().rsplit("if __name__ ==", 1)[0], 's198', 'exec'), globals())
G5 = {}; _av = sys.argv; sys.argv = ['x', 'none']; exec(compile(open('/home/claude/scripts/s185_plant5.py').read().rsplit("if __name__ ==", 1)[0], 's185', 'exec'), G5)
G87 = {}; exec(compile(open('/home/claude/scripts/s187_join_bounds.py').read().rsplit("if __name__ ==", 1)[0], 's187', 'exec'), G87); sys.argv = _av
def text(pages, layer='ZL'):
    """(page, line number) -> dict(first, last, S)"""
    out = {}; keep = False
    for l in open(FILES[layer], encoding='utf-8', errors='replace'):
        m = re.match(r'<(f\w+)>\s+<!(.*)>', l)
        if m: keep = m.group(1) in pages; continue
        m = re.match(r'<(f\w+)\.(\w+),(.)(P\w)>\s+(.*)', l)
        if not m or not keep: continue
        t = re.sub(r'<%>|<\$>|<[^>]*>', '', clean(m.group(5).replace('<->', '|').replace('<~>', '|'))); S = [[U(re.sub('[^a-z]', '', w)) for w in re.split(r'[.,\s]+', p)] for p in t.split('|')]; S = [[w for w in s if w] for s in S]; S = [s for s in S if s]
        if S: out[(m.group(1), m.group(2))] = dict(first='<%>' in m.group(5), last='<$>' in m.group(5), S=S)
    return out
def typical(w, *cats):
    """width minus typical (median) effects of the categories, by repeated median sweeps"""
    e = np.array(w, float) - np.median(w); ix = []
    for c in cats: d = collections.defaultdict(list); [d[x].append(i) for i, x in enumerate(c)]; ix.append([np.array(v) for v in d.values()])
    for _ in range(15):
        for g in ix:
            for v in g: e[v] -= np.median(e[v])
    return e
def load(pages=None, keep=lambda r: True, width=lambda r: min(r['w'], 3.0)):
    R = pickle.load(open('work/s76_breaks.pkl', 'rb'))['rows']; MK = pickle.load(open('work/s76_mymarks.pkl', 'rb')); R = [r for r in R if 'P' in r['u'] and (pages is None or r['f'] in pages) and keep(r)]; nb = collections.Counter((r['f'], r['ln']) for r in R); az = lambda x: re.fullmatch('[a-z]+', x)
    T = text({r['f'] for r in R}); X = [r for r in R if r['kind'] == 0 and MK.get((r['f'], r['ln'], r['i'])) == 1 and 0 < r['i'] < nb[(r['f'], r['ln'])] - 1 and az(r['L']) and az(r['R'])]; w = np.array([width(r) for r in X]); e = typical(w, [r['f'] for r in X], [U(r['L'])[-1] for r in X], [U(r['R'])[0] for r in X])
    LS, LE = [], []
    for r in R:
        t = T.get((r['f'], str(r['ln'])))
        if t is None: continue
        if r['i'] == 0 and not t['first'] and az(r['L']): LS.append((r['f'], U(r['L']), 1))
        if r['i'] == nb[(r['f'], r['ln'])] - 1 and not t['last'] and az(r['R']): LE.append((r['f'], U(r['R']), 1))
    return X, w, e, nb, T, LS, LE
def herbal_pages(): return {p for p in G87['OK']}
def after_before(pages):
    G87['OK'] = pages; A = [a for a in G87['junctions']('ZL') if a[5] == '|']; n = collections.Counter(); return [(a[0], U(a[8]), U(a[9]), a[2], a[6], a[7]) for a in A]
def fronted(V):
    """quimqu's two marks of a fresh start: q- among o- and qo- vords; tall-sign vords with y, o or qo in front"""
    o = [w for w in V if w[0] == 'o' or w[:2] == ['q', 'o']]; G = {'k', 't', 'p', 'f'}; t = [w for w in V if w[0] in G or (w[0] in 'yo' and len(w) > 1 and w[1] in G) or (w[:2] == ['q', 'o'] and len(w) > 2 and w[2] in G)]; return (sum(w[0] == 'q' for w in o) / max(len(o), 1), len(o), sum(w[0] not in G for w in t) / max(len(t), 1), len(t))
def count_test(T, X, wide, rg, reps=0):
    """M3: T31's version 5 with the widest spaces in the place of the drawings"""
    lines = []; at = {}
    for (f, ln), t in T.items():
        if len(t['S']) == 1: at[(f, ln)] = len([1 for p, _ in lines if p == f]); lines.append((f, [t['S'][0]]))
    cuts = collections.defaultdict(list); [cuts[(r['f'], str(r['ln']))].append(r['i']) for r, z in zip(X, wide) if z]; C = []
    for k, c in cuts.items():
        if k not in at: continue
        ws = T[k]['S'][0]
        if len(ws) != NB[(k[0], int(k[1]))] + 1: continue
        c = sorted(c); b = [0] + [i + 1 for i in c] + [len(ws)]; C.append((k[0], [ws[a:z] for a, z in zip(b, b[1:])], at[k]))
    M = G5['Place'](lines + [(p, S) for p, S, _ in C]); E = G5['Early5'](M); by = collections.defaultdict(list)
    for p, S, j in C: by[p] += E.rows(p, S, E.habit(p, {j}, [S[0]]))
    by = {p: r for p, r in by.items() if r}; sizes = [tuple(len(s) for s in S) for _, S, _ in C]
    if reps: return {str(h): np.array([G5['wt4'](G5['planted3'](E, M, sizes, h, rg)) for _ in range(reps)]) for h in (0, .36, .72, 1)}, sizes
    return G5['wt4']([x for r in by.values() for x in r]), G5['boot4'](by, rg), sum(map(len, by.values())), sizes
def setup(pages):
    global NB; X, w, e, NB, T, LS, LE = load(pages); top = e >= np.quantile(e, .8); R = [(r['f'], U(r['R']), r['i'] + 2) for r in X]; Lb = [(r['f'], U(r['L']), NB[(r['f'], r['ln'])] + 1 - r['i']) for r in X]; D = after_before(pages); AP = [(p, b, i + 2) for p, a, b, i, lf, rl in D if not rl]; BP = [(p, a, 4) for p, a, b, i, lf, rl in D if not lf]; return X, w, e, T, LS, LE, top, R, Lb, AP, BP
if __name__ == '__main__':
    pages = herbal_pages(); X, w, e, T, LS, LE, top, R, Lb, AP, BP = setup(pages); pick = lambda V, m: [v for v, z in zip(V, m) if z]; rg = np.random.default_rng(3199); q = np.array([min(max(v[2], 3), 6) - 3 for v in pick(R, top)]); qe = np.array([min(max(v[2], 3), 6) - 3 for v in pick(Lb, top)])
    print(f'herbal A: {len(X)} plain spaces inside lines; widest fifth {top.sum()} (median {np.median(w[top]):.2f} characters against {np.median(w[~top]):.2f}); line starts {len(LS)}, line ends {len(LE)}; after a drawing {len(AP)}, before one {len(BP)}'); print('   places of the widest (3rd, 4th, 5th, 6th on):', np.bincount(q, minlength=4) / len(q), '| of the others', np.bincount([min(max(v[2], 3), 6) - 3 for v in pick(R, ~top)], minlength=4) / (~top).sum())
    L1 = Like(pick(R, ~top), LS, pick(R, top) + AP); L2 = Like(pick(R, ~top), AP, pick(R, top) + LS); L4 = Like(pick(Lb, ~top), LE, pick(Lb, top) + BP, end=True)
    if MODE2 == 'power':
        OUT = {}
        for nm, L, z in (('towards line starts', L1, q), ('towards after a drawing', L2, q), ('before: towards line ends', L4, qe)): C = curve(L, z, rg); show(nm, C); OUT[nm] = {h: [x.mean(0).tolist(), x.std(0).tolist()] for h, x in C.items()}
        C, sz = count_test(T, X, top, rg, 60); v = {h: (x.mean(), x.std()) for h, x in C.items()}; OUT['count'] = {h: list(map(float, a)) for h, a in v.items()}; print('   M3 count, lines cut', len(sz), 'planted -> found: ' + ' | '.join(f'{h}: {a:+.2f} (SD {b:.2f})' for h, (a, b) in v.items()) + f' | 0 and 0.72 stand {(v["0.72"][0] - v["0"][0]) / max(v["0"][1], v["0.72"][1]):.1f} SD apart'); json.dump(OUT, open('work/T33_power.json', 'w'), indent=1)
    else:
        P = json.load(open('work/T33_power.json')); OUT = dict(n=len(X), widest=int(top.sum())); xs = [0, .36, .72, 1]
        def read(L, ix, places, nm, m):
            A = L.rows(ix, places); a = lam(A)[m]; b = boot(A, L.page[ix], rg)[m]; ys = [P[nm][str(h)][0][m] for h in xs]; sl, ic = np.polyfit(xs, ys, 1); c = lambda v: (v - ic) / sl; lo, hi = np.quantile(b, [.025, .975]); return [float(c(a)), float(b.std() / sl), float(c(lo)), float(c(hi)), len(ix)]
        n1 = L1.ref0; nt = int(top.sum()); bot = np.where(e[~top] <= np.quantile(e, .2))[0]; plR = np.array([v[2] for v in pick(R, top)]); plA = np.array([v[2] for v in AP]); W = {}
        W['widest fifth, M1 first glyph'] = read(L1, np.arange(L1.oth0, L1.oth0 + nt), plR, 'towards line starts', 0); W['narrowest fifth, M1 (control)'] = read(L1, bot, L1.place[bot] + 3, 'towards line starts', 0); W['after a drawing, M1'] = read(L1, np.arange(L1.oth0 + nt, len(L1.pool)), plA, 'towards line starts', 0)
        W['widest fifth, M2 the rest'] = read(L1, np.arange(L1.oth0, L1.oth0 + nt), plR, 'towards line starts', 1); W['narrowest fifth, M2 (control)'] = read(L1, bot, L1.place[bot] + 3, 'towards line starts', 1); W['after a drawing, M2'] = read(L1, np.arange(L1.oth0 + nt, len(L1.pool)), plA, 'towards line starts', 1)
        W['widest fifth, towards after a drawing, first glyph'] = read(L2, np.arange(L2.oth0, L2.oth0 + nt), plR, 'towards after a drawing', 0); W['narrowest fifth, towards after a drawing, first glyph'] = read(L2, bot, L2.place[bot] + 3, 'towards after a drawing', 0); W['line starts, towards after a drawing, first glyph'] = read(L2, np.arange(L2.oth0 + nt, len(L2.pool)), np.full(len(LS), 3), 'towards after a drawing', 0); W['widest fifth, towards after a drawing, the rest'] = read(L2, np.arange(L2.oth0, L2.oth0 + nt), plR, 'towards after a drawing', 1)
        plE = np.array([v[2] for v in pick(Lb, top)]); W['widest fifth, M4 vord before, last glyph'] = read(L4, np.arange(L4.oth0, L4.oth0 + nt), plE, 'before: towards line ends', 0); W['widest fifth, M4 vord before, the rest'] = read(L4, np.arange(L4.oth0, L4.oth0 + nt), plE, 'before: towards line ends', 1); W['before a drawing, M4 last glyph'] = read(L4, np.arange(L4.oth0 + nt, len(L4.pool)), np.full(len(BP), 4), 'before: towards line ends', 0); W['before a drawing, M4 the rest'] = read(L4, np.arange(L4.oth0 + nt, len(L4.pool)), np.full(len(BP), 4), 'before: towards line ends', 1)
        a, b, n, sz = count_test(T, X, top, rg); ys = [P['count'][str(h)][0] for h in xs]; sl, ic = np.polyfit(xs, ys, 1); c = lambda v: (v - ic) / sl; lo, hi = np.quantile(b, [.025, .975]); W['M3 count afresh after the widest'] = [float(c(a)), float(b.std() / sl), float(c(lo)), float(c(hi)), n]
        [print(f'   {k:58s} weight {v[0]:+.2f} (SE {v[1]:.2f}; 95% {v[2]:+.2f} to {v[3]:+.2f}; {v[4]} vords)') for k, v in W.items()]; OUT['weights'] = W
        inn = pick(R, ~top); wd = pick(R, top); pw = np.bincount(q, minlength=4) / len(q); shr = {}; ks = ('ch', 'sh', 'd', 'o', 'q', 'y', 's', 'G', 'F', 'x'); K1 = lambda V: np.array([np.mean([key(v[1], False) == k for v in V]) for k in ks]); pl = np.array([min(max(v[2], 3), 6) - 3 for v in inn]); shr['ordinary, same places'] = sum(pw[j] * K1([v for v, z in zip(inn, pl) if z == j]) for j in range(4)); shr['widest fifth'] = K1(wd); shr['narrowest fifth'] = K1([inn[i] for i in bot]); shr['after a drawing'] = K1(AP); shr['line starts'] = K1(LS)
        print('\n   first glyph, %:        ' + ' '.join(f'{k:>5s}' for k in ('ch', 'sh', 'd', 'o', 'q', 'y', 's', 'tall', 'fused', 'other'))); [print(f'   {k:22s} ' + ' '.join(f'{100 * x:5.1f}' for x in v)) for k, v in shr.items()]; OUT['shares'] = {k: v.tolist() for k, v in shr.items()}; OUT['fresh'] = {}
        for k, V in (('ordinary', inn), ('widest fifth', wd), ('after a drawing', AP), ('line starts', LS)): f = fronted([v[1] for v in V]); OUT['fresh'][k] = f; print(f'   {k:18s} q- among o- and qo- vords {f[0]:.0%} ({f[1]}); tall-sign vords fronted by y, o or qo {f[2]:.0%} ({f[3]})')
        json.dump(OUT, open('work/T33_real.json', 'w'), indent=1)
