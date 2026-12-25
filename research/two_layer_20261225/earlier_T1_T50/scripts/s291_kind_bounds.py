"""BOUNDS on T38, written AFTER the manuscript was opened (not the registered measure; s290 is the frozen one).
Adds: another transcription (env VT), another width of "near" (env NEARW), and the ENDING read as the thing that varies, given how the vord opens.
T38: is the KIND OF BODY free of content?  A vord is read as [start] + kind + ending:  kind = B (a bench comes first), T (a tall sign comes first), E (neither);  ending = what follows the last bench or tall sign
(a vord with neither: the whole vord, less one of qo o d y l s in front if two glyphs or more are left).
MEASURE (bits per vord): where the same ending comes back, how much better is its kind guessed from the kinds that ending took THERE, than from a model of habit alone?
THERE = page (elsewhere on the same page) | near (same page, within three lines) | far (same page, further off) | sheet (the other pages of the same sheet of parchment).
Reading the three together: content tied to the page's subject shows on the page and not on the rest of the sheet; a scribe's taste for certain forms at a sitting shows on the sheet as well; copying from the lines just written shows near and not far.
Habit model: kind by ending, by page, by the glyph just written and by place in the line (main effects, fitted by iterative scaling).  Null and SD: kinds drawn afresh from the fitted habit, the model refitted each time.
PLANTED: in a share f of (page, ending) groups every vord takes one kind.  0 = free, 1 = the kind is fixed wherever the ending recurs on a page.
Usage: python3 -I s290_kind_free.py dev | held | power | real  [NSIM]"""
import sys, os, re, json, math, pickle, collections, importlib.util, numpy as np
os.chdir('/home/claude'); MODE = sys.argv[1] if len(sys.argv) > 1 else 'none'; NSIM = int(sys.argv[2]) if len(sys.argv) > 2 else 100; ALPHA = 2.0; NEARW = int(os.environ.get('NEARW', '3')); VT = os.environ.get('VT', 'ZLZB'); UNIT = re.compile(r'c[ktpf]h|ch|sh|[a-z]'); U = UNIT.findall; GAL = set('ktpf'); FUS = {'ckh', 'cth', 'cph', 'cfh'}; BEN = {'ch', 'sh'}; ok = lambda w: re.fullmatch(r'[a-z]+', w) is not None
def read(w, how='kind'):
    u = U(w)
    if how == 'start':                                                           # yardstick inside the manuscript: the START in the place of the kind (qo, o, y, d, l, s, none; others pooled); the rest of the vord from its first bench or tall sign as the "ending"
        m = [i for i, x in enumerate(u) if x in GAL or x in FUS or x in BEN]
        if not m: return None
        st = ''.join(u[:m[0]]); return (st if st in ('', 'qo', 'o', 'y', 'd', 'l', 's', 'ol') else '+', ''.join(u[m[0]:]))
    if how == 'ending':                                                          # the mirror question: given how the vord opens (start and marks), is its ENDING echoed nearby?
        m = [i for i, x in enumerate(u) if x in GAL or x in FUS or x in BEN]
        if m: o, e = ''.join(u[:m[-1] + 1]), ''.join(u[m[-1] + 1:])
        else:
            v = ''.join(u); d = next((d for d in ('qo', 'o', 'd', 'y', 'l', 's') if v.startswith(d) and len(U(v[len(d):])) >= 2), ''); o, e = d, v[len(d):]
        return (e, o) if e else None
    if how == 'first':                                                           # plain-glyph baseline: "kind" = the first glyph, "ending" = the rest
        return (u[0], ''.join(u[1:])) if len(u) > 1 else None
    m = [i for i, x in enumerate(u) if x in GAL or x in FUS or x in BEN]
    if not m:
        v = ''.join(u); v = next((v[len(d):] for d in ('qo', 'o', 'd', 'y', 'l', 's') if v.startswith(d) and len(U(v[len(d):])) >= 2), v); return ('E', v)
    f = u[m[0]]; e = ''.join(u[m[-1] + 1:]); k = 'B' if f in BEN else 'T'
    if how == 'fine': k = f if f in BEN else ('c' + f[1] + 'h' if f in FUS else f)
    return (k, e) if e else None
def tokens(pages, how='kind'):
    """pages: list of (name, [lines of vords]) -> arrays: kind, ending, page, glyph before, place"""
    T = []
    for pi, (nm, lines) in enumerate(pages):
        for li, ln in enumerate(lines):
            prev = '^'; n = len(ln)
            for j, w in enumerate(ln):
                if not ok(w): prev = '^'; continue
                r = read(w, how)
                if r: T.append((r[0], r[1], pi, prev, 'first' if j == 0 else 'last' if j == n - 1 else 'in', li, nm))
                prev = U(w)[-1]
    if how == 'ending':                                                          # keep the 15 commonest endings as values, pool the rest
        import collections; top = {v for v, _ in collections.Counter(t[0] for t in T).most_common(15)}; T = [((t[0] if t[0] in top else '+'),) + t[1:] for t in T]
    return T
def sheet_of(name):
    """the sheet of parchment a page is on: quires of eight leaves up to f56; f57 to f66 (quire 8), f75 to f84 (bathing) and f103 to f116 (stars) as nested sheets; anything else its own leaf"""
    m = re.match(r'f(\d+)', name)
    if not m: return name
    L = int(m.group(1))
    if L <= 56: q = (L - 1) // 8; return f'q{q}s{min(L - 8 * q - 1, 8 * q + 8 - L)}'
    for a, b in ((57, 66), (75, 84), (103, 116)):
        if a <= L <= b: return f'q{a}s{min(L - a, b - L)}'
    return f'leaf{L}'
def code(v):
    d = {}; return np.array([d.setdefault(x, len(d)) for x in v]), len(d)
class Habit:
    def __init__(s, T):
        s.k, s.K = code([t[0] for t in T]); s.F = [code([t[i] for t in T]) for i in (1, 2, 3, 4)]; s.n = len(T); s.g = s.F[0][0] * (s.F[1][1] + 1) + s.F[1][0]                        # group = (ending, page)
        _, s.gi, s.gc = np.unique(s.g, return_inverse=True, return_counts=True); s.in_group = s.gc[s.gi] >= 2
        import scipy.sparse as sp; e, pg = s.F[0][0], s.F[1][0]; li = np.array([t[5] for t in T]); sh = np.array([sheet_of(t[6]) for t in T]); rows = {r: ([], []) for r in ('page', 'near', 'far', 'sheet')}
        for g in np.unique(e):
            ix = np.where(e == g)[0]
            if len(ix) < 2: continue
            same = pg[ix][:, None] == pg[ix][None, :]; d = np.abs(li[ix][:, None] - li[ix][None, :]); off = ~np.eye(len(ix), dtype=bool); ss = (sh[ix][:, None] == sh[ix][None, :]) & ~same
            for r, m in (('page', same & off), ('near', same & off & (d <= NEARW)), ('far', same & (d > NEARW)), ('sheet', ss)): a, b = np.nonzero(m); rows[r][0].append(ix[a]); rows[r][1].append(ix[b])
        s.D = {r: sp.csr_matrix((np.ones(sum(map(len, v[0]))), (np.concatenate(v[0]) if v[0] else [], np.concatenate(v[1]) if v[1] else [])), shape=(s.n, s.n)) for r, v in rows.items()}; s.nd = {r: np.asarray(D.sum(1)).ravel() for r, D in s.D.items()}
    def fit(s, k, sweeps=25, eps=0.5):
        W = [np.zeros((n, s.K)) for _, n in s.F]; acc = lambda lv, n, M: np.stack([np.bincount(lv, weights=M[:, j], minlength=n) for j in range(s.K)], 1); Y = np.eye(s.K)[k]; O = [acc(lv, n, Y) for lv, n in s.F]
        for _ in range(sweeps):
            for f, (lv, n) in enumerate(s.F):
                th = sum(W[g][s.F[g][0]] for g in range(4)); p = np.exp(th - th.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); W[f] += np.log((O[f] + eps) / (acc(lv, n, p) + eps))
        th = sum(W[g][s.F[g][0]] for g in range(4)); p = np.exp(th - th.max(1, keepdims=True)); return p / p.sum(1, keepdims=True)
    def gain(s, k, p):
        """bits per vord that has such a neighbour: kind guessed from the same ending's kinds THERE against habit alone"""
        Y = np.eye(s.K)[k]; out = {}
        for r, D in s.D.items(): m = s.nd[r] >= 1; c = np.asarray(D[m] @ Y); pl = (c + ALPHA * p[m]) / (s.nd[r][m, None] + ALPHA); a = np.arange(m.sum()); out[r] = float(np.mean(np.log2(pl[a, k[m]] / p[m][a, k[m]]))) if m.any() else float('nan')
        return out
    def draw(s, p, rg): return (p.cumsum(1) > rg.random((s.n, 1))).argmax(1)
    def plant(s, p, rg, f):
        k = s.draw(p, rg); G = np.zeros((len(s.gc), s.K)); np.add.at(G, s.gi, p); G /= G.sum(1, keepdims=True); gk = (G.cumsum(1) > rg.random((len(s.gc), 1))).argmax(1); hit = (rg.random(len(s.gc)) < f) & (s.gc >= 2); return np.where(hit[s.gi], gk[s.gi], k)
def measure(T, rg, nsim=NSIM, plants=(), hide=False):
    H = Habit(T); p = H.fit(H.k); real = H.gain(H.k, p) if not hide else None; nul = []; P = {f: [] for f in plants}; R = ('page', 'near', 'far', 'sheet')
    for _ in range(nsim):
        k = H.draw(p, rg); nul.append(H.gain(k, H.fit(k)))
        for f in plants: k2 = H.plant(p, rg, f); P[f].append(H.gain(k2, H.fit(k2)))
    return {r: dict(real=None if hide else real[r], null=float(np.mean([x[r] for x in nul])), sd=float(np.std([x[r] for x in nul])), n=H.n, grouped=int((H.nd[r] >= 1).sum()), kinds=H.K, plants={str(f): [float(np.mean([x[r] for x in v])), float(np.std([x[r] for x in v]))] for f, v in P.items()}) for r in R}
def built(path, sec):
    """a build's pages, named after the manuscript pages whose lines they were laid out on (for the sheets)"""
    B = pickle.load(open(path, 'rb')); nm = [pg['source'] for pg in pickle.load(open(f'work/T37/real_{sec}.pkl', 'rb'))['BUILT']]; assert len(nm) == len(B['BUILT']); return [(nm[i], [list(ln['vords']) for ln in pg['lines']]) for i, pg in enumerate(B['BUILT'])]
def vms(names):
    sys.argv = ['x', 'none', '/dev/null', '400']; spec = importlib.util.spec_from_file_location('L', 'scripts/s26_order_ladder.py'); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L); S = L.slim()['pages']; sec = L.sections(); out = []
    for f, Ls in S.items():
        if not any(sec[n](f) for n in names): continue
        lines = [[w for w in re.split(r'[ .]+', (r.get('s') or {}).get(VT) or (r.get('t') or {}).get(VT) or '') if w] for r in Ls.values() if (r.get('t') or {}).get(VT)]; lines = [l for l in lines if l]
        if lines: out.append((f, lines))
    return out
def equiv(x, curve):
    """planted share that reads x, by straight lines between the planted points"""
    fs = sorted(curve); ys = [curve[f][0] for f in fs]; return float(np.interp(x, ys, fs)) if x <= ys[-1] else float(fs[-1] + (x - ys[-1]) / max(1e-9, ys[-1] - ys[-2]) * (fs[-1] - fs[-2]))
def shares(R, real=True):
    """Each relation on the planted scale. The planting copies the kind from a same-ending vord on the same page, so 'sheet' (other pages) has no curve of its own and is put on the page's scale."""
    cp = {0.0: [R['page']['null']], **{float(f): v for f, v in R['page']['plants'].items()}}; o = {}
    for r in R:
        c = {0.0: [R[r]['null']], **{float(f): v for f, v in R[r]['plants'].items()}}; unit = ((c[0.25][0] - c[0.0][0]) if r != 'sheet' else (cp[0.25][0] - cp[0.0][0])) / 0.25
        o[r] = dict(null=R[r]['null'], sd_bits=R[r]['sd'], sd_share=R[r]['sd'] / max(unit, 1e-9), curve={f: v[0] - R[r]['null'] for f, v in R[r]['plants'].items()}, vords=R[r]['grouped'], n=R[r]['n'], kinds=R[r]['kinds'])
        if real and R[r]['real'] is not None: o[r].update(bits=R[r]['real'] - R[r]['null'], share=(equiv(R[r]['real'], c) if r != 'sheet' else (R[r]['real'] - R[r]['null']) / unit), z=(R[r]['real'] - R[r]['null']) / max(R[r]['sd'], 1e-9))
    o['local'] = dict(sd_share=float(np.hypot(o['near']['sd_share'], o['sheet']['sd_share'])))
    if real and R['near']['real'] is not None: o['local']['share'] = o['near']['share'] - o['sheet']['share']
    return o
def show(nm, R):
    print(f"   {nm:58s} " + ' | '.join(f"{r} {R[r]['real'] - R[r]['null']:+.3f} ({(R[r]['real'] - R[r]['null']) / max(R[r]['sd'], 1e-9):+.1f} SD; {R[r]['grouped']})" for r in R), flush=True); return R
if __name__ == '__main__':
    rg = np.random.default_rng(3800); OUT = {}
    if MODE in ('dev', 'held'):
        S = {'dev': [('kind IS content, form taste by sheet (B, seed 77)', 'work/T38/neg_dev.pkl', 'herbalB'), ('kind IS content, no taste (B, seed 77)', 'work/T38/neg0_dev.pkl', 'herbalB'), ('kind FREE, no taste (B, seed 77)', 'work/T38/pos0_dev.pkl', 'herbalB'), ('kind FREE, form taste by sheet (B, seed 77)', 'work/T38/pos_dev.pkl', 'herbalB')],
             'held': [('kind IS content, form taste by sheet (Notation Four B, herbal A)', 'work/T25_build_n4many_0.pkl', 'herbalA'), ('kind IS content, no taste (A, seed 5)', 'work/T38/neg0_held.pkl', 'herbalA'), ('kind FREE, no taste (A, seed 5)', 'work/T38/pos0_held.pkl', 'herbalA'), ('kind FREE, form taste by sheet (A, seed 5)', 'work/T38/pos_held.pkl', 'herbalA')]}[MODE]
        for how in ('kind', 'first'):
            print('reading:', how, '| bits above habit alone (SD units; vords with such a neighbour)')
            for nm, pth, sec in S: OUT[f'{how} | {nm}'] = show(nm, measure(tokens(built(pth, sec), how), rg, 40))
    json.dump(OUT, open(f'work/T38/{MODE}.json', 'w'), indent=1)
    if MODE == 'scale':                                                          # the same controls on the planted scale: which planted share reads like each of them? LOCAL = near minus sheet
        S = [('dev', 'kind IS content, taste', 'work/T38/neg_dev.pkl', 'herbalB'), ('dev', 'kind IS content, no taste', 'work/T38/neg0_dev.pkl', 'herbalB'), ('dev', 'kind FREE, no taste', 'work/T38/pos0_dev.pkl', 'herbalB'), ('dev', 'kind FREE, taste', 'work/T38/pos_dev.pkl', 'herbalB'),
             ('held', 'kind IS content, taste', 'work/T25_build_n4many_0.pkl', 'herbalA'), ('held', 'kind IS content, no taste', 'work/T38/neg0_held.pkl', 'herbalA'), ('held', 'kind FREE, no taste', 'work/T38/pos0_held.pkl', 'herbalA'), ('held', 'kind FREE, taste', 'work/T38/pos_held.pkl', 'herbalA')]
        for st, nm, pth, sec in S:
            for how in ('kind', 'first'):
                R = measure(tokens(built(pth, sec), how), rg, NSIM, (0.25, 0.5, 1.0)); o = shares(R)
                OUT[f'{st} | {nm} | {how}'] = o; print(f"   {st:5s} {nm:26s} {how:5s} share: " + ' | '.join(f"{r} {o[r]['share']:+.3f} ({o[r]['sd_share']:.3f})" for r in ('page', 'near', 'far', 'sheet')) + f" | LOCAL (near less sheet) {o['local']['share']:+.3f} (SD {o['local']['sd_share']:.3f})", flush=True)
        json.dump(OUT, open('work/T38/scale.json', 'w'), indent=1)
    if MODE in ('power', 'real'):
        SETS = {'language B (herbal B, bathing, stars)': ('herbal B', 'bathing', 'stars'), 'herbal B': ('herbal B',), 'bathing': ('bathing',), 'stars': ('stars',), 'herbal A (hand 1, other language)': ('herbal A',)}
        for nm, secs in SETS.items():
            P = vms(secs)
            for how in (('kind', 'start', 'fine', 'first') if nm.startswith('language') or MODE == 'real' else ('kind',)):
                if MODE == 'power' and not (nm.startswith('language') or how == 'kind'): continue
                R = measure(tokens(P, how), rg, NSIM, (0.25, 0.5, 1.0), hide=(MODE == 'power')); o = shares(R, MODE == 'real')
                OUT[f'{nm} | {how}'] = o
                if MODE == 'power': print(f"   {nm:38s} {how:6s} {len(P)} pages, {o['near']['n']} vords | SD of the planted share that would be read: page {o['page']['sd_share']:.3f}, near {o['near']['sd_share']:.3f}, far {o['far']['sd_share']:.3f}, sheet {o['sheet']['sd_share']:.3f}, LOCAL {o['local']['sd_share']:.3f} | near curve at 0.25, 0.5, 1: " + ', '.join(f"{o['near']['curve'][f]:+.3f}" for f in ('0.25', '0.5', '1.0')), flush=True)
                else: print(f"   {nm:38s} {how:6s} " + ' | '.join(f"{r} {o[r]['share']:+.3f} (SD {o[r]['sd_share']:.3f}; {o[r]['bits']:+.3f} bits; {o[r]['vords']})" for r in ('page', 'near', 'far', 'sheet')) + f" | LOCAL {o['local']['share']:+.3f} (SD {o['local']['sd_share']:.3f})", flush=True)
        json.dump(OUT, open(f'work/T38/{MODE}.json', 'w'), indent=1)
    if MODE == 'bounds':
        what = sys.argv[3]; B = ('herbal B', 'bathing', 'stars')
        if what == 'main':
            for nm, secs in (('herbal B', ('herbal B',)), ('language B', B)):
                o = shares(measure(tokens(vms(secs), 'kind'), rg, NSIM, (0.25, 0.5, 1.0))); OUT[nm] = o
                print(f"   {VT} near={NEARW} {nm:12s} kind   " + ' | '.join(f"{r} {o[r]['share']:+.3f} ({o[r]['sd_share']:.3f})" for r in ('page', 'near', 'far', 'sheet')) + f" | LOCAL {o['local']['share']:+.3f} (SD {o['local']['sd_share']:.3f})", flush=True)
        if what == 'ending':
            for nm, P in [('build, ' + n, built(pth, sec)) for n, pth, sec in (('kind is content (dev)', 'work/T38/neg0_dev.pkl', 'herbalB'), ('kind free (dev)', 'work/T38/pos0_dev.pkl', 'herbalB'), ('kind is content (held)', 'work/T38/neg0_held.pkl', 'herbalA'), ('kind free (held)', 'work/T38/pos0_held.pkl', 'herbalA'))] + [(n, vms(sx)) for n, sx in (('herbal B', ('herbal B',)), ('bathing', ('bathing',)), ('stars', ('stars',)), ('language B', B), ('herbal A', ('herbal A',)))]:
                o = shares(measure(tokens(P, 'ending'), rg, NSIM, (0.25, 0.5, 1.0))); OUT[nm] = o
                print(f"   {nm:32s} ending " + ' | '.join(f"{r} {o[r]['share']:+.3f} ({o[r]['sd_share']:.3f}; {o[r]['vords']})" for r in ('page', 'near', 'far', 'sheet')) + f" | LOCAL {o['local']['share']:+.3f} (SD {o['local']['sd_share']:.3f})", flush=True)
        json.dump(OUT, open(f'work/T38/bounds_{what}_{VT}_{NEARW}.json', 'w'), indent=1)
