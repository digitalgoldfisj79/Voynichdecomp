"""T69: manuscript B, our build, Naibbe on the same layout. Writes texts for the 42-measure script and scores the rest."""
import sys, glob, math, pickle, os
_s = open('/home/claude/fresh_20261223/scripts/t65_leaf_reuse.py').read().split("\nif JB == 'dev':")[0]; sys.argv = ['x', 'none']; exec(_s)
BASE = '/home/claude/fresh_20261223/'; RP = BASE + 'ext_naibbe/repo/figure_utils/'; rng = random.Random(6969); nr = np.random.default_rng(6969); OK = re.compile(r'[a-z]+')
import t52_zl3b as _Z; _PG = _Z.parse(); SECN = os.environ['SECN']
_DEF = {'herbalA': ('H', 'A', 'P'), 'herbalB': ('H', 'B', 'P'), 'bathing': ('B', 'B', 'P'), 'stars': ('S', 'B', 'P'), 'textB': ('T', 'B', 'P'), 'pharma': ('P', 'A', 'P'), 'sky': ('AZC', None, 'CRP')}[SECN]
def _lay(d):
    out = []
    for f, p in _PG.items():
        if not p['I'] or p['I'] not in d[0] or (d[1] and p['L'] != d[1]): continue
        L = [(lo['first'], [x for s in lo['segs'] for w in s for x in w.split(',') if x]) for lo in p['loci'] if lo['type'] in d[2]]; L = [(a, l) for a, l in L if l]
        if L: out.append((f if re.match(r'f\d', f) else 'f86v9', L))      # the Rosettes sheet has no folio number in ZL3b
    return out
SEC = {SECN: _lay(_DEF)}; secof = {f: k for k, L in SEC.items() for f, _ in L}
ALLP = sorted([p for L in SEC.values() for p in L], key=lambda p: fkey(p[0])); fol = lambda f: re.match(r'f\d+', f).group(0); half = {}
for k, L in SEC.items():
    for i, x in enumerate(sorted({fol(f) for f, _ in L}, key=lambda x: int(x[1:]))): half[(k, x)] = i % 2
H = [[p for p in ALLP if half[(secof[p[0]], fol(p[0]))] == h] for h in (0, 1)]
def laps(L):
    """source entries in random order, reshuffled each lap, each entry in its own word order"""
    need = sum(len(l) for _, ls in L for _, l in ls); its = []; out, j = [], 0
    while len(its) < need: its += [x for *_, e in rng.sample(ENT, len(ENT)) for x in stream(e, P104, set())]
    for _, ls in L: n = sum(len(l) for _, l in ls); out.append(its[j:j + n]); j += n
    return out
def ours():
    W, rb = {}, [0, 0]
    for h in (0, 1):
        l1, l2 = leaves2(H[1 - h], PL, 'K2', 'S11'); P, said = write5(H[h], laps(H[h]), l1, l2, 'none', 'kind', 'same', [0, 0]); o, n = readback(P, said, l1); rb[0] += o; rb[1] += n
        for (f, _), pg in zip(H[h], P): W[f] = pg
    return [W[f] for f, _ in ALLP], rb
MSB = [[l for _, l in ls] for _, ls in ALLP]; NEED = sum(len(l) for pg in MSB for l in pg)
def pourn(ws): it = iter(ws); return [[[next(it) for _ in l] for l in pg] for pg in MSB]
nb = {os.path.basename(p)[:5]: open(p, encoding='utf-8').read().split() for p in sorted(glob.glob(RP + 'gaskell_bowern_2022/data/naibbe/*.txt'))}
o = [ours() for _ in range(10)]; T = {'manuscript': [MSB], 'ours': [x[0] for x in o], 'naibbe': [pourn(w) for w in nb.values() if len(w) >= NEED]}
ru = [open(p, encoding='utf-8').read().split() for p in sorted(glob.glob(BASE + 'work/t69_reuse/out_*.txt'))]; T['naibbe later script'] = [pourn(w) for w in ru if len(w) >= NEED]
print('read-back ours', sum(x[1][0] for x in o), 'of', sum(x[1][1] for x in o), '| vords in layout', NEED, '| pages', len(ALLP), '| texts', {k: len(v) for k, v in T.items()}, '| shortest Naibbe text', min(map(len, nb.values())), '| later script lengths', [len(w) for w in ru])
os.makedirs(BASE + 'work/t69_txt', exist_ok=True)
for k, Ws in T.items():
    for i, W in enumerate(Ws): open(BASE + f"work/t69_txt/{k.replace(' ', '_')} - {i:02d}.txt", 'w').write('\n'.join(' '.join(w for w in l if OK.fullmatch(w)) for pg in W for l in pg) + '\n')
from t52_zl3b import F as ZLF
ZLW = {w for ln in open(ZLF, encoding='latin-1') if ln.startswith('<f') and '>' in ln for w in re.split(r'[.,\s]+', re.sub(r'<[^>]*>', '.', re.sub(r'\[([^:\]]*):[^\]]*\]', r'\1', re.sub(r'[{}]', '', ln.split('>', 1)[1])))) if OK.fullmatch(w)}
def H1(ws): c = collections.Counter(''.join(ws)); n = sum(c.values()); return -sum(v / n * math.log2(v / n) for v in c.values())
def H2(ws):
    pc, cc = collections.Counter(), collections.Counter()
    for w in ws:
        for a, b in zip(w, w[1:]): pc[(a, b)] += 1; cc[a] += 1
    n = sum(pc.values()); return -sum(v / n * math.log2(v / cc[a]) for (a, b), v in pc.items())
def ld(ws): c = collections.Counter(min(len(glyphs(w)), 14) for w in ws); n = sum(c.values()); return np.array([c[i] / n for i in range(1, 15)])
MSW = [w for pg in MSB for l in pg for w in l if OK.fullmatch(w)]; LT, LY = ld(MSW), ld(set(MSW)); code = {c: format(i + 1, '05b') for i, c in enumerate('abcdefghijklmnopqrstuvwxyz')}
def hurst(ws):
    b = ''.join(code[c] for w in ws for c in w)[:500000]; x = np.cumsum(np.where(np.frombuffer(b.encode(), dtype=np.uint8) == 49, 1, -1)); wz = np.unique(np.logspace(1.3, np.log10(50000), num=20, dtype=int))
    return np.polyfit(np.log10(wz), np.log10([(x[l:] - x[:-l]).astype(float).std() for l in wz]), 1)[0]
def mi2(xs, ys, n=100):
    _, a = np.unique(xs, return_inverse=True); _, b = np.unique(ys, return_inverse=True); m = b.max() + 1; N = len(a)
    def I(b): c = np.bincount(a * m + b, minlength=(a.max() + 1) * m).reshape(-1, m) / N; e = c.sum(1, keepdims=True) @ c.sum(0, keepdims=True); k = c > 0; return float((c[k] * np.log2(c[k] / e[k])).sum())
    return I(b) - np.mean([I(nr.permutation(b)) for _ in range(n)])
def drift(W):
    r = m = 0
    for k in SEC: P_, X = zip(*[(i, ''.join(glyphs(w)[:2])) for i, ((f, _), pg) in enumerate(zip(ALLP, W)) if secof[f] == k for l in pg for w in l if OK.fullmatch(w)]); r += len(X) * mi2(P_, X, 40); m += len(X)
    return r / m
def score(W):
    L = [[w for w in l if OK.fullmatch(w)] for pg in W for l in pg]; ws = [w for l in L for w in l]; c = collections.Counter(ws); n = len(ws); v = sorted(c.values(), reverse=True)
    first = [glyphs(l[0])[0][0] for (_, ls), pg in zip(ALLP, W) for (para, _), l in zip(ls, pg) if para and l and OK.fullmatch(l[0])]
    pl = [('first' if j == 0 else 'last' if j == len(l) - 1 else 'inside', glyphs(w)[0], glyphs(w)[-1]) for l in L if len(l) > 2 for j, w in enumerate(l)]; jn = [(glyphs(a)[-1], glyphs(b)[0]) for l in L for a, b in zip(l, l[1:])]
    return {'character entropy': H1(ws), 'conditional entropy': H2(ws), 'token lengths misplaced': abs(ld(ws) - LT).sum() / 2, 'type lengths misplaced': abs(ld(set(ws)) - LY).sum() / 2, 'commonest vord': v[0] / n, '70 commonest vords': sum(v[:70]) / n, 'different per 1,000': np.mean([len(set(ws[i:i + 1000])) / 1000 for i in range(0, n - 1000, 50)]), 'different vords in all': len(c), 'types seen once': sum(x == 1 for x in v) / len(v), 'tokens found in manuscript': np.mean([w in ZLW for w in ws]), 'types found in manuscript': np.mean([w in ZLW for w in c]), 'same vord twice running': np.mean([a == b for a, b in zip(ws, ws[1:])]), 'long-range slope': hurst(ws),
            'place in line, first glyph': mi2([p for p, *_ in pl], [a for _, a, _ in pl]), 'place in line, last glyph': mi2([p for p, *_ in pl], [b for *_, b in pl]), 'paragraph opens with tall sign': np.mean([x in 'ptkf' for x in first]), 'page drift': drift(W), 'last glyph to next first': mi2([a for a, _ in jn], [b for _, b in jn])}
R = {k: [score(W) for W in Ws] for k, Ws in T.items()}; XM = chunks(MSW, 120)
R['auc'] = {k: [auc(XM, chunks([w for pg in W for l in pg for w in l], 120)) for W in Ws] for k, Ws in T.items() if k != 'manuscript'}
hv = [[w for W, p in zip(MSB, ALLP) if half[(secof[p[0]], fol(p[0]))] == h for l in W for w in l if OK.fullmatch(w)] for h in (0, 1)]; print('manuscript half against half:', [f"{f.__name__} {f(hv[0]):.3f} / {f(hv[1]):.3f}" for f in (H1, H2, hurst)])
pickle.dump(R, open(BASE + 'work/t69_scores.pkl', 'wb'))
print(f"{'measure':32s} {'manuscript':>10s} | {'ours':>8s} {'SD':>6s} | {'Naibbe':>8s} {'SD':>6s} | {'later':>8s} | ours is (gap ours, gap Naibbe)")
for k in R['manuscript'][0]:
    M = 0.0 if 'misplaced' in k else R['manuscript'][0][k]; a, n_, u = ([x[k] for x in R[q]] for q in ('ours', 'naibbe', 'naibbe later script')); ga, gn = abs(np.mean(a) - M), abs(np.mean(n_) - M); s = math.hypot(np.std(a, ddof=1), np.std(n_, ddof=1)); vd = 'LEVEL' if abs(ga - gn) <= 2 * s else 'BETTER' if ga < gn else 'WORSE'
    print(f"{k:32s} {M:10.3f} | {np.mean(a):8.3f} {np.std(a, ddof=1):6.3f} | {np.mean(n_):8.3f} {np.std(n_, ddof=1):6.3f} | {np.mean(u) if u else float('nan'):8.3f} | {vd} ({ga:.3f}, {gn:.3f})" + ('' if 'misplaced' in k else f" lands: ours {bool(ga <= .1 * abs(M))}, Naibbe {bool(gn <= .1 * abs(M))}"))
print('classifier 120:', {k: (round(float(np.mean(v)), 3), round(float(np.std(v, ddof=1)), 3)) for k, v in R['auc'].items() if len(v) > 1})
