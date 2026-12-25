"""T35 stage 2: which links exist beside the touching glyphs?  NO DIP IS LOOKED AT HERE.
Each vord is cut into opening, tall sign, bench, e's, ending.  A link is scored by how much better the real right vord is guessed than its partners (same page, same last glyph before, same opening), with tables from other pages; bits per space on pages not used.
Usage: python3 s250_links.py"""
import sys, math; exec(compile(open('/home/claude/scripts/s230_q_or_all.py').read().rsplit("if __name__ ==", 1)[0], 's230', 'exec'), globals())
PARTS = ['opening', 'tall', 'bench', 'es', 'ending', 'length']
def cut(u):
    t = next((x for x in u[1:] if set(x) & set('ktpf')), '-') if len(u) > 1 else '-'; t = {'p': 'P', 'f': 'P', 'cph': 'cPh', 'cfh': 'cPh'}.get(t, t); b = next((x for x in u[1:] if x in ('ch', 'sh')), '-'); e = min(sum(x == 'e' for x in u), 3); z = ''.join(u[-2:]) if len(u) > 1 else '^' + u[0]
    if u[-1] == 'n': z = 'a' * ('a' in u[-4:]) + 'i' * min(sum(x == 'i' for x in u[-4:]), 3) + 'n'
    return dict(opening=u[0], tall=t, bench=b, es=str(e), ending=z, length=str(min(len(u), 8)))
def rare(v, k):
    n = collections.Counter(v); return np.array([x if n[x] >= k else '~' for x in v], dtype=object)
class Tab:
    """held-out log ratio (natural logs) of a pair of values, observed against expected inside strata, tables from the other pages, pulled to 0"""
    def __init__(s, pg, a, b, st, k=4.0):
        A = {x: i for i, x in enumerate(sorted(set(a)))}; B = {x: i for i, x in enumerate(sorted(set(b)))}; s.a = np.array([A[x] for x in a]); s.b = np.array([B[x] for x in b]); P = sorted(set(pg)); S = {x: i for i, x in enumerate(sorted(set(st)))}; q = np.array([S[x] for x in st]); O = {p: np.zeros((len(A), len(B))) for p in P}; Ra = {p: np.zeros((len(S), len(A))) for p in P}; Rb = {p: np.zeros((len(S), len(B))) for p in P}
        for p, i, j, z in zip(pg, s.a, s.b, q): O[p][i, j] += 1; Ra[p][z, i] += 1; Rb[p][z, j] += 1
        to, ta, tb = sum(O.values()), sum(Ra.values()), sum(Rb.values()); s.W = {}
        for p in P: o, ra, rb = to - O[p], ta - Ra[p], tb - Rb[p]; n = np.maximum(ra.sum(1, keepdims=True), 1); s.W[p] = np.log((o + k) / ((ra / n).T @ rb + k))
def sets_of(pg, held):
    d = collections.defaultdict(list); [d[(p, h)].append(i) for i, (p, h) in enumerate(zip(pg, held))]; return [(k[0], np.array(v)) for k, v in sorted(d.items(), key=lambda z: str(z[0])) if len(v) > 1]
def fit(blocks, X_, K, pen=0.0, b0=None):
    """conditional logit over blocks; X_[k] = list of n x n x K arrays"""
    b = np.zeros(K) if b0 is None else b0.copy()
    for _ in range(25):
        g = -pen * (b - 0); H = pen * np.eye(K)
        for k in blocks:
            M = X_[k]; u = M @ b; q = np.exp(u - u.max(1, keepdims=True)); q /= q.sum(1, keepdims=True); m = np.einsum('ij,ijk->ik', q, M); d = np.einsum('iik->ik', M); g = g + (d - m).sum(0); H = H + np.einsum('ij,ijk,ijl->kl', q, M, M) - m.T @ m
        s = np.linalg.solve(H + 1e-9 * np.eye(K), g); b += np.clip(s, -.5, .5)
        if np.abs(s).max() < 1e-6: break
    return b
def bits(blocks, X_, b):
    """per space: log2 of the real right vord's weight against the mean weight in its set"""
    out = []
    for k in blocks: M = X_[k]; u = M @ b; mx = u.max(1, keepdims=True); out.append((np.diag(u) - mx[:, 0] - np.log(np.exp(u - mx).mean(1))) / math.log(2))
    return np.concatenate(out)
def size(pg, held, tabs, folds=10, pen=5.0, seed=1):
    """bits per space on left-out pages, SE by page; strengths fitted on the other pages"""
    B = sets_of(pg, held); X_ = [np.stack([t.W[p][t.a[ix]][:, t.b[ix]] for t in tabs], 2) for p, ix in B]; P = sorted(set(pg)); f = dict(zip(P, np.random.default_rng(seed).permutation(len(P)) % folds)); F = np.array([f[p] for p, _ in B]); v, w = [], []
    for q in range(folds):
        tr, te = np.where(F != q)[0], np.where(F == q)[0]
        if len(te): b = fit(tr, X_, len(tabs), pen); v.append(bits(te, X_, b)); w += [B[k][0] for k in te for _ in B[k][1]]
    v = np.concatenate(v); w = np.array(w); u = sorted(set(w)); s = np.array([[v[w == p].sum(), (w == p).sum()] for p in u]); m = s[:, 0].sum() / s[:, 1].sum(); se = np.sqrt(((s[:, 0] - m * s[:, 1]) ** 2).sum()) / s[:, 1].sum(); return m, se, len(v), fit(range(len(B)), X_, len(tabs), pen)
if __name__ == '__main__':
    X = load4(); pg = np.array([x['pg'] for x in X], dtype=object); PL = [cut(x['L']) for x in X]; PR = [cut(x['R']) for x in X]; l = np.array([x['L'][-1] for x in X], dtype=object); O = rare([p['opening'] for p in PR], 40); e = np.array([x['e'] for x in X]); cell = thirds(e); hold = np.array([f'{a}|{b}' for a, b in zip(rare(l, 40), O)], dtype=object); hw = np.array([f'{a}|{b}' for a, b in zip(hold, cell)], dtype=object); OUT = {}; print(len(X), 'spaces,', len(set(pg)), 'pages')
    T0 = Tab(pg, rare(l, 20), O, ['all'] * len(X)); m, se, n, b = size(pg, np.array([str(c) for c in cell], dtype=object), [T0]); OUT['A+B: opening after the last glyph'] = [m, se, n]; print(f'(A and B) opening after the last glyph: {m:.3f} bits a space (SE {se:.3f}), n {n}')
    PLv = {a: rare([p[a] for p in PL], 40) for a in PARTS}; PRv = {a: rare([p[a] for p in PR], 40) for a in PARTS}; rg = np.random.default_rng(3500)
    def null(tabs_of, held, k=6):
        """right vords exchanged inside page and held cell: what the count gives when there is nothing"""
        d = collections.defaultdict(list); [d[(p, h)].append(i) for i, (p, h) in enumerate(zip(pg, held))]; v = []
        for _ in range(k): s = np.arange(len(pg)); [s.__setitem__(np.array(x), np.array(x)[rg.permutation(len(x))]) for x in d.values()]; v.append(size(pg, held, tabs_of(s))[0])
        return float(np.mean(v)), float(np.std(v))
    print('(C) each part of the vord after, given all parts of the vord before; last glyph and opening held')
    for r in PARTS[1:]:
        tb = lambda s, r=r: [Tab(pg, PLv[a], PRv[r][s], hold) for a in PARTS]; m, se, n, b = size(pg, hold, tb(np.arange(len(pg)))); z = null(tb, hold); OUT[f'C: {r}'] = [m, se, n, *z, b.tolist()]; print(f'   {r:8s} {m:+.4f} bits (SE {se:.4f}); dealt at random {z[0]:+.4f} (SD {z[1]:.4f}); strengths ' + ' '.join(f'{a} {x:+.2f}' for a, x in zip(PARTS, b)), flush=True)
    tb = lambda s: [Tab(pg, PLv[a], PRv[r][s], hold) for a in PARTS for r in PARTS[1:]]; m, se, n, b = size(pg, hold, tb(np.arange(len(pg)))); z = null(tb, hold, 4); OUT['C: all together'] = [m, se, n, *z]; print(f'   together {m:+.4f} bits (SE {se:.4f}); dealt at random {z[0]:+.4f} (SD {z[1]:.4f}); n {n}')
    json.dump(OUT, open('work/T35/links_C.json', 'w'), indent=1)
