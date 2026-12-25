"""T31 PLANT, version 3: one score per vord, how 'early in the line' its first glyph is.  The scores are learned on half of the other pages, the forecasts by place on the other half (both ways, 20 splits), so noise in the one cannot pull the other.
weight = (score seen after the drawing - forecast if the count carries on) / (forecast if it starts again - forecast if it carries on).   0 = carries on, 1 = starts again.
Usage: python3 s183_plant3.py dev | heldout | power"""
import sys; MODE4 = sys.argv[1]; sys.argv = ['x', 'none']; exec(compile(open('/home/claude/scripts/s182_plant2.py').read().rsplit("if __name__ ==", 1)[0], 's182', 'exec'), globals())
KAP = float(os.environ.get('KAP', 20))
class Early:
    def __init__(s, M, seed=0, splits=20):
        s.M = M; P = s.P = M.pages; ix = s.ix = {p: i for i, p in enumerate(P)}; N = np.zeros((len(P), 2, TOP + 1, K))
        for p in P:
            for ws in M.whole[p]:
                n = len(ws)
                if n < 5: continue
                for i in range(2, n): N[ix[p], int(i == n - 1), min(i, TOP), kind(ws[i - 1])] += 1
        s.N = N; rg = np.random.default_rng([77, seed]); s.Z = np.zeros((len(P), K, TOP + 1, 2)); s.D = np.zeros((len(P), TOP + 1, TOP + 1)); pl = np.arange(TOP + 1); m = 0
        for _ in range(splits):
            half = rg.permutation(len(P)) % 2
            for h in (0, 1):
                m += 1; A = N[half == h].sum(0); B = N[half != h].sum(0)
                for pi in range(len(P)):
                    a = (A - N[pi] if half[pi] == h else A).sum(0)[2:]; b = B - N[pi] if half[pi] != h else B
                    n = a.sum(); q = (a.sum(0) + 1) / (n + K); pi_ = a.sum(1); mean = (pi_ * pl[2:]).sum() / n; cov = ((pl[2:, None] - mean) * a).sum(0) / n; w = -cov / q; w = w - (q * w).sum(); w = w / np.sqrt((q * w * w).sum())      # early kinds high, late kinds low
                    nb = b[0][2:].sum(1); mu = np.zeros(TOP + 1); mu[2:] = (b[0][2:] @ w) / np.maximum(nb, 1); ne = b[1].sum(1); e = ((b[1] @ w).sum() - (ne * mu).sum()) / max(ne.sum(), 1)
                    s.Z[pi] += (w[:, None, None] - mu[None, :, None] - np.array([0, e])[None, None, :]); s.D[pi] += mu[:, None] - mu[None, :]
        s.Z /= m; s.D /= m
    def habit(s, p, skip=(), firsts=()):
        """the page's own lean, in the score, from vords whose place is not in question; shrunk by KAP vords"""
        pi = s.ix[p]; t = 0.0; n = 0
        for j, ws in enumerate(s.M.whole[p]):
            if j in skip or len(ws) < 5: continue
            for i in range(2, len(ws)): t += s.Z[pi, kind(ws[i - 1]), min(i, TOP), int(i == len(ws) - 1)]; n += 1
        for ws in firsts:
            for i in range(2, len(ws)): t += s.Z[pi, kind(ws[i - 1]), min(i, TOP), 0]; n += 1
        return t / (n + KAP)
    def rows(s, p, S, hb):
        pi = s.ix[p]; out = []; done = len(S[0])
        for j in range(1, len(S)):
            b = len(S[j]); final = j == len(S) - 1
            for k in range(2, b): end = int(final and k == b - 1); i = min(done + k, TOP); g = kind(S[j][k - 1]); out.append((s.Z[pi, g, i, end] - hb, s.D[pi, min(k, TOP), i], k, done + k, g))
            done += b
        return out
def wt(R): a = np.array([(x[0], x[1]) for x in R]); return float(a[:, 0].sum() / a[:, 1].sum())
def score3(E, M):
    f = collections.defaultdict(list); [f[p].append(S[0]) for p, S in M.cut]; hb = {p: E.habit(p, firsts=f[p]) for p in f}; by = collections.defaultdict(list); [by[p].extend(E.rows(p, S, hb[p])) for p, S in M.cut]; return {p: r for p, r in by.items() if r}
def boot3(by, rg, n=2000): v = np.array([(sum(x[0] for x in r), sum(x[1] for x in r)) for r in by.values()]); ix = rg.integers(0, len(v), (n, len(v))); return v[ix, 0].sum(1) / v[ix, 1].sum(1)
def planted3(E, M, sizes, lam, rg):
    pool = [(p, j) for p in s_pages(M) for j, ws in enumerate(M.whole[p]) if len(ws) >= 5]; ordr = rg.permutation(len(pool)); t = 0; Q = []; skip = collections.defaultdict(set); f = collections.defaultdict(list)
    for sz in sizes:
        nd = sum(sz[1:]) + 1; tries = 0
        while tries < 400:
            p, j = pool[ordr[t % len(pool)]]; t += 1; tries += 1
            if len(M.whole[p][j]) >= nd: break
        ws = M.whole[p][j]; a = len(ws) - sum(sz[1:]); S = [ws[:a]]; pos = a; skip[p].add(j)
        for m, b in enumerate(sz[1:]):
            piece = ws[pos:pos + b]; pos += b
            if rg.random() < lam:
                don = [d for d, w in enumerate(M.whole[p]) if d != j and len(w) >= max(5, b + 2)]; L = M.E[p] / M.E[p].max()
                for _ in range(60 if don else 0):
                    d = don[int(rg.integers(len(don)))]; w = M.whole[p][d]
                    if b < 3 or m < len(sz) - 2 or rg.random() < L[kind(w[b - 2])]: piece = w[:b]; skip[p].add(d); break
            S.append(piece)
        Q.append((p, S)); f[p].append(S[0])
    hb = {p: E.habit(p, skip[p], f[p]) for p in f}; return [x for p, S in Q for x in E.rows(p, S, hb[p])]
def pw3(a):
    what, n = a
    if what in ('ZL', 'IT'): R = load(what); M = Place([(r['page'], r['S']) for r in R]); SZ = [tuple(len(s) for s in r['S']) for r in R if len(r['S']) > 1]
    else: M = Place(built(f'work/T25_build_{what}.pkl')); SZ = sizes()
    E = Early(M); return what, {str(l): [wt(planted3(E, M, SZ, l, np.random.default_rng([313, int(l * 100), k]))) for k in range(n)] for l in (0, .25, .5, .75, 1)}
if __name__ == '__main__':
    W = dict(dev=['n4lean4_0', 'n4lean_0', 'n4lean_1'], heldout=['n4lean4_2', 'n4lean_3', 'n4lean_2', 'n4lean_4'], power=['ZL', 'IT'])[MODE4]
    with ProcessPoolExecutor(2) as ex: OUT = dict(ex.map(pw3, [(w, 200 if MODE4 == 'power' else 60) for w in W]))
    json.dump(OUT, open(f'work/T31v3_{MODE4}.json', 'w'))
    for w in OUT: m = {l: (np.mean(v), np.std(v)) for l, v in OUT[w].items()}; print(f'{w}: planted -> found: ' + ' | '.join(f'{l}: {a:+.2f} (SD {b:.2f})' for l, (a, b) in m.items()) + f' | 0 and 1 stand {(m["1"][0] - m["0"][0]) / max(m["1"][1], m["0"][1]):.1f} SD apart')
