"""T31 PLANT, version 4: version 3 with (a) vords weighted by how far the two forecasts differ, (b) a choice of how finely the opening is read.
FINE = 1: ten kinds of first glyph;  2: first two units where seen 20 times or more, else the first unit;  3: first two units and the last.
Usage: FINE=2 python3 s184_plant4.py dev | heldout | power"""
import sys; MODE5 = sys.argv[1]; sys.argv = ['x', 'none']; exec(compile(open('/home/claude/scripts/s183_plant3.py').read().rsplit("if __name__ ==", 1)[0], 's183', 'exec'), globals())
FINE = int(os.environ.get('FINE', 1)); SHR = float(os.environ.get('SHR', 10))
def coder(M):
    """vord -> kind, fixed from counts over the uninterrupted lines (no places used)"""
    c2 = collections.Counter(tuple(w[:2]) for p in M.pages for ws in M.whole[p] for w in ws[1:-1]); c3 = collections.Counter((tuple(w[:2]), w[-1]) for p in M.pages for ws in M.whole[p] for w in ws[1:-1]); lab = {}
    def f(w):
        k = ('a', kind(w))
        if FINE >= 2 and c2[tuple(w[:2])] >= 20: k = ('b', tuple(w[:2]))
        if FINE >= 3 and c3[(tuple(w[:2]), w[-1])] >= 20: k = ('c', tuple(w[:2]), w[-1])
        return lab.setdefault(k, len(lab))
    return f
class Early4:
    def __init__(s, M, seed=0, splits=20):
        s.M = M; P = M.pages; s.ix = {p: i for i, p in enumerate(P)}; s.f = coder(M); T = []
        for p in P:
            for ws in M.whole[p]:
                n = len(ws)
                if n >= 5: T += [(s.ix[p], int(i == n - 1), min(i, TOP), s.f(ws[i - 1])) for i in range(2, n)]
        [s.f(w) for _, S in M.cut for st in S for w in st[:1]] if False else None; s.KK = 400; N = np.zeros((len(P), 2, TOP + 1, s.KK), dtype=np.float32); np.add.at(N, tuple(np.array(T).T), 1); s.N = N; rg = np.random.default_rng([78, seed]); s.Z = np.zeros((len(P), s.KK, TOP + 1, 2)); s.D = np.zeros((len(P), TOP + 1, TOP + 1)); pl = np.arange(TOP + 1); m = 0
        for _ in range(splits):
            half = rg.permutation(len(P)) % 2
            for h in (0, 1):
                m += 1; A = N[half == h].sum(0); B = N[half != h].sum(0)
                for pi in range(len(P)):
                    a = (A - N[pi] if half[pi] == h else A).sum(0)[2:]; b = B - N[pi] if half[pi] != h else B
                    n = a.sum(); c = a.sum(0); pi_ = a.sum(1); mean = (pi_ * pl[2:]).sum() / n; cov = ((pl[2:, None] - mean) * a).sum(0); w = -cov / (c + SHR); q = c / n; w = w - (q * w).sum(); w = w / np.sqrt((q * w * w).sum())
                    nb = b[0][2:].sum(1); mu = np.zeros(TOP + 1); mu[2:] = (b[0][2:] @ w) / np.maximum(nb, 1); ne = b[1].sum(1); e = ((b[1] @ w).sum() - (ne * mu).sum()) / max(ne.sum(), 1)
                    s.Z[pi] += (w[:, None, None] - mu[None, :, None] - np.array([0, e])[None, None, :]); s.D[pi] += mu[:, None] - mu[None, :]
        s.Z /= m; s.D /= m
    def habit(s, p, skip=(), firsts=()):
        pi = s.ix[p]; t = 0.0; n = 0
        for j, ws in enumerate(s.M.whole[p]):
            if j in skip or len(ws) < 5: continue
            for i in range(2, len(ws)): t += s.Z[pi, s.f(ws[i - 1]), min(i, TOP), int(i == len(ws) - 1)]; n += 1
        for ws in firsts:
            for i in range(2, len(ws)): t += s.Z[pi, s.f(ws[i - 1]), min(i, TOP), 0]; n += 1
        return t / (n + KAP)
    def rows(s, p, S, hb):
        pi = s.ix[p]; out = []; done = len(S[0])
        for j in range(1, len(S)):
            b = len(S[j]); final = j == len(S) - 1
            for k in range(2, b): end = int(final and k == b - 1); i = min(done + k, TOP); w = S[j][k - 1]; out.append((s.Z[pi, s.f(w), i, end] - hb, s.D[pi, min(k, TOP), i], k, done + k, kind(w)))
            done += b
        return out
def wt4(R): a = np.array([(x[0], x[1]) for x in R]); return float((a[:, 0] * a[:, 1]).sum() / (a[:, 1] ** 2).sum())
def boot4(by, rg, n=2000): v = np.array([(sum(x[0] * x[1] for x in r), sum(x[1] ** 2 for x in r)) for r in by.values()]); ix = rg.integers(0, len(v), (n, len(v))); return v[ix, 0].sum(1) / v[ix, 1].sum(1)
def pw4(a):
    what, n = a
    if what in ('ZL', 'IT'): R = load(what); M = Place([(r['page'], r['S']) for r in R]); SZ = [tuple(len(s) for s in r['S']) for r in R if len(r['S']) > 1]
    else: M = Place(built(f'work/T25_build_{what}.pkl')); SZ = sizes()
    E = Early4(M); return what, {str(l): [wt4(planted3(E, M, SZ, l, np.random.default_rng([314, int(l * 100), k]))) for k in range(n)] for l in (0, .25, .5, .75, 1)}
if __name__ == '__main__':
    W = dict(dev=['n4lean4_0', 'n4lean_0', 'n4lean_1'], heldout=['n4lean4_2', 'n4lean_3', 'n4lean_2', 'n4lean_4'], power=['ZL', 'IT'])[MODE5]
    with ProcessPoolExecutor(2) as ex: OUT = dict(ex.map(pw4, [(w, 200 if MODE5 == 'power' else 60) for w in W]))
    json.dump(OUT, open(f'work/T31v4_{MODE5}_{FINE}.json', 'w'))
    for w in OUT: m = {l: (np.mean(v), np.std(v)) for l, v in OUT[w].items()}; print(f'{w}: planted -> found: ' + ' | '.join(f'{l}: {a:+.2f} (SD {b:.2f})' for l, (a, b) in m.items()) + f' | 0 and 1 stand {(m["1"][0] - m["0"][0]) / max(m["1"][1], m["0"][1]):.1f} SD apart')
