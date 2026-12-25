"""T31 PLANT, version 5: as version 4, but the 'earliness' of a vord is learned by ridge regression from its build (first two units, last two units, length, tall sign, common whole vords), cross-fitted as before.
Usage: RIDGE=30 python3 s185_plant5.py dev | heldout | power"""
import sys; MODE6 = sys.argv[1]; sys.argv = ['x', 'none']; exec(compile(open('/home/claude/scripts/s184_plant4.py').read().rsplit("if __name__ ==", 1)[0], 's184', 'exec'), globals())
RIDGE = float(os.environ.get('RIDGE', 30))
def feats(w): return [('1', w[0]), ('2', tuple(w[:2])), ('e', w[-1]), ('E', tuple(w[-2:])), ('n', min(len(w), 8)), ('g', any(x in ('k', 't', 'p', 'f', 'ckh', 'cth', 'cph', 'cfh') for x in w)), ('w', tuple(w))]
class Early5:
    def __init__(s, M, seed=0, splits=20):
        s.M = M; P = M.pages; s.ix = {p: i for i, p in enumerate(P)}; c = collections.Counter(f for p in P for ws in M.whole[p] for w in ws[1:-1] for f in feats(w)); s.lab = {f: i for i, f in enumerate(sorted((f for f, n in c.items() if n >= 15), key=str))}; m = len(s.lab); X, pg, pl, en = [], [], [], []
        for p in P:
            for ws in M.whole[p]:
                n = len(ws)
                if n >= 5:
                    for i in range(2, n): X.append(s.x(ws[i - 1])); pg.append(s.ix[p]); pl.append(min(i, TOP)); en.append(int(i == n - 1))
        X = np.array(X); pg = np.array(pg); pl = np.array(pl); en = np.array(en); s.X = X; rg = np.random.default_rng([79, seed]); nP = len(P); s.W = np.zeros((nP, m)); s.mu = np.zeros((nP, TOP + 1)); s.e = np.zeros(nP); s.D = np.zeros((nP, TOP + 1, TOP + 1)); y = -pl.astype(float)
        XX = np.array([X[pg == i].T @ X[pg == i] for i in range(nP)]); XY = np.array([X[pg == i].T @ y[pg == i] for i in range(nP)]); SX = np.array([X[pg == i].sum(0) for i in range(nP)]); SY = np.array([y[pg == i].sum() for i in range(nP)]); NN = np.array([(pg == i).sum() for i in range(nP)]); one = np.eye(TOP + 1)[pl]; PX = np.array([(one[(pg == i) & (en == 0)].T @ X[(pg == i) & (en == 0)]) for i in range(nP)]); PN = np.array([one[(pg == i) & (en == 0)].sum(0) for i in range(nP)]); QX = np.array([(one[(pg == i) & (en == 1)].T @ X[(pg == i) & (en == 1)]) for i in range(nP)]); QN = np.array([one[(pg == i) & (en == 1)].sum(0) for i in range(nP)]); cnt = 0
        for _ in range(splits):
            half = rg.permutation(nP) % 2
            for h in (0, 1):
                cnt += 1; a = half == h; b = ~a; A = [z[a].sum(0) for z in (XX, XY, SX, SY, NN)]; B = [z[b].sum(0) for z in (PX, PN, QX, QN)]
                for i in range(nP):
                    Ai = [z - q[i] for z, q in zip(A, (XX, XY, SX, SY, NN))] if a[i] else A; Bi = [z - q[i] for z, q in zip(B, (PX, PN, QX, QN))] if b[i] else B; xb = Ai[2] / Ai[4]; yb = Ai[3] / Ai[4]; C = Ai[0] - Ai[4] * np.outer(xb, xb); w = np.linalg.solve(C + RIDGE * np.eye(m), Ai[1] - Ai[4] * xb * yb); sd = np.sqrt(max(w @ C @ w / Ai[4], 1e-12)); w = w / sd; mu = np.zeros(TOP + 1); mu[2:] = (Bi[0][2:] @ w) / np.maximum(Bi[1][2:], 1); e = ((Bi[2] @ w).sum() - (Bi[3] * mu).sum()) / max(Bi[3].sum(), 1); s.W[i] += w; s.mu[i] += mu; s.e[i] += e
        s.W /= cnt; s.mu /= cnt; s.e /= cnt; s.memo = {}
    def x(s, w):
        v = np.zeros(len(s.lab))
        for f in feats(w):
            j = s.lab.get(f)
            if j is not None: v[j] = 1
        return v
    def z(s, pi, w, i, end):
        k = (pi, tuple(w))
        if k not in s.memo: s.memo[k] = float(s.W[pi] @ s.x(w))
        return s.memo[k] - s.mu[pi, i] - (s.e[pi] if end else 0)
    def habit(s, p, skip=(), firsts=()):
        pi = s.ix[p]; t = 0.0; n = 0
        for j, ws in enumerate(s.M.whole[p]):
            if j in skip or len(ws) < 5: continue
            for i in range(2, len(ws)): t += s.z(pi, ws[i - 1], min(i, TOP), i == len(ws) - 1); n += 1
        for ws in firsts:
            for i in range(2, len(ws)): t += s.z(pi, ws[i - 1], min(i, TOP), False); n += 1
        return t / (n + KAP)
    def rows(s, p, S, hb):
        pi = s.ix[p]; out = []; done = len(S[0])
        for j in range(1, len(S)):
            b = len(S[j]); final = j == len(S) - 1
            for k in range(2, b): i = min(done + k, TOP); w = S[j][k - 1]; out.append((s.z(pi, w, i, final and k == b - 1) - hb, s.mu[pi, min(k, TOP)] - s.mu[pi, i], k, done + k, kind(w)))
            done += b
        return out
def pw5(a):
    what, n = a
    if what in ('ZL', 'IT'): R = load(what); M = Place([(r['page'], r['S']) for r in R]); SZ = [tuple(len(s) for s in r['S']) for r in R if len(r['S']) > 1]
    else: M = Place(built(f'work/T25_build_{what}.pkl')); SZ = sizes()
    E = Early5(M); return what, {str(l): [wt4(planted3(E, M, SZ, l, np.random.default_rng([315, int(l * 100), k]))) for k in range(n)] for l in (0, .25, .5, .75, 1)}
if __name__ == '__main__':
    W = dict(dev=['n4lean4_0', 'n4lean_0', 'n4lean_1'], heldout=['n4lean4_2', 'n4lean_3', 'n4lean_2', 'n4lean_4'], power=['ZL', 'IT'])[MODE6]
    with ProcessPoolExecutor(2) as ex: OUT = dict(ex.map(pw5, [(w, 200 if MODE6 == 'power' else 60) for w in W]))
    json.dump(OUT, open(f'work/T31v5_{MODE6}_{RIDGE:g}.json', 'w'))
    for w in OUT: m = {l: (np.mean(v), np.std(v)) for l, v in OUT[w].items()}; print(f'{w}: planted -> found: ' + ' | '.join(f'{l}: {a:+.2f} (SD {b:.2f})' for l, (a, b) in m.items()) + f' | 0 and 1 stand {(m["1"][0] - m["0"][0]) / max(m["1"][1], m["0"][1]):.1f} SD apart')
