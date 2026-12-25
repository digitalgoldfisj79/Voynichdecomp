"""T34 step 4b: the same question without a cut.  Strength of the link = a + b x (chance of a dip at this space, from the labels) + c x (freed space) ; partners from the same page and the same third of the space; SE by page.
b = what a real dip does to the link: 0 nothing, -1 breaks it.   Usage: python3 s221_link_slope.py power | real"""
import sys; MODE5 = sys.argv[1] if len(sys.argv) > 1 else 'none'; _b = sys.argv; sys.argv = ['x', 'none']; exec(compile(open('/home/claude/scripts/s220_link_dips.py').read().rsplit("if __name__ ==", 1)[0], 's220', 'exec'), globals()); sys.argv = _b
def blocks(T, pg, l, f, cell):
    out = []
    for p in sorted(set(pg)):
        for k in sorted(set(cell)):
            ix = np.where((pg == p) & (cell == k))[0]
            if len(ix) > 1: out.append((ix, p))
    return out
def score_matrix(T, p, l, f, ix): return np.array([[T.W[p][T.L.get(l[i], len(T.L)), KIND.get(f[j], 9)] for j in ix] for i in ix]) * np.log(2)
def slopes(T, pg, l, f, Z, cell):
    """strength t_i = Z_i . beta by conditional likelihood; returns beta, SE (clustered by page)"""
    B = [(ix, p, score_matrix(T, p, l, f, ix)) for ix, p in blocks(T, pg, l, f, cell)]; b = np.zeros(Z.shape[1]); b[0] = .8
    def parts(b):
        G = collections.defaultdict(lambda: np.zeros(Z.shape[1])); H = np.zeros((Z.shape[1],) * 2)
        for ix, p, M in B: t = Z[ix] @ b; A = t[:, None] * M; q = np.exp(A - A.max(1, keepdims=True)); q /= q.sum(1, keepdims=True); m = (q * M).sum(1); v = (q * M * M).sum(1) - m * m; G[p] += Z[ix].T @ (np.diag(M) - m); H += Z[ix].T @ (Z[ix] * v[:, None])
        return np.array(list(G.values())), H
    for _ in range(30):
        g, H = parts(b); d = np.linalg.solve(H, g.sum(0)); b += np.clip(d, -.5, .5)
        if np.abs(d).max() < 1e-6: break
    g, H = parts(b); I = np.linalg.inv(H); return b, np.sqrt(np.diag(I @ (g.T @ g) @ I))
if __name__ == '__main__':
    X = load4(); rg = np.random.default_rng(3421); pg, l, f = (np.array([x[k] if k == 'pg' else (x['L'][-1] if k == 'l' else x['R'][0]) for x in X], dtype=object) for k in ('pg', 'l', 'f')); J = np.array([x['J'] for x in X]); e = np.array([x['e'] for x in X]); cell = thirds(e); T = J2(list(zip(pg, l, f)), set(pg)); pd, _ = dipodds(J); z = lambda pd, e: np.c_[np.ones(len(e)), pd - pd.mean(), np.clip(e, -1, 1.5)]; OUT = {}
    if MODE5 == 'power':
        by = collections.defaultdict(list); [by[(p, c)].append(i) for i, (p, c) in enumerate(zip(pg, cell))]; by = [np.array(v) for v in by.values()]
        for drop in (0, .35, .65, 1):
            R = []
            for _ in range(20):
                s = np.arange(len(X)); [s.__setitem__(v, v[rg.permutation(len(v))]) for v in by]; p0 = pd[s]; g = f.copy(); hit = rg.random(len(X)) < p0 * drop
                for v in by: h = v[hit[v]]; g[h] = f[v[rg.integers(0, len(v), len(h))]]
                R.append(slopes(T, pg, l, g, z(p0, e), cell)[0][1])
            OUT[str(drop)] = [float(np.mean(R)), float(np.std(R))]; print(f'   link broken at {drop:.0%} of true dips -> slope {np.mean(R):+.2f} (SD {np.std(R):.2f})', flush=True)
        json.dump(OUT, open('work/T34/power_slope.json', 'w'), indent=1)
