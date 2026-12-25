"""T33: full-chain power.  Hidden line ends are planted BEFORE the widths are freed of page, glyph before and glyph after: the space keeps its place in the tail, but its two vords become a line-end vord and a line-start vord of the same page, and the glyph effects follow the new glyphs.
Then the whole pipeline runs.  Shows what the freeing itself hides.   Usage: python3 s205_chain_power.py"""
import sys; sys.argv = ['x', 'none']; exec(compile(open('/home/claude/scripts/s204_clean.py').read().split("\nif __name__ ==", 1)[0], 's204', 'exec'), globals())
def effects(w, *cats):
    """typical (median) effect of each category value, from the same sweeps as typical()"""
    e = np.array(w, float); mu = np.median(e); e = e - mu; E = [collections.defaultdict(float) for _ in cats]; ix = []
    for c in cats: d = collections.defaultdict(list); [d[x].append(i) for i, x in enumerate(c)]; ix.append({k: np.array(v) for k, v in d.items()})
    for _ in range(15):
        for j, g in enumerate(ix):
            for k, v in g.items(): m = np.median(e[v]); e[v] -= m; E[j][k] += m
    return mu, E, e
def plain_weight(R, LS, t, rg, end, m):
    inn = [v for v, z in zip(R, t) if not z]; wd = [v for v, z in zip(R, t) if z]; L = Like(inn, LS, wd, end=end); return lam(L.rows(np.arange(L.oth0, len(L.pool)), np.array([v[2] for v in wd])))
if __name__ == '__main__':
    pages = herbal_pages(); X, w, e, nb, T, LS, LE, R, Lb = sets4(lambda r: r['f'] in pages, lambda r: r['w']); rg = np.random.default_rng(3205); pg = [r['f'] for r in X]; la = [U(r['L'])[-1] for r in X]; fi = [U(r['R'])[0] for r in X]; mu, E, e0 = effects(w, pg, la, fi); P = np.unique(pg, return_inverse=True)[1]; bs, be = collections.defaultdict(list), collections.defaultdict(list); [bs[p].append(v) for p, v, _ in LS]; [be[p].append(v) for p, v, _ in LE]; OUT = {}; k = int(round(.2 * len(X)))
    print(f'HERBAL A, {len(X)} spaces; top fifth {k}.  planted share of hidden line ends in the widest fifth -> weight found (SD over 60 runs)')
    for h in (0, .36, .72, 1):
        Z = []
        for _ in range(60):
            z = e0.copy()
            for p in range(P.max() + 1): i = np.where(P == p)[0]; z[i] = z[rg.permutation(i)]                                   # residual spaces dealt afresh within the page: no real tie to any vord
            tail = np.argsort(-z)[:k]; R2, L2 = list(R), list(Lb)
            for i in tail:
                if rg.random() < h and bs[pg[i]] and be[pg[i]]: R2[i] = (pg[i], bs[pg[i]][int(rg.integers(len(bs[pg[i]])))], R[i][2]); L2[i] = (pg[i], be[pg[i]][int(rg.integers(len(be[pg[i]])))], Lb[i][2])
            w2 = np.array([mu + E[0][pg[i]] + E[1][L2[i][1][-1]] + E[2][R2[i][1][0]] + z[i] for i in range(len(X))]); e2 = typical(w2, pg, [v[1][-1] for v in L2], [v[1][0] for v in R2]); t = e2 >= np.quantile(e2, .8); Z.append(plain_weight(R2, LS, t, rg, False, 0) + plain_weight(L2, LE, t, rg, True, 0))
        Z = np.array(Z); OUT[str(h)] = [Z.mean(0).tolist(), Z.std(0).tolist()]; print(f'   {h:.2f}: vord after, first glyph {Z[:, 0].mean():+.2f} ({Z[:, 0].std():.2f}), the rest {Z[:, 1].mean():+.2f} ({Z[:, 1].std():.2f}) | vord before, last glyph {Z[:, 2].mean():+.2f} ({Z[:, 2].std():.2f}), the rest {Z[:, 3].mean():+.2f} ({Z[:, 3].std():.2f})', flush=True)
    for j, nm in enumerate(('vord after, first glyph', 'vord after, the rest', 'vord before, last glyph', 'vord before, the rest')): a, b = OUT['0'], OUT['0.72']; print(f'   {nm:26s} 0 and 0.72 stand {(b[0][j] - a[0][j]) / max(a[1][j], b[1][j]):.1f} SD apart')
    t = e >= np.quantile(e, .8); OUT['real'] = list(map(float, plain_weight(R, LS, t, rg, False, 0) + plain_weight(Lb, LE, t, rg, True, 0))); print('   real, on the same raw scale: vord after, first glyph {:+.2f}, the rest {:+.2f} | vord before, last glyph {:+.2f}, the rest {:+.2f}'.format(*OUT['real'])); json.dump(OUT, open('work/T33_chain_power.json', 'w'), indent=1)
