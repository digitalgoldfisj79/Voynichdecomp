"""T34 step 4: strength of the link at pen dips, with the space held.  Usage: python3 s220_link_dips.py power | real"""
import sys; MODE4 = sys.argv[1] if len(sys.argv) > 1 else 'none'; _a = sys.argv; sys.argv = ['x', 'none']
exec(compile(open('/home/claude/scripts/s195_scale.py').read().rsplit("if __name__ ==", 1)[0], 's195', 'exec'), globals()); st_strength = strength
G19 = {}; exec(compile(open('/home/claude/scripts/s219_dip.py').read().split("\nif __name__ ==", 1)[0], 's219', 'exec'), G19); sys.argv = _a
def medfree(w, *cats):
    e = np.array(w, float) - np.median(w); ix = []
    for c in cats: d = collections.defaultdict(list); [d[x].append(i) for i, x in enumerate(c)]; ix.append([np.array(v) for v in d.values()])
    for _ in range(15):
        for g in ix:
            for v in g: e[v] -= np.median(e[v])
    return e
def load4():
    """inside-the-line plain spaces (no drawings) of hands 2 and 3 with ink gap, box gap and jump"""
    ids, K, c, J, raw, bef, aft = G19['jump'](); P = json.load(open('work/T14_pages_scale.json')); ok = {f for f, p in P.items() if p['cw'] >= 13 and p.get('gaps')}; gap = {int(r['id']): float(r['E4_gap']) for r in csv.DictReader(open('work/T14_ink_v2.csv')) if r['E4_gap'] != 'nan'}
    X = [dict(id=int(i), pg=k['f'], H=k['H'], line=k['line'], i=k['i'], n=k['n'], L=U(k['L']), R=U(k['R']), w=min(gap[int(i)] / P[k['f']]['cw'], 3.0), box=min(k['box_w'], 3.0), J=J[j], raw=raw[j], bef=bef[j], aft=aft[j]) for j, (i, k) in enumerate(zip(ids, K)) if k['f'] in ok and k['mark'] == 1 and 1 < k['i'] < k['n'] and int(i) in gap and np.isfinite(J[j])]
    for x, e, b in zip(X, medfree([x['w'] for x in X], [x['pg'] for x in X], [x['L'][-1] for x in X], [x['R'][0] for x in X]), medfree([x['box'] for x in X], [x['pg'] for x in X], [x['L'][-1] for x in X], [x['R'][0] for x in X])): x['e'] = e; x['eb'] = b
    return X
def thirds(e): return np.digitize(e, np.quantile(e, [1 / 3, 2 / 3]))
def held(T, pg, l, f, top, cell):
    """strength in the top group minus the rest, within cells of equal space, joined by inverse variance"""
    D, W, S = [], [], []
    for k in sorted(set(cell)): a = st_strength(T, pg, l, f, (cell == k) & top); b = st_strength(T, pg, l, f, (cell == k) & ~top); v = a[1] ** 2 + b[1] ** 2; D.append(a[0] - b[0]); W.append(1 / v); S.append((a, b))
    W = np.array(W); return float((np.array(D) * W).sum() / W.sum()), float(W.sum() ** -.5), S
def dipodds(x):
    """chance of a real dip given the jump, from the 503 labels (clear 1, perhaps one half, none 0); logistic on the jump"""
    Y = {}; [Y.update({int(k): v / 2 for k, v in json.load(open(f'work/T34/labels_{m}.json')).items()}) for m in ('dev', 'heldout')]; ids, K, c, J, *_ = G19['jump'](); pos = {int(i): j for j, i in enumerate(ids)}; a = np.array([J[pos[i]] for i in Y]); y = np.array(list(Y.values())); ok = np.isfinite(a); a, y = a[ok], y[ok]; b = np.zeros(2); Z = np.c_[np.ones(len(a)), a]
    for _ in range(50): p = 1 / (1 + np.exp(-Z @ b)); b += np.linalg.solve(Z.T @ (Z * (p * (1 - p))[:, None]), Z.T @ (y - p))
    return 1 / (1 + np.exp(-(b[0] + b[1] * np.asarray(x)))), b
if __name__ == '__main__':
    X = load4(); rg = np.random.default_rng(3420); pg, l, f = (np.array([x[k] if k == 'pg' else (x['L'][-1] if k == 'l' else x['R'][0]) for x in X], dtype=object) for k in ('pg', 'l', 'f')); J = np.array([x['J'] for x in X]); e = np.array([x['e'] for x in X]); cell = thirds(e); T = J2(list(zip(pg, l, f)), set(pg)); pd, b = dipodds(J); OUT = dict(n=len(X), logistic=b.tolist()); q = lambda a: J >= np.quantile(J, a)
    print(f'{len(X)} spaces on {len(set(pg))} pages; chance of a dip from the labels: all {pd.mean():.0%}, top fifth of jumps {pd[q(.8)].mean():.0%}, the rest {pd[~q(.8)].mean():.0%}, top tenth {pd[q(.9)].mean():.0%}')
    if MODE4 == 'power':
        by = collections.defaultdict(list); [by[(p, c)].append(i) for i, (p, c) in enumerate(zip(pg, cell))]; by = [np.array(v) for v in by.values()]
        for drop in (0, .35, .65, 1):
            R = {.8: [], .9: []}
            for _ in range(40):
                s = np.arange(len(X)); [s.__setitem__(v, v[rg.permutation(len(v))]) for v in by]; J0 = J[s]; p0 = pd[s]; g = f.copy(); hit = rg.random(len(X)) < p0 * drop          # jumps dealt afresh inside page and width: no real tie to the link; then the link is broken at a share of the true dips
                for v in by: h = v[hit[v]]; g[h] = f[v[rg.integers(0, len(v), len(h))]]
                for a in R: R[a].append(held(T, pg, l, g, J0 >= np.quantile(J0, a), cell)[0])
            OUT[str(drop)] = {str(a): [float(np.mean(v)), float(np.std(v))] for a, v in R.items()}; print(f'   link broken at {drop:.0%} of true dips -> top fifth minus the rest {np.mean(R[.8]):+.3f} (SD {np.std(R[.8]):.3f}) | top tenth minus the rest {np.mean(R[.9]):+.3f} (SD {np.std(R[.9]):.3f})', flush=True)
        json.dump(OUT, open('work/T34/power.json', 'w'), indent=1)
