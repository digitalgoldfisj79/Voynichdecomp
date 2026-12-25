"""T34, Q3 and the rest: dips inside vords, evenness of the dips, line starts, openers after a dip, and how even the result is over pages.   Usage: python3 s228_where_dips.py"""
import sys; exec(compile(open('/home/claude/scripts/s224_dip_bounds.py').read().rsplit("if __name__ ==", 1)[0], 's224', 'exec'), globals()); G17 = {}; _c = sys.argv; sys.argv = ['x', 'none']; exec(compile(open('/home/claude/scripts/s217_darkness2.py').read().split("\nif __name__ ==", 1)[0], 's217', 'exec'), G17); sys.argv = _c; import cv2, math
def steps(im, x0, y0, x1, y1, cw):
    """red density in neighbouring one-letter windows from the start of the vord"""
    H, W = im.shape[:2]; a, b = max(0, int(x0) - 2), min(W, int(math.ceil(x1)) + 2); t, u = max(0, int(y0) - 3), min(H, int(math.ceil(y1)) + 3); C = im[t:u, a:b]
    if C.shape[0] < 8 or C.shape[1] < 6: return None
    O, L, _ = G17['od'](C); D = 1 - L / np.median(L[L >= np.median(L)]); thr = .5 * np.percentile(D, 98); q = (y1 - y0) * .2; r0, r1 = G17['band'](D, cw, y0 - t + q, y1 - t - q); m = D[r0:r1] > thr; E = O[r0:r1]; col = np.where(m.any(0))[0]
    if len(col) < 3: return None
    s, e = col.min(), col.max() + 1; w = max(3, int(round(cw))); n = int((e - s) // w); out = []
    for j in range(n): k = m[:, s + j * w:s + (j + 1) * w]; out.append(math.log(max(E[:, s + j * w:s + (j + 1) * w][k][:, 2].mean(), 1e-3)) if k.sum() >= 6 else np.nan)
    return out, (e - s) / w
if __name__ == '__main__':
    X = load4(); rg = np.random.default_rng(3428); OUT = {}; J = np.array([x['J'] for x in X]); M = {int(r['id']): r for r in csv.DictReader(open('work/T14_manifest_blind.csv'))}
    # Q3: rises between neighbouring one-letter windows inside vords against rises across spaces
    pth = 'work/T34/steps.pkl'
    if not os.path.exists(pth):
        by = collections.defaultdict(list); [by[M[x['id']]['service']].append(x['id']) for x in X]; S = {}
        for s, ids in by.items():
            im = cv2.imread(f'ext3/yale_1700/{s}.jpg').astype(np.float32)
            for i in ids: r = M[i]; S[i] = steps(im, *(float(r[k]) for k in ('rx0', 'ry0', 'rx1', 'ry1', 'cw')))
        pickle.dump(S, open(pth, 'wb'))
    S = pickle.load(open(pth, 'rb')); U1, G1, G2, PG, NV = [], [], [], [], 0
    for x in X:
        z = S.get(x['id'])
        if not z: continue
        d, wd = z; g = x['R']; NV += 1; at = lambda j: g[min(len(g) - 1, int((j + .5) / max(wd, 1) * len(g)))]
        for j in range(len(d) - 1): U1.append(d[j + 1] - d[j]); G1.append(at(j)); G2.append(at(j + 1)); PG.append(x['pg'])
    ins = G19['free'](np.array(U1), PG, G1, G2, [a + b for a, b in zip(G1, G2)]); ins = ins[np.isfinite(ins)]; sp = J - np.median(J); ins = ins - np.median(ins); print(f'Q3: {len(sp)} spaces, {len(ins)} steps inside {NV} vords ({len(ins) / NV:.1f} a vord); spread of the falling side: spaces {np.sqrt((sp[sp < 0] ** 2).mean()):.3f}, inside {np.sqrt((ins[ins < 0] ** 2).mean()):.3f}')
    for t in (.2, .3, .4): a = np.mean(sp > t) - np.mean(sp < -t); b = np.mean(ins > t) - np.mean(ins < -t); OUT[f'Q3 {t}'] = [float(np.mean(sp > t)), float(np.mean(sp < -t)), float(np.mean(ins > t)), float(np.mean(ins < -t)), len(ins) / NV]; print(f'   rise above {t}: at a space {np.mean(sp > t):.1%}, fall as large {np.mean(sp < -t):.1%}, excess {a:.1%} | inside, per step {np.mean(ins > t):.1%}, fall {np.mean(ins < -t):.1%}, excess {b:.1%}, per vord {b * len(ins) / NV:.1%}')
    # evenness: vords between dips in the labelled strips, against dips dealt at random within the same lines
    K = G19['jump']()[1]; ids = G19['jump']()[0]; pos = {int(i): k for i, k in zip(ids, K)}; Y = labels(); L = collections.defaultdict(list); [L[(pos[i]['f'], pos[i]['line'])].append((pos[i]['i'], y)) for i, y in Y.items() if i in pos]; seq = [[y for _, y in sorted(v)] for v in L.values()]
    def gaps(seq, m):
        o = []
        for s in seq: q = [i for i, y in enumerate(s) if y >= m]; o += [b - a for a, b in zip(q, q[1:])]
        return o
    for m, nm in ((1, 'clear and perhaps'), (2, 'clear only')):
        g = gaps(seq, m); N = np.array([[np.mean(np.array(q) == 1), np.mean(q)] for q in (gaps([list(rg.permutation(s)) for s in seq], m) for _ in range(2000)) if len(q)]); OUT[f'gaps {nm}'] = [len(g), float(np.mean(np.array(g) == 1)), float(N[:, 0].mean()), float(N[:, 0].std()), float(np.mean(g)), float(N[:, 1].mean())]; print(f'evenness, {nm}: {len(g)} gaps in {len(seq)} lines; dips at two spaces running {np.mean(np.array(g) == 1):.0%}, dealt at random {N[:, 0].mean():.0%} (SD {N[:, 0].std():.0%}); mean gap {np.mean(g):.1f} vords; spaces that are dips {np.mean([y >= m for s in seq for y in s]):.0%}')
    # likeness of ink k vords apart (whole right vords, glyphs out), against shuffles inside the line
    Rz = pickle.load(open('work/T34/dark2.pkl', 'rb')); KK = [pos[x['id']] for x in X]; v = np.array([(Rz[x['id']][1] or {}).get('a_rall', np.nan) for x in X]); f3 = G19['free'](v, [x['pg'] for x in X], [x['R'][0] for x in X], [x['R'][-1] for x in X], [tuple(x['R'][:3]) for x in X], [min(len(x['R']), 8) for x in X]); LL = collections.defaultdict(dict); [LL[(x['pg'], x['line'])].__setitem__(x['i'], q) for x, q in zip(X, f3) if np.isfinite(q)]; LL = [d for d in LL.values() if len(d) >= 5]
    def acf(D, k): a = [(d[i], d[i + k]) for d in D for i in d if i + k in d]; a = np.array(a); return float(np.corrcoef(a[:, 0], a[:, 1])[0, 1])
    real = [acf(LL, k) for k in range(1, 7)]; N = []
    for _ in range(200): Q = [dict(zip(d, rg.permutation(list(d.values())))) for d in LL]; N.append([acf(Q, k) for k in range(1, 7)])
    N = np.array(N); OUT['likeness'] = [real, N.mean(0).tolist(), N.std(0).tolist()]; print('likeness of ink 1..6 vords apart minus shuffled, in SD: ' + '  '.join(f'{(a - m) / s:+.1f}' for a, m, s in zip(real, N.mean(0), N.std(0))) + ' | raw ' + ' '.join(f'{a:+.2f}' for a in real) + ' | shuffled ' + ' '.join(f'{a:+.2f}' for a in N.mean(0)))
    # which openers follow a dip: ink just BEFORE the space (freed of page and of the vord it belongs to), by the opener that comes next; and far ink after it
    bef = G19['free'](np.array([x['bef'] for x in X]), [x['pg'] for x in X], [x['L'][-1] for x in X], [tuple(x['L'][-3:]) for x in X]); f1 = np.array([KIND.get(x['R'][0], 9) for x in X]); nm = {v: k for k, v in KIND.items()}; print('ink left just before each opener (minus = running dry; SE by page):'); o = {}
    for k in range(10):
        m = f1 == k; u = sorted(set(x['pg'] for x in X)); a = np.array([[bef[[i for i in np.where(m)[0] if X[i]['pg'] == p]].sum(), sum(1 for i in np.where(m)[0] if X[i]['pg'] == p)] for p in u]) if m.sum() > 100 else None
        if a is not None: s = a[rg.integers(0, len(u), (1000, len(u)))].sum(1); o[k] = [float(a[:, 0].sum() / a[:, 1].sum()), float((s[:, 0] / s[:, 1]).std()), int(m.sum())]
    OUT['before opener'] = {str(k): v for k, v in o.items()}; print('   ' + ' | '.join(f'{ {0: "ch", 1: "sh", 2: "d", 3: "o", 4: "q", 5: "y", 6: "s", 7: "k t p f", 8: "cth..", 9: "other (a l r e)"}[k]} {v[0]:+.3f} ({v[1]:.3f}; {v[2]})' for k, v in o.items()))
    # pages: is the loss spread evenly?  40 random halvings, near and far ink together
    fj = farjump()[0]; F = np.array([fj.get(x['id'], np.nan) for x in X]); both = J / J.std() + np.where(np.isfinite(F), F / np.nanstd(F), np.nan); D = dict(zip([x['id'] for x in X], both)); y2 = np.array(list(Y.values())); lb = logit(np.array([D.get(i, np.nan) for i in Y]), y2 / 2); h = np.isfinite(both); XX = [x for x, z in zip(X, h) if z]; pb = 1 / (1 + np.exp(-(lb[0] + lb[1] * both[h]))); pp = np.array(sorted(set(x['pg'] for x in XX))); R = []
    for _ in range(40): a = set(rg.permutation(pp)[:len(pp) // 2]); m = np.array([x['pg'] in a for x in XX]); R.append([run([x for x, z in zip(XX, m) if z], pb[m])[0][1], run([x for x, z in zip(XX, ~m) if z], pb[~m])[0][1]])
    R = np.array(R); OUT['halves'] = [float(R.mean()), float((R[:, 0] - R[:, 1]).std()), float((R < 0).mean()), float((R < -.3).mean())]; print(f'40 random halvings of the pages, both measures: mean b {R.mean():+.2f}; difference between halves SD {(R[:, 0] - R[:, 1]).std():.2f}; halves with b below 0: {(R < 0).mean():.0%}, below -0.3: {(R < -.3).mean():.0%}')
    for nme, sel in (('hand 2, bathing pages', lambda x: x['H'] == '2' and x['pg'][:3] in ('f75', 'f76', 'f77', 'f78', 'f79', 'f80', 'f81', 'f82', 'f83', 'f84')), ('hand 2, other pages', lambda x: x['H'] == '2' and x['pg'][:3] not in ('f75', 'f76', 'f77', 'f78', 'f79', 'f80', 'f81', 'f82', 'f83', 'f84')), ('hand 3, star pages', lambda x: x['H'] == '3' and x['pg'][:3] in ('f10', 'f11')), ):
        m = np.array([sel(x) for x in XX]); b, se = run([x for x, z in zip(XX, m) if z], pb[m]); OUT[nme] = [float(b[1]), float(se[1]), int(m.sum())]; print(f'   {nme:24s} b {b[1]:+.2f} (SE {se[1]:.2f}; {m.sum()} spaces)')
    json.dump(OUT, open('work/T34/where.json', 'w'), indent=1)
