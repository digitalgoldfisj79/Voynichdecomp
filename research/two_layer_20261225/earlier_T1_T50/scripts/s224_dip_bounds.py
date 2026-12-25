"""T34 bounds on the drop of the link at dips.   Usage: python3 s224_dip_bounds.py"""
import sys; exec(compile(open('/home/claude/scripts/s222_dips_real.py').read().rsplit("if __name__ ==", 1)[0], 's222', 'exec'), globals())
def logit(a, y):
    ok = np.isfinite(a); a, y = a[ok], y[ok]; b = np.zeros(2); Z = np.c_[np.ones(len(a)), a]
    for _ in range(60): p = 1 / (1 + np.exp(-Z @ b)); b += np.linalg.solve(Z.T @ (Z * (p * (1 - p))[:, None]) + 1e-6 * np.eye(2), Z.T @ (y - p))
    return b
def labels(): Y = {}; [Y.update({int(k): v for k, v in json.load(open(f'work/T34/labels_{m}.json')).items()}) for m in ('dev', 'heldout')]; return Y
def farjump():
    """jump on ink at least 1.2 letters from the space, freed of page, of the touching glyphs, of the glyphs measured and of vord lengths"""
    F = pickle.load(open('work/T34/far.pkl', 'rb')); ids, K, c = G19['jump']()[:3]; a = np.array([F[int(i)][1][0] if F[int(i)][1] else np.nan for i in ids]); b = np.array([F[int(i)][0][0] if F[int(i)][0] else np.nan for i in ids]); L = [U(k['L']) for k in K]; R = [U(k['R']) for k in K]; g = lambda x, j: x[j] if -len(x) <= j < len(x) else '-'; C = [c['pg'], c['l1'], c['r1'], c['l2'], c['r2'], [g(x, -3) for x in L], [g(x, 2) for x in R], [g(x, 3) for x in R], [g(x, -4) for x in L], [min(len(x), 8) for x in L], [min(len(x), 8) for x in R]]; return {int(i): v for i, v in zip(ids, G19['free'](a - b, *C))}, {int(i): v for i, v in zip(ids, G19['free'](a, *C))}, {int(i): v for i, v in zip(ids, G19['free'](b, *C))}
def prep(X): return [np.array([x[k] if k == 'pg' else (x['L'][-1] if k == 'l' else x['R'][0]) for x in X], dtype=object) for k in ('pg', 'l', 'f')]
def run(X, pd, extra=None, width='e'):
    pg, l, f = prep(X); e = np.array([x[width] for x in X]); cell = thirds(e); T = J2(list(zip(pg, l, f)), set(pg)); Z = [np.ones(len(e)), pd - pd.mean(), np.clip(e, -1, 1.5)] + ([] if extra is None else [v - v.mean() for v in extra]); b, se = slopes(T, pg, l, f, np.stack(Z, 1), cell); return b, se
if __name__ == '__main__':
    X = load4(); rg = np.random.default_rng(3424); OUT = {}; J = np.array([x['J'] for x in X]); Y = labels(); pd, _ = dipodds(J); fj, fa, fb = farjump(); say = lambda nm, b, se: (OUT.__setitem__(nm, [float(b[1]), float(se[1])]), print(f'   {nm:62s} b {b[1]:+.2f} (SE {se[1]:.2f}; 95% {b[1] - 1.96 * se[1]:+.2f} to {b[1] + 1.96 * se[1]:+.2f})', flush=True))
    y2 = np.array(list(Y.values())); v = np.array([fj.get(i, np.nan) for i in Y]); ok = np.isfinite(v) & (y2 != 1); print(f'FAR INK against the labels: AUC clear against none {G19["auc"](v[ok], (y2[ok] == 2).astype(int)):.3f} ({ok.sum()} spaces)'); lb = logit(v, y2 / 2); far_all = np.array([fj.get(x['id'], np.nan) for x in X]); has = np.isfinite(far_all); Xf = [x for x, h in zip(X, has) if h]; pf = 1 / (1 + np.exp(-(lb[0] + lb[1] * far_all[has]))); print(f'   chance of a dip from far ink: top fifth {pf[pf >= np.quantile(pf, .8)].mean():.0%}, rest {pf[pf < np.quantile(pf, .8)].mean():.0%}; correlation of the two jumps {np.corrcoef(far_all[has], J[has])[0, 1]:.2f}')
    say('frozen measure, all', *run(X, pd)); say('(1) FAR INK', *run(Xf, pf)); say('    frozen measure on the same spaces', *run(Xf, pd[has]))
    place = np.array([min(x['i'], 9) for x in X], float); endp = np.array([min(x['n'] - x['i'], 9) for x in X], float); ll = np.array([min(len(x['L']), 8) for x in X], float); lr = np.array([min(len(x['R']), 8) for x in X], float); say('(4) with place in line and both lengths', *run(X, pd, [place, endp, ll, lr])); say('    far ink, with place and lengths', *run(Xf, pf, [place[has], endp[has], ll[has], lr[has]]))
    print('(2) strength of the link by fifths of the jump (much lighter ... much darker), space held'); pg, l, f = prep(X); cell = thirds(np.array([x['e'] for x in X])); T = J2(list(zip(pg, l, f)), set(pg))
    for nm, j, XX in (('frozen measure', J, X), ('far ink', far_all[has], Xf)):
        p2, l2, f2 = prep(XX); c2 = thirds(np.array([x['e'] for x in XX])); T2 = J2(list(zip(p2, l2, f2)), set(p2)); g = np.digitize(j, np.quantile(j, [.2, .4, .6, .8])); S = []
        for q in range(5): a = [st_strength(T2, p2, l2, f2, (g == q) & (c2 == k)) for k in range(3)]; w = np.array([1 / x[1] ** 2 for x in a]); S.append((float(sum(x[0] * u for x, u in zip(a, w)) / w.sum()), float(w.sum() ** -.5)))
        OUT[f'fifths {nm}'] = S; print(f'   {nm:16s} ' + '  '.join(f'{a:.2f} ({b:.2f})' for a, b in S))
    print('(3) swaps, 20 runs each')
    for nm, c in (('same glyph before', l), ('same glyph after', f)):
        B = []
        for _ in range(20):
            s = np.arange(len(X)); [s.__setitem__(v, v[rg.permutation(len(v))]) for v in (np.where(c == u)[0] for u in set(c))]; B.append(run(X, pd[s])[0][1])
        OUT[f'swap {nm}'] = [float(np.mean(B)), float(np.std(B))]; print(f'   jumps exchanged among spaces with the {nm}: b {np.mean(B):+.2f} (SD {np.std(B):.2f})', flush=True)
    json.dump(OUT, open('work/T34/bounds.json', 'w'), indent=1)
