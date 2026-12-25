"""T35, separate code for the tall sign, second form: the profile of s253 moves too much on placebo spaces, so the same plain logistic is read as a slope (memory weights fixed from the fit without dips; strength = a + g (P - mean P); SE by page), with its own planted runs.
Usage: python3 s262_kt_slope.py"""
import sys, math; sys.argv = ['x', 'none']; src = open('/home/claude/scripts/s253_ktmem.py').read(); exec(compile(src.rsplit("if __name__ ==", 1)[0], 's253', 'exec'), globals())
CH = pickle.load(open('work/T35/chance.pkl', 'rb')); OUT = {}; rg = np.random.default_rng(3620)
def kslope(y, Z, S, P, pg, lags=range(D_)):
    k = Z.shape[1]; pen0 = np.r_[np.full(k, .05), np.full(D_, 1e-3)]; w = logistic(np.c_[Z, S], y, np.zeros(k + D_), pen0)[-D_:]; Pc = P - P.mean(0); lags = list(lags); A = np.c_[Z, Pc[:, :1], S @ w, (S[:, lags] * Pc[:, lags]) @ w[lags]]; pen = np.r_[np.full(k, .05), 1e-3, 1e-6, 1e-6]; b = logistic(A, y, np.r_[np.zeros(k + 1), 1., 0.], pen); m = 1 / (1 + np.exp(-A @ b)); I = np.linalg.inv(A.T @ (A * (m * (1 - m))[:, None]) + np.diag(pen)); U_g = np.array([A[pg == q].T @ (y - m)[pg == q] for q in sorted(set(pg))]); V = I @ (U_g.T @ U_g) @ I; v = (S - S.mean(0)).var(0) * w ** 2; pb = float((v / v.sum()) @ P.mean(0)); return float(b[-1] / b[-2]), float(math.sqrt(V[-1, -1]) / b[-2]), pb, w
share = lambda bc, pb: bc / (1 - bc * pb)
def say(nm, *a, **k): g, se, pb, w = kslope(*a, **k); hi = g + 1.96 * se; OUT[nm] = [g, se, pb]; print(f'   {nm:46s} slope {g:+.2f} (SE {se:.2f}) -> share lost at a dip {share(g, pb):+.2f} (95% {share(g - 1.96 * se, pb):+.2f} to {share(hi, pb) if hi * pb < 1 else float("inf"):+.2f}); {len(a[0])} vords', flush=True)
R, s, p, idx, Z, lag, S = prepare(CH['T34']); y = (s[idx] > 0).astype(float); P = between(p, idx, lag); pg = np.array([R[i]['f'] for i in idx]); by = collections.defaultdict(list); [by[r['f']].append(i) for i, r in enumerate(R) if r['p'] == r['p']]; deal = lambda p: (lambda q: ([q.__setitem__(np.array(v), p[np.array(v)][rg.permutation(len(v))]) for v in by.values()], q)[1])(p.copy())
th = logistic(np.c_[Z, S], y, np.zeros(Z.shape[1] + D_), np.r_[np.full(Z.shape[1], .05), np.full(D_, 1e-6)]); w0 = th[-D_:]; eta = Z @ th[:-D_]; print('planted, 40 runs each')
for b in (0., -.5, -1.):
    V, V1 = [], []
    for _ in range(40): q = deal(p); Pq = between(q, idx, lag); mb = 1 + b * float(Pq[:, 0].mean()); s2 = simulate(R, s, q, idx, eta, w0 / mb, b, lag, rg); S2 = np.where(lag >= 0, s2[np.maximum(lag, 0)], 0.); y2 = (s2[idx] > 0).astype(float); V.append(kslope(y2, Z, S2, Pq, pg)[0]); V1.append(kslope(y2, Z, S2, Pq, pg, [0])[0])
    OUT[f'planted {b}'] = [float(np.mean(V)), float(np.std(V)), float(np.mean(V1)), float(np.std(V1))]; print(f'   {b:+.1f}: slope {np.mean(V):+.2f} (SD {np.std(V):.2f}); vord before only {np.mean(V1):+.2f} (SD {np.std(V1):.2f})', flush=True)
print('real'); say('T34 reading (main)', y, Z, S, P, pg); say('vord before only', y, Z, S, P, pg, lags=[0])
for nm in ('new', 'away'): R2, s_, p2, i2, Z2, l2, S2 = prepare(CH[nm]); say(f'reading: {nm}', y, Z, S, between(p2, idx, lag), pg)
H = np.array([R[i]['H'] for i in idx])
for h in ('2', '3'): m = H == h; k = Z[m].std(0) > 0; say(f'hand {h}', y[m], np.c_[np.ones(m.sum()), Z[m][:, k]], S[m], P[m], pg[m])
sp = lambda sh: np.array([[1 - np.prod([1 - np.nan_to_num(p[k]) if 0 <= k < len(p) else 1 for k in (range(i + 1, i + 1 + d) if sh == 'later' else range(i - 2 * d + 1, i - d + 1))]) * (1 - INSIDE) ** d for d in range(1, D_ + 1)] for i in idx])
for sh in ('later', 'earlier'): say(f'placebo, spaces just {sh}', y, Z, S, np.where(lag >= 0, sp(sh), 0), pg)
v = [kslope(y, Z, S, between(deal(p), idx, lag), pg)[0] for _ in range(40)]; OUT['dealt'] = [float(np.mean(v)), float(np.std(v))]; print(f'   chances dealt afresh: slope {np.mean(v):+.2f} (SD {np.std(v):.2f})'); json.dump(OUT, open('work/T35/kt_slope.json', 'w'), indent=1)
