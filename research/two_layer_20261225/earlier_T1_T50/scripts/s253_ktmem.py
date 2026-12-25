"""T35 (D), the tall sign's short memory at a dip.  Vords with k or t (ckh, cth counted as k, t): is it t?  logit = page + opening + benched + place + last glyph before + own effect of the dips + sum over d = 1..6 of w_d s_(j-d) (1 + b P_d)
s = +1 for t, -1 for k, 0 for no such sign; P_d = chance of at least one dip between the two vords (0.08 a vord inside vords, from T34).  b = share of the memory lost at a dip: 0 none, -1 all.
Usage: python3 s253_ktmem.py power | real"""
import sys, math; MODEK = sys.argv[1] if len(sys.argv) > 1 else 'none'; exec(compile(open('/home/claude/scripts/s252_kt.py').read().rsplit("if __name__ ==", 1)[0], 's252', 'exec'), globals())
D_ = 6; INSIDE = .08
def table_kt(chance, wide=True):
    """one row per vord, in reading order; chance: {space id: chance of a dip}"""
    K = pickle.load(open('work/T33_inkkey_nodraw.pkl', 'rb')); P = json.load(open('work/T14_pages_scale.json')); ok = {f for f, p in P.items() if p['cw'] >= 13 and p.get('gaps')}; by = collections.defaultdict(dict); [by[(k['f'], k['line'])].__setitem__(k['i'], (i, k)) for i, k in K.items() if k['f'] in ok]; mean = float(np.mean(list(chance.values()))); R = []
    for (f, ln), d in sorted(by.items()):
        I = sorted(d); first = U(d[I[0]][1]['L']); R.append(dict(f=f, line=ln, j=0, n=len(I), u=first, p=np.nan, id=None, cut=True, prev=None)); last = d[I[0]][1]['L']
        for r, i in enumerate(I): sid, k = d[i]; p = chance.get(int(sid)); R.append(dict(f=f, line=ln, j=r + 1, n=len(I), u=U(k['R']), p=mean if p is None else p, id=int(sid), cut=(k['L'] != last or k['mark'] == 3), prev=U(k['L']), mark=k['mark'], H=k['H'])); last = k['R']
    return R
def design(R):
    n = len(R); s = np.array([{'t': 1, 'k': -1}.get(tall(r['u']), 0) for r in R], float); p = np.array([r['p'] for r in R]); start = np.zeros(n, int); q = 0
    for i, r in enumerate(R):
        if r['cut']: q = i
        start[i] = q
    use = np.array([s[i] != 0 and R[i]['j'] > 0 and i > start[i] for i in range(n)]); idx = np.where(use)[0]; cat = lambda f: [f(R[i]) for i in idx]; C = [cat(lambda r: r['f']), cat(lambda r: r['u'][0]), cat(lambda r: next(x for x in r['u'] if set(x) & set('kt')) in ('ckh', 'cth')), cat(lambda r: min(r['j'], 6)), cat(lambda r: min(r['n'] - r['j'], 3)), cat(lambda r: r['prev'][-1])]; Z = []
    for q, c in enumerate(C): m = collections.Counter(c); lev = [x for x in sorted(m, key=str) if m[x] >= (1 if q == 0 else 25)]; Z += [np.array([x == y for x in c], float) for y in (lev if q == 0 else lev[1:])]
    lag = np.array([[i - d if i - d >= start[i] else -1 for d in range(1, D_ + 1)] for i in idx]); return s, p, idx, np.array(Z).T, lag
def between(p, idx, lag, shift=0):
    """chance of at least one dip between vord j-d and vord j (spaces j-d+1 .. j)"""
    q = np.cumsum(np.r_[0, np.log1p(-np.clip(np.nan_to_num(p), 0, .98))]); P = np.zeros(lag.shape)
    for d in range(D_): P[:, d] = 1 - np.exp(q[np.minimum(idx + shift, len(p) - 1) + 1] - q[np.maximum(idx + shift - d, 0)]) * (1 - INSIDE) ** (d + 1)
    return np.where(lag >= 0, P, 0)
def logistic(Z, y, b, pen):
    for _ in range(30):
        m = 1 / (1 + np.exp(-Z @ b)); g = Z.T @ (y - m) - pen * b; H = Z.T @ (Z * (m * (1 - m))[:, None]) + np.diag(pen); s = np.linalg.solve(H, g); b = b + np.clip(s, -1, 1)
        if np.abs(s).max() < 1e-7: break
    return b
def fitb(y, Z, S, P, b=-.2, theta=None, fix=None):
    """memory weights and b by alternation"""
    k = Z.shape[1]; Q = np.c_[Z, P - P.mean(0)]; q = Q.shape[1]; pen = np.r_[np.full(k, .05), np.full(D_, 1.), np.full(D_, 1e-6)]; theta = np.zeros(q + D_) if theta is None else theta.copy(); 
    for _ in range(40):
        theta = logistic(np.c_[Q, S * (1 + b * P)], y, theta, pen); w = theta[q:]
        if fix is not None: b = fix; break
        A = np.c_[Q, S @ w, (S * P) @ w]; t2 = logistic(A, y, np.r_[theta[:q], 1., b], np.r_[pen[:q], 1e-6, 1e-6]); nb = float(np.clip(t2[-1] / t2[-2], -3, 3)) if t2[-2] > .05 else b
        if abs(nb - b) < 1e-4: b = nb; break
        b = nb
    return b, theta[-D_:], theta
def prepare(chance): R = table_kt(chance); s, p, idx, Z, lag = design(R); S = np.where(lag >= 0, s[np.maximum(lag, 0)], 0.); return R, s, p, idx, Z, lag, S
def simulate(R, s, p, idx, eta, w, b, lag, rg):
    """tall signs written anew along each line with the fitted memory; real dips drawn from their chances, plus dips inside vords; at a dip the share -b of the memory is lost"""
    n = len(s); dip = rg.random(n) < np.nan_to_num(p); ins = rg.random(n) < INSIDE; s2 = s.copy(); pos = {i: k for k, i in enumerate(idx)}; c1 = np.cumsum(np.r_[0, dip]); c2 = np.cumsum(np.r_[0, ins])
    for i in idx:
        k = pos[i]; e = eta[k]
        for d in range(D_):
            j = lag[k, d]
            if j < 0: break
            if s2[j]: cut_ = (c1[i + 1] - c1[j + 1]) + (c2[i + 1] - c2[j + 1]) > 0; e += w[d] * s2[j] * (1 + b * cut_)
        s2[i] = 1. if rg.random() < 1 / (1 + math.exp(-e)) else -1.
    return s2
if __name__ == '__main__':
    CH = pickle.load(open('work/T35/chance.pkl', 'rb')); rg = np.random.default_rng(3530); NM = {'T34': 'T34 reading (main)', 'new': 'new reading (side)', 'away': 'ink away from the space'}
    if MODEK == 'power':
        OUT = {}
        for nm in ('T34', 'new', 'away'):
            R, s, p, idx, Z, lag, S = prepare(CH[nm]); y = (s[idx] > 0).astype(float); P0 = np.zeros(lag.shape); th = logistic(np.c_[Z, S], y, np.zeros(Z.shape[1] + D_), np.r_[np.full(Z.shape[1], .05), np.full(D_, 1e-6)]); w = th[-D_:]; eta = Z @ th[:-D_]
            if nm == 'T34': print(f'{len(R)} vords, {len(idx)} with k or t and a vord before them, {len({r["f"] for r in R})} pages; memory without any dip: ' + ' '.join(f'{x:+.2f}' for x in w), flush=True)
            by = collections.defaultdict(list); [by[r['f']].append(i) for i, r in enumerate(R) if r['p'] == r['p']]
            for b in (0., -.5, -1.):
                B = []
                for _ in range(24):
                    q = p.copy(); [q.__setitem__(np.array(v), p[np.array(v)][rg.permutation(len(v))]) for v in by.values()]; mb = 1 + b * float(between(q, idx, lag)[:, 0].mean()); s2 = simulate(R, s, q, idx, eta, w / max(mb, .35), b, lag, rg); S2 = np.where(lag >= 0, s2[np.maximum(lag, 0)], 0.); B.append(fitb((s2[idx] > 0).astype(float), Z, S2, between(q, idx, lag))[0])
                OUT[f'{nm} {b}'] = [float(np.mean(B)), float(np.std(B)), float(np.median(B)), [float(x) for x in B]]; print(f'   {NM[nm]:26s} memory lost at a dip, planted {b:+.1f}: found {np.median(B):+.2f} (mean {np.mean(B):+.2f}, SD {np.std(B):.2f})', flush=True)
        json.dump(OUT, open('work/T35/kt_power.json', 'w'), indent=1)

    def loglik(y, A, th): e = A @ th; return float((y * e - np.logaddexp(0, e)).sum())
    def profile(y, Z, S, P, grid=np.arange(-2., 2.01, .1)):
        """share of the memory lost at a dip by profile likelihood: best value and the range within 1.92 of the best"""
        L = []; th = None; Q = np.c_[Z, P - P.mean(0)]
        for b in grid: _, w, th = fitb(y, Z, S, P, b=b, theta=th, fix=b); L.append(loglik(y, np.c_[Q, S * (1 + b * P)], th))
        L = np.array(L); k = int(L.argmax()); inside = grid[L >= L.max() - 1.92]; return float(grid[k]), float(inside.min()), float(inside.max()), float(L[np.argmin(abs(grid + 1))] - L[np.argmin(abs(grid))]), L
    if MODEK in ('powerL', 'dry', 'real'):
        OUT = {}
        if MODEK == 'powerL':
            R, s, p, idx, Z, lag, S = prepare(CH['T34']); y = (s[idx] > 0).astype(float); th = logistic(np.c_[Z, S], y, np.zeros(Z.shape[1] + D_), np.r_[np.full(Z.shape[1], .05), np.full(D_, 1e-6)]); w = th[-D_:]; eta = Z @ th[:-D_]; by = collections.defaultdict(list); [by[r['f']].append(i) for i, r in enumerate(R) if r['p'] == r['p']]
            for b in (0., -1.):
                V = []
                for _ in range(16): q = p.copy(); [q.__setitem__(np.array(v), p[np.array(v)][rg.permutation(len(v))]) for v in by.values()]; mb = 1 + b * float(between(q, idx, lag)[:, 0].mean()); s2 = simulate(R, s, q, idx, eta, w / mb, b, lag, rg); S2 = np.where(lag >= 0, s2[np.maximum(lag, 0)], 0.); y2 = (s2[idx] > 0).astype(float); P = between(q, idx, lag); V.append(profile(y2, Z, S2, P, np.array([-1., 0.]))[3])
                OUT[str(b)] = [float(np.mean(V)), float(np.std(V))]; print(f'   planted {b:+.0f}: log likelihood of "all lost" minus "none lost" {np.mean(V):+.2f} (SD {np.std(V):.2f}); above 0 in {np.mean(np.array(V) > 0):.0%}', flush=True)
        else:
            for nm in ('T34', 'new', 'away'):
                ch = CH[nm]
                if MODEK == 'dry': K = pickle.load(open('work/T33_inkkey_nodraw.pkl', 'rb')); by = collections.defaultdict(list); [by[K[i]['f']].append(i) for i in ch]; ch = {k: v for g in by.values() for k, v in zip(g, np.array([ch[i] for i in g])[rg.permutation(len(g))])}
                R, s, p, idx, Z, lag, S = prepare(ch); y = (s[idx] > 0).astype(float); r = profile(y, Z, S, between(p, idx, lag)); OUT[nm] = [*r[:4], r[4].tolist()]; print(f'   {NM[nm]:26s} share of the k/t memory lost at a dip: best {r[0]:+.1f} (95% {r[1]:+.1f} to {r[2]:+.1f}); "all lost" minus "none lost" {r[3]:+.2f} in log likelihood; {len(idx)} vords', flush=True)
        json.dump(OUT, open(f'work/T35/kt_{MODEK}.json', 'w'), indent=1)
