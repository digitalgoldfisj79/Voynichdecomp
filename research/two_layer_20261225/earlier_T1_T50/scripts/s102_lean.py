"""T16: does a vord LEAN (sit close to the vord after it and far from the one before, or the reverse), is that the same in both hands,
and does its role in the lexicon say which way?
Model: gap = layout (page, last glyph, first glyph, their common cells, last two glyphs of the left vord, first two of the right, glyph counts, place)
       + AFTER[left vord] + BEFORE[right vord]   for vords of two glyphs or more with at least m breaks in that role (one joint least-squares fit).
lean(w) = AFTER[w] - BEFORE[w]:  negative = leans forward (close to what follows), positive = leans back.
(S) agreement between two sets of pages: weighted covariance of the leans of the vords they share; shared SD = sqrt(covariance); null = vord identities
    permuted in one set.  STABLE if covariance > 0 at 3 null SDs and shared SD >= 0.04;  NONE if sqrt(covariance + 2 null SDs) < 0.04;  else INCONCLUSIVE.
(R) role test: weighted slope of lean on the role score, times the 10-90% range of the score = E.  Head-like vords are predicted to lean forward: E < 0.
    Exact permutation: role scores permuted among vords of the same glyph count.  ROLE PREDICTS if E <= -0.10 with permutation p <= 0.003 (the 3-SD level);
    OPPOSITE mirrored; NOT if |E| + 2 null SDs < 0.10; else INCONCLUSIVE.
    (v1 and v2 used a z against the null SD and, for the "beyond" version, took first and last glyph out together: with nothing role-like planted that gave
     false readings in 3 of 40 and then about 5% of draws.  v3 uses the permutation p and takes one glyph partition out at a time, exactly.)
(N) plain-glyph baseline: leave-one-out prediction of lean from each naive partition (first 1, first 2, last 1, last 2, last 3 glyphs) against role;
    and the role test again among vords that share the first glyph, and among vords that share the last glyph (BEYOND = ROLE PREDICTS in both).
(S2) is there any lean at all: the weighted spread of leans across vords against the same with residuals shuffled inside each page (200 shuffles).
     PRESENT if z >= 3 and the excess SD >= 0.04.
Modes: phase1 dev|heldout OUT (page-shuffled residuals with planted leans only);  power OUT (the same on all pages);  real OUT"""
import sys, csv, json, pickle, math, collections, re
import numpy as np
_a = sys.argv; sys.argv = ['s97', 'none', '/dev/null']; exec(open('scripts/s97_join_test.py').read().split("\nres = {}\n")[0]); sys.argv = _a; MODE = _a[1]; OUT = _a[-1]; SUB = _a[2] if MODE == 'phase1' else None
ROLE = pickle.load(open('work/T16_roles.pkl', 'rb'))
def dumx(vals, minn):
    c = collections.Counter(v for v in vals if v is not None); lv = sorted((v for v, n in c.items() if n >= minn), key=str); ix = {v: j for j, v in enumerate(lv)}; M = np.zeros((len(vals), len(lv)))
    for r, v in enumerate(vals):
        j = ix.get(v)
        if j is not None: M[r, j] = 1
    return M, lv
class Fit:
    def __init__(s, R, m=15, col='raw'):
        s.R = R; s.y = np.minimum(np.array([x[col] for x in R], float), CAP)
        bl = [dumx([x['f'] for x in R], 1), dumx([x['lg'] for x in R], 30), dumx([x['fg'] for x in R], 30), dumx([(x['lg'], x['fg']) for x in R], 60), dumx([x['l2'] if x['nL'] >= 2 else None for x in R], 30),
              dumx([x['r2'] if x['nR'] >= 2 else None for x in R], 30), dumx([min(x['nL'], 7) for x in R], 1), dumx([min(x['nR'], 7) for x in R], 1), dumx([place(x) for x in R], 1)]
        X0 = np.column_stack([b[0] for b in bl]); LT = dumx([x['L'] if x['nL'] >= 2 else None for x in R], m); RT = dumx([x['R'] if x['nR'] >= 2 else None for x in R], m); X = np.column_stack([X0, LT[0], RT[0]]); p0 = X0.shape[1]
        s.iL = {w: p0 + j for j, w in enumerate(LT[1])}; s.iR = {w: p0 + len(LT[1]) + j for j, w in enumerate(RT[1])}; U, S, Vt = np.linalg.svd(X, full_matrices=False); k = S > S[0] * 1e-9; G = Vt[k].T / S[k]; s.P = G @ U[:, k].T; s.vf = (G ** 2).sum(1); s.rank = int(k.sum()); s.X = X
        U0, S0, _ = np.linalg.svd(X0, full_matrices=False); s.U0 = U0[:, S0 > S0[0] * 1e-9]; s.types = sorted(set(s.iL) & set(s.iR)); s.nL = collections.Counter(x['L'] for x in R); s.nR = collections.Counter(x['R'] for x in R)
        pg = collections.defaultdict(list); [pg[x['f']].append(j) for j, x in enumerate(R)]; s.pg = [np.array(v) for v in pg.values()]; s.Lw = [x['L'] for x in R]; s.Rw = [x['R'] for x in R]
    def leans(s, y=None):
        y = s.y if y is None else y; b = s.P @ y; e = y - s.X @ b; s2 = float(e @ e) / (len(y) - s.rank)
        return {w: (float(b[s.iL[w]]), float(b[s.iR[w]]), s2 * float(s.vf[s.iL[w]]), s2 * float(s.vf[s.iR[w]])) for w in s.types}
    def synth(s, rng, a=None, b=None):
        """layout part kept, residuals shuffled inside each page, then AFTER / BEFORE effects planted"""
        f0 = s.U0 @ (s.U0.T @ s.y); e = s.y - f0; e2 = e.copy()
        for ix in s.pg: e2[ix] = e[rng.permutation(ix)]
        y = f0 + e2
        if a is not None: y = y + np.array([a.get(w, 0.0) for w in s.Lw]) + np.array([b.get(w, 0.0) for w in s.Rw])
        return y
LEAN = lambda t: t[0] - t[1]; AFT = lambda t: t[0]; BEF = lambda t: t[1]
def agree(A, B, f=LEAN, g=None, nperm=2000, seed=0):
    g = g or f; ws = sorted(set(A) & set(B))
    if len(ws) < 8: return dict(vords=len(ws), reading='TOO FEW')
    x = np.array([f(A[w]) for w in ws]); y = np.array([g(B[w]) for w in ws]); wt = 1 / np.array([A[w][2] + A[w][3] + B[w][2] + B[w][3] for w in ws]); wt /= wt.sum()
    cov = lambda u, v: float((wt * (u - (wt * u).sum()) * (v - (wt * v).sum())).sum()); c = cov(x, y); rng = np.random.default_rng(seed); nul = np.array([cov(x, y[rng.permutation(len(y))]) for _ in range(nperm)]); sd = float(nul.std())
    rho = c / math.sqrt(cov(x, x) * cov(y, y)); z = (c - float(nul.mean())) / sd; sh = math.copysign(math.sqrt(abs(c)), c); up = math.sqrt(max(0.0, c + 2 * sd))
    read = 'STABLE' if z >= 3 and sh >= 0.04 else 'OPPOSITE' if z <= -3 and sh <= -0.04 else 'NONE' if up < 0.04 else 'INCONCLUSIVE'
    return dict(vords=len(ws), rho=round(rho, 3), shared_sd=round(sh, 4), z=round(z, 1), upper_shared_sd=round(up, 4), reading=read)
def wq(x, w, q): o = np.argsort(x); cw = np.cumsum(w[o]) / w.sum(); return float(x[o][np.searchsorted(cw, q)])
def roletest(Lz, F, key='role', comp=LEAN, within=None, nperm=2000, seed=0):
    """v3: exact permutation.  Role scores are permuted among vords of the same glyph count (or, with within='first_1' / 'last_1', among vords that share
    that glyph, after that glyph's group means are taken out of both lean and role).  Decision on the permutation p (two-sided, <= 0.003), not on a z."""
    ws = sorted(Lz); n = len(ws); y = np.array([comp(Lz[w]) for w in ws]); x = np.array([ROLE[w][key] for w in ws]); wt = 1 / np.array([Lz[w][2] + Lz[w][3] for w in ws]); wt /= wt.sum(); cnt = np.array([F.nL[w] + F.nR[w] for w in ws], float)
    idr = wq(x, cnt, .9) - wq(x, cnt, .1); key_ = [ROLE[w][within] if within else min(ROLE[w]['n'], 6) for w in ws]; D = np.column_stack([np.ones(n)] + (list(dumx(key_, 1)[0].T) if within else [])); W = wt[:, None]
    proj = lambda u: u - D @ np.linalg.lstsq(D.T @ (W * D), D.T @ (wt * u), rcond=None)[0]; yr = proj(y)
    def eff(xv): xr = proj(xv); d = float((wt * xr * xr).sum()); return float((wt * xr * yr).sum()) / d * idr if d > 1e-12 else 0.0
    E = eff(x); st = collections.defaultdict(list); [st[k].append(j) for j, k in enumerate(key_)]; st = [np.array(i) for i in st.values() if len(i) > 1]; rng = np.random.default_rng(seed); nul = []
    for _ in range(nperm):
        xp = x.copy()
        for ix in st: xp[ix] = x[rng.permutation(ix)]
        nul.append(eff(xp))
    nul = np.array(nul); sd = float(nul.std()); mu = float(nul.mean()); pv = (1 + int((np.abs(nul - mu) >= abs(E - mu)).sum())) / (1 + nperm)
    read = 'ROLE PREDICTS' if E <= -0.10 and pv <= 0.003 else 'OPPOSITE' if E >= 0.10 and pv <= 0.003 else 'NOT' if abs(E) + 2 * sd < 0.10 else 'INCONCLUSIVE'
    return dict(vords=n, E=round(E, 4), null_sd=round(sd, 4), p=round(pv, 4), role_range=round(idr, 2), free_to_move=int(sum(len(i) for i in st)), reading=read)
def cv(Lz, comp=LEAN):
    """leave-one-out share of the (weighted) spread of lean predicted by each naive partition and by role"""
    ws = sorted(Lz); y = np.array([comp(Lz[w]) for w in ws]); wt = 1 / np.array([Lz[w][2] + Lz[w][3] for w in ws]); n = len(ws); tot = (wt * y).sum(); W = wt.sum(); g0 = (tot - wt * y) / (W - wt); sst = float((wt * (y - g0) ** 2).sum()); out = {}
    for part in ('first_1', 'first_2', 'last_1', 'last_2', 'last_3', 'n'):
        grp = collections.defaultdict(list); [grp[ROLE[w][part]].append(j) for j, w in enumerate(ws)]; pred = g0.copy()
        for ix in grp.values():
            ix = np.array(ix)
            if len(ix) > 1: sw, sy = wt[ix].sum(), (wt[ix] * y[ix]).sum(); pred[ix] = (sy - wt[ix] * y[ix]) / (sw - wt[ix])
        out[part] = round(1 - float((wt * (y - pred) ** 2).sum()) / sst, 3)
    for key in ('role', 'role_v1', 'role_v2'):
        x = np.array([ROLE[w][key] for w in ws]); pred = np.empty(n)
        for j in range(n):
            m = np.ones(n, bool); m[j] = False; w_, x_, y_ = wt[m], x[m], y[m]; mx, my = (w_ * x_).sum() / w_.sum(), (w_ * y_).sum() / w_.sum(); b = (w_ * (x_ - mx) * (y_ - my)).sum() / (w_ * (x_ - mx) ** 2).sum(); pred[j] = my + b * (x[j] - mx)
        out[key] = round(1 - float((wt * (y - pred) ** 2).sum()) / sst, 3)
    return out
def true_sd(Lz, comp=LEAN):
    ws = sorted(Lz); y = np.array([comp(Lz[w]) for w in ws]); v = np.array([Lz[w][2] + Lz[w][3] for w in ws]); wt = 1 / v; wt /= wt.sum(); m = (wt * y).sum(); return round(math.sqrt(max(0.0, float((wt * (y - m) ** 2).sum()) - float((wt * v).sum()))), 4)
res = {}
if MODE == 'phase1':
    PGS = DEV if SUB == 'dev' else HELD; R = [x for x in ALL if x['f'] in PGS]; F2, F3, FA = Fit([x for x in R if x['H'] == '2']), Fit([x for x in R if x['H'] == '3']), Fit(R); rng = np.random.default_rng(101 if SUB == 'dev' else 202)
    tys = sorted({x['L'] for x in ALL} | {x['R'] for x in ALL}); ra = np.array([ROLE[w]['role'] for w in FA.types]); cnt = np.array([FA.nL[w] + FA.nR[w] for w in FA.types], float); idr = wq(ra, cnt, .9) - wq(ra, cnt, .1); rbar = float((ra * cnt).sum() / cnt.sum())
    res['setup'] = dict(pages=len(PGS), breaks=len(R), vords_hand2=len(F2.types), vords_hand3=len(F3.types), shared=len(set(F2.types) & set(F3.types)), vords_pooled=len(FA.types), role_range=round(idr, 2)); print(res['setup'])
    def trial(a, b, n, tag):
        rd = collections.Counter(); rr = collections.Counter(); rb = collections.Counter(); sh, Es, nb = [], [], 0
        for _ in range(n):
            pa, pb = a() if callable(a) else (a, b)
            s_ = agree(F2.leans(F2.synth(rng, pa, pb)), F3.leans(F3.synth(rng, pa, pb)), nperm=500, seed=int(rng.integers(1e9))); Lz = FA.leans(FA.synth(rng, pa, pb)); r_ = roletest(Lz, FA, nperm=1000, seed=int(rng.integers(1e9))); b1 = roletest(Lz, FA, within='first_1', nperm=1000, seed=int(rng.integers(1e9))); b2 = roletest(Lz, FA, within='last_1', nperm=1000, seed=int(rng.integers(1e9))); b_ = dict(reading='BEYOND BOTH' if b1['reading'] == b2['reading'] == 'ROLE PREDICTS' else 'ROLE PREDICTS in one' if 'ROLE PREDICTS' in (b1['reading'], b2['reading']) else 'OPPOSITE in one' if 'OPPOSITE' in (b1['reading'], b2['reading']) else 'neither'); c_ = cv(Lz)
            rd[s_['reading']] += 1; rr[r_['reading']] += 1; rb[b_['reading']] += 1; sh.append(s_['shared_sd']); Es.append(r_['E']); nb += max(c_[k] for k in ('first_1', 'first_2', 'last_1', 'last_2', 'last_3')) >= c_['role']
        res[tag] = dict(stability=dict(rd), mean_shared_sd=round(float(np.mean(sh)), 3), role=dict(rr), mean_E=round(float(np.mean(Es)), 3), beyond=dict(rb), naive_at_least_as_good=round(nb / n, 2)); print(tag, res[tag])
    trial(None, None, 100, 'K0 nothing planted')
    def rnd(s_): 
        def f(): lam = {w: rng.normal(0, s_) for w in tys}; return {w: v / 2 for w, v in lam.items()}, {w: -v / 2 for w, v in lam.items()}
        return f
    for s_ in ((0.03, 0.05, 0.08) if SUB == 'dev' else (0.04, 0.07)): trial(rnd(s_), None, 40, f'K1 random leans, SD {s_}')
    def tight(): t = {w: rng.normal(0, 0.08) for w in tys}; return t, dict(t)
    trial(tight, None, 40, 'K3 tightness on both sides, SD 0.08 (not a lean)')
    def byrole(E):
        def f(): lam = {w: -E * (ROLE[w]['role'] - rbar) / idr + rng.normal(0, 0.03) for w in tys}; return {w: v / 2 for w, v in lam.items()}, {w: -v / 2 for w, v in lam.items()}
        return f
    for E in ((0.10, 0.15, 0.20) if SUB == 'dev' else (0.12, 0.18)): trial(byrole(E), None, 40, f'K1r lean set by role, E -{E}')
    def naive():
        u = collections.defaultdict(lambda: rng.normal(0, 0.08)); lam = {w: u[ROLE[w]['first_1']] + rng.normal(0, 0.03) for w in tys}; return {w: v / 2 for w, v in lam.items()}, {w: -v / 2 for w, v in lam.items()}
    trial(naive, None, 40, 'K2 lean set by the first glyph only')
def wvar(Lz, comp=LEAN):
    ws = sorted(Lz); y = np.array([comp(Lz[w]) for w in ws]); wt = 1 / np.array([Lz[w][2] + Lz[w][3] for w in ws]); wt /= wt.sum(); return float((wt * (y - (wt * y).sum()) ** 2).sum())
def wcorr(Lz):
    ws = sorted(Lz); a = np.array([Lz[w][0] for w in ws]); b = np.array([Lz[w][1] for w in ws]); wt = 1 / np.array([Lz[w][2] + Lz[w][3] for w in ws]); wt /= wt.sum(); c = lambda u, v: float((wt * (u - (wt * u).sum()) * (v - (wt * v).sum())).sum()); return c(a, b) / math.sqrt(c(a, a) * c(b, b))
def present(F, Lz, rng, n=200):
    """(S2) is the spread of leans across vords larger than with residuals shuffled inside each page?  PRESENT if z >= 3 and the excess SD >= 0.04."""
    nul = [F.leans(F.synth(rng)) for _ in range(n)]; out = {}
    for nm, comp in (('lean', LEAN), ('after', AFT), ('before', BEF)):
        v = wvar(Lz, comp); v0 = np.array([wvar(z, comp) for z in nul]); ex = math.sqrt(max(0.0, v - float(v0.mean()))); z = (v - float(v0.mean())) / float(v0.std()); out[nm] = dict(excess_sd=round(ex, 4), z=round(z, 1), reading='PRESENT' if z >= 3 and ex >= 0.04 else 'NOT SHOWN')
    c0 = np.array([wcorr(z) for z in nul]); out['after against before, same vord'] = dict(corr=round(wcorr(Lz), 3), shuffled_mean=round(float(c0.mean()), 3), shuffled_sd=round(float(c0.std()), 3), z=round((wcorr(Lz) - float(c0.mean())) / float(c0.std()), 1)); return out
def box_rows(pred):
    D_ = 'ext3/voynichstats_spaces/'; G = json.load(open(D_ + 'space-gaps.json')); BX = json.load(open(D_ + 'voynichese-boxes.json'))['folios']; SL = json.load(open('ext/Voynichdecomp/voynich_transcriptions_slim.json'))['pages']; hdr = pickle.load(open('work/s76_breaks.pkl', 'rb'))['hdr']
    UNIT = re.compile(r'c[ktpf]h|ch|sh|[a-z]'); un = lambda w: UNIT.findall(w); ok = lambda w: bool(re.fullmatch(r'[a-z]+', w or '')); rows = []
    for f, pg in G['folios'].items():
        h = hdr.get(f, {})
        if not pred(h): continue
        bx = BX[f]['boxes']; per = [b[2] / len(b[5]) for b in bx if ok(b[5]) and len(b[5]) >= 3 and b[4] > 0]
        if not per: continue
        cw = float(np.median(per)); ng = collections.Counter(bx[g[0]][4] for g in pg['gaps']); seen = collections.Counter()
        for g in pg['gaps']:
            a, b = bx[g[0]], bx[g[1]]
            if a[4] != b[4] or a[4] <= 0 or not (ok(a[5]) and ok(b[5])) or 'P' not in ((SL.get(f, {}).get(str(a[4])) or {}).get('u') or ''): continue
            seen[a[4]] += 1; A, B = un(a[5]), un(b[5]); rows.append(dict(f=f, line=a[4], i=seen[a[4]], n=ng[a[4]], L=a[5], R=b[5], lg=A[-1], fg=B[0], nL=len(A), nR=len(B), l2=''.join(A[-2:]), r2=''.join(B[:2]), mark=g[9], H=h.get('$H'), raw=(b[0] - a[0] - a[2]) / cw))
    return rows
if MODE == 'power':
    F2, F3, FA = Fit([x for x in ALL if x['H'] == '2']), Fit([x for x in ALL if x['H'] == '3']), Fit(ALL, m=20); rng = np.random.default_rng(303); tys = sorted({x['L'] for x in ALL} | {x['R'] for x in ALL})
    ra = np.array([ROLE[w]['role'] for w in FA.types]); cnt = np.array([FA.nL[w] + FA.nR[w] for w in FA.types], float); idr = wq(ra, cnt, .9) - wq(ra, cnt, .1); rbar = float((ra * cnt).sum() / cnt.sum())
    res['setup'] = dict(breaks=len(ALL), vords_hand2=len(F2.types), vords_hand3=len(F3.types), shared=len(set(F2.types) & set(F3.types)), vords_pooled=len(FA.types), role_range=round(idr, 2)); print(res['setup'])
    v0 = np.array([wvar(FA.leans(FA.synth(rng))) for _ in range(200)]); m0, s0 = float(v0.mean()), float(v0.std())
    def trial(gen, n, tag):
        rd = collections.Counter(); rr = collections.Counter(); bb = 0; pres = 0; sh, Es, ex = [], [], []
        for _ in range(n):
            pa, pb = gen() if gen else (None, None); s_ = agree(F2.leans(F2.synth(rng, pa, pb)), F3.leans(F3.synth(rng, pa, pb)), nperm=500, seed=int(rng.integers(1e9))); Lz = FA.leans(FA.synth(rng, pa, pb)); r_ = roletest(Lz, FA, nperm=1000, seed=int(rng.integers(1e9)))
            v = wvar(Lz); e_ = math.sqrt(max(0.0, v - m0)); pres += (v - m0) / s0 >= 3 and e_ >= 0.04; ex.append(e_); rd[s_['reading']] += 1; rr[r_['reading']] += 1; sh.append(s_['shared_sd']); Es.append(r_['E'])
            if r_['reading'] == 'ROLE PREDICTS': bb += roletest(Lz, FA, within='first_1', nperm=1000, seed=1)['reading'] == 'ROLE PREDICTS' and roletest(Lz, FA, within='last_1', nperm=1000, seed=2)['reading'] == 'ROLE PREDICTS'
        res[tag] = dict(across_hands=dict(rd), mean_shared_sd=round(float(np.mean(sh)), 3), present=round(pres / n, 2), mean_excess_sd=round(float(np.mean(ex)), 3), role=dict(rr), mean_E=round(float(np.mean(Es)), 3), beyond_both=round(bb / n, 2)); print(tag, res[tag])
    def rnd(s_):
        def f(): lam = {w: rng.normal(0, s_) for w in tys}; return {w: v / 2 for w, v in lam.items()}, {w: -v / 2 for w, v in lam.items()}
        return f
    def tight(): t = {w: rng.normal(0, 0.08) for w in tys}; return t, dict(t)
    def byrole(E):
        def f(): lam = {w: -E * (ROLE[w]['role'] - rbar) / idr + rng.normal(0, 0.03) for w in tys}; return {w: v / 2 for w, v in lam.items()}, {w: -v / 2 for w, v in lam.items()}
        return f
    trial(None, 100, 'nothing planted')
    for s_ in (0.03, 0.04, 0.05, 0.06, 0.08): trial(rnd(s_), 40, f'random leans, SD {s_}')
    trial(tight, 40, 'tightness on both sides, SD 0.08')
    for E in (0.075, 0.10, 0.125, 0.15, 0.20): trial(byrole(E), 40, f'lean set by role, E -{E}')
if MODE == 'real':
    rng = np.random.default_rng(404); F2, F3, FA = Fit([x for x in ALL if x['H'] == '2']), Fit([x for x in ALL if x['H'] == '3']), Fit(ALL, m=20); L2, L3, LA = F2.leans(), F3.leans(), FA.leans()
    res['setup'] = dict(breaks=len(ALL), vords_hand2=len(L2), vords_hand3=len(L3), shared=len(set(L2) & set(L3)), vords_pooled=len(LA)); print(res['setup'])
    S1 = res['S1 across hands'] = {nm: agree(L2, L3, f, g, nperm=5000, seed=5) for nm, f, g in (('lean', LEAN, None), ('gap after the vord', AFT, None), ('gap before the vord', BEF, None), ('after in hand 2 against before in hand 3', AFT, BEF), ('before in hand 2 against after in hand 3', BEF, AFT))}
    for k, v in S1.items(): print('S1', k, v)
    S2 = res['S2 spread of leans against page-shuffled residuals'] = present(FA, LA, rng); print('S2', S2); res['S2 by hand'] = {'hand 2': present(F2, L2, rng), 'hand 3': present(F3, L3, rng)}; print('S2 by hand', {h: v['lean'] for h, v in res['S2 by hand'].items()})
    Rr = res['R role test'] = {}
    for nm, kw in (('lean, primary role', {}), ('gap after (predicted E < 0)', dict(comp=AFT)), ('gap before (predicted E > 0)', dict(comp=BEF)), ('lean, variant 1 (remainder two glyphs or more)', dict(key='role_v1')), ('lean, variant 2 (remainder is a vord)', dict(key='role_v2')),
                   ('lean, among vords sharing the first glyph', dict(within='first_1')), ('lean, among vords sharing the last glyph', dict(within='last_1'))):
        Rr[nm] = roletest(LA, FA, nperm=5000, seed=6, **kw); print('R', nm, Rr[nm])
    Rr['hand 2 alone'] = roletest(L2, F2, nperm=5000, seed=7); Rr['hand 3 alone'] = roletest(L3, F3, nperm=5000, seed=8); print('R hand 2', Rr['hand 2 alone']); print('R hand 3', Rr['hand 3 alone'])
    res['N leave-one-out share of the spread of lean predicted'] = cv(LA); print('N', res['N leave-one-out share of the spread of lean predicted']); res['N same for gap after'] = cv(LA, AFT); res['N same for gap before'] = cv(LA, BEF); print('N after', res['N same for gap after']); print('N before', res['N same for gap before'])
    # bounds
    C = [x for x in ALL if x['mark'] == 1]; C2, C3, CA = Fit([x for x in C if x['H'] == '2']), Fit([x for x in C if x['H'] == '3']), Fit(C, m=20); LC = CA.leans()
    res['bound: certain-marked breaks only'] = dict(across_hands=agree(C2.leans(), C3.leans(), nperm=5000, seed=9), present=present(CA, LC, rng)['lean'], role=roletest(LC, CA, nperm=5000, seed=10)); print('certain only', res['bound: certain-marked breaks only'])
    FB = Fit(ALL, m=20, col='box_page'); LB = FB.leans(); res['bound: box widths on the same pages'] = dict(ink_against_box=agree(LA, LB, nperm=5000, seed=11), role=roletest(LB, FB, nperm=5000, seed=12)); print('box, same pages', res['bound: box widths on the same pages'])
    RA = box_rows(lambda h: h.get('$L') == 'A' and h.get('$H') == '1'); F1 = Fit(RA); L1 = F1.leans()
    res['bound: language A, hand 1, box widths'] = dict(breaks=len(RA), pages=len({x['f'] for x in RA}), vords=len(L1), shared_with_B=len(set(L1) & set(LA)), against_B_ink=agree(LA, L1, nperm=5000, seed=13), present=present(F1, L1, rng)['lean'], role=roletest(L1, F1, nperm=5000, seed=14) if len(L1) >= 12 else None); print('language A', res['bound: language A, hand 1, box widths'])
    res['excess SD check (pooled; observed spread minus model sampling variance)'] = dict(lean=true_sd(LA), after=true_sd(LA, AFT), before=true_sd(LA, BEF))
    import os; os.makedirs('out/roles', exist_ok=True)
    with open('out/roles/T16_vord_leans.csv', 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['vord', 'breaks as left vord', 'gap after it', 'SE', 'breaks as right vord', 'gap before it', 'SE', 'lean (after minus before)', 'SE', 'role score', 'role variant 1', 'role variant 2', 'lean in hand 2', 'lean in hand 3', 'lean in language A (box widths)'])
        for wd in sorted(LA, key=lambda k: LEAN(LA[k])):
            t = LA[wd]; f = lambda Lz: round(LEAN(Lz[wd]), 3) if wd in Lz else ''; w.writerow([wd, FA.nL[wd], round(t[0], 3), round(math.sqrt(t[2]), 3), FA.nR[wd], round(t[1], 3), round(math.sqrt(t[3]), 3), round(t[0] - t[1], 3), round(math.sqrt(t[2] + t[3]), 3), round(ROLE[wd]['role'], 2), round(ROLE[wd]['role_v1'], 2), round(ROLE[wd]['role_v2'], 2), f(L2), f(L3), f(L1)])
    o = sorted(LA, key=lambda k: LEAN(LA[k])); fm = lambda k: [k, round(LEAN(LA[k]), 3), round(math.sqrt(LA[k][2] + LA[k][3]), 3), round(ROLE[k]['role'], 1)]; res['most forward-leaning'] = [fm(k) for k in o[:8]]; res['most backward-leaning'] = [fm(k) for k in o[-8:]]; print('forward', res['most forward-leaning']); print('backward', res['most backward-leaning'])
json.dump(res, open(OUT, 'w'), indent=1)
