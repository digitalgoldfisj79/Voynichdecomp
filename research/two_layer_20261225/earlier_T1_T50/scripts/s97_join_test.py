"""T15: are the narrow breaks the ones whose two vords also occur joined as one vord elsewhere?
Outcome: ink gap (E4 of T14) in page letter widths, capped at 2.5; "tight" = under the hand's own tenth percentile of plain-marked breaks.
Label J and covariates from s96 (work/T15_labels.pkl).  Each coefficient is the J effect after projecting out the controls (Frisch-Waugh);
SEs are cluster-robust, two-way by page and by pair of vords.
  step A  layout controls: page, last glyph, first glyph, their common cells, glyph counts of both vords, place in line
  step B  A + frequencies of both vords and of the pair (log, squared); J and the reversed-order label Jrev together
  step C  B's controls + the identity of the left vord and of the right vord (types with 20 breaks or more): the same vords with other partners
Reading of a step: MARKED if (b <= -0.10 and b <= -3 SE) or (tight share up by 0.10 or more at 3 SE); WIDER mirrored;
NOT MARKED if |b| + 2 SE < 0.10 and |tight effect| + 2 SE < 0.10; otherwise INCONCLUSIVE.
(v1 had 0.05 for the tight share: on known answers a uniform shift of 0.05 letter widths, under one pixel, then read MARKED in 87% of draws; v2 uses 0.10.
 v3: b and the tight effect are read as the EXCESS over surrogate labels, which share the real label's relation to glyph counts, glyphs and vord and pair
 frequencies and are random otherwise (drawn once per pair of vords).  With nothing planted such labels gave b = -0.026 in step A on the development pages.)
Modes: phase1 dev|heldout OUT  (surrogate labels and planted effects only: the real J never meets a width);  machinery OUT;  real OUT;  power OUT"""
import sys, csv, json, pickle, math, collections
import numpy as np
MODE = sys.argv[1]; OUT = sys.argv[-1]; SUB = sys.argv[2] if MODE == 'phase1' else None; CAP = 2.5
K = pickle.load(open('work/T14_key.pkl', 'rb')); LAB = pickle.load(open('work/T15_labels.pkl', 'rb')); PG = json.load(open('work/T14_pages_scale.json')); FIVE = ['f79v', 'f81r', 'f82v', 'f106r', 'f107v']
usable = [f for f, p in PG.items() if p['cw'] >= 13 and p.get('gaps')]; rest = [f for f in usable if f not in FIVE]; DEV = set(FIVE) | set(rest[0::2]); HELD = set(rest[1::2])
ALL = []
for r in csv.DictReader(open('work/T14_ink_v2.csv')):
    i = int(r['id']); k = K[i]
    if k['f'] not in usable or r['E4_gap'] == 'nan': continue
    ALL.append(dict(id=i, **k, **LAB[i], raw=float(r['E4_gap']) / PG[k['f']]['cw'], J2=int(LAB[i]['joined'] >= 2)))
P10 = {h: float(np.quantile([x['raw'] for x in ALL if x['H'] == h and x['mark'] == 1], .10)) for h in ('2', '3')}
def dum(vals, minn):
    c = collections.Counter(vals); lv = [v for v, n in c.items() if n >= minn]; ix = {v: j for j, v in enumerate(lv)}; M = np.zeros((len(vals), len(lv)))
    for r, v in enumerate(vals):
        j = ix.get(v)
        if j is not None: M[r, j] = 1
    return M
def basis(C): U, S, _ = np.linalg.svd(C, full_matrices=False); return U[:, S > S[0] * 1e-9]
place = lambda x: 'first' if x['i'] == 1 else 'last' if x['n'] - x['i'] == 0 else 'last but one' if x['n'] - x['i'] == 1 else 'mid'
class Data:
    def __init__(s, R, steps=('A', 'B', 'C')):
        s.R = R; n = len(R); s.raw = np.array([x['raw'] for x in R]); s.y = np.minimum(s.raw, CAP); s.p10 = np.array([P10[x['H']] for x in R]); s.t = (s.raw < s.p10).astype(float)
        lay = [dum([x['f'] for x in R], 1), dum([x['lg'] for x in R], 30), dum([x['fg'] for x in R], 30), dum([(x['lg'], x['fg']) for x in R], 60), dum([min(x['nL'], 7) for x in R], 1), dum([min(x['nR'], 7) for x in R], 1), dum([place(x) for x in R], 1)]
        lf = np.array([[math.log2(1 + x['fL']), math.log2(1 + x['fR']), math.log2(1 + x['fP'])] for x in R]); frq = [lf, lf ** 2]
        s.U = {}
        if 'A' in steps: s.U['A'] = basis(np.column_stack(lay))
        if 'B' in steps: s.U['B'] = basis(np.column_stack(lay + frq))
        if 'C' in steps: s.U['C'] = basis(np.column_stack(lay + frq + [dum([x['L'] for x in R], 20), dum([x['R'] for x in R], 20)]))
        if 'G' in steps: s.U['G'] = basis(np.column_stack(lay + frq + [dum([x['L'] for x in R], 20), dum([x['R'] for x in R], 20), dum([x['l2'] for x in R], 30), dum([x['r2'] for x in R], 30)]))
        ind = lambda keys: np.unique(np.array([hash(k) for k in keys]), return_inverse=True)[1]
        s.cl = [ind([x['f'] for x in R]), ind([(x['L'], x['R']) for x in R]), ind([(x['f'], x['L'], x['R']) for x in R])]
        s.J = np.array([x['J'] for x in R], float); s.Jrev = np.array([x['Jrev'] for x in R], float)
    def res(s, st, v): U = s.U[st]; return v - U @ (U.T @ v)
    def est(s, yr, Z):
        br = np.linalg.inv(Z.T @ Z); b = br @ (Z.T @ yr); sc = Z * (yr - Z @ b)[:, None]; V = np.zeros((Z.shape[1],) * 2)
        for c, sg in zip(s.cl, (1, 1, -1)):
            G = c.max() + 1; S = np.zeros((G, Z.shape[1])); np.add.at(S, c, sc); V += sg * (S.T @ S) * G / (G - 1)
        return b, br @ V @ br
    def step(s, st, J, y=None, t=None):
        y = s.y if y is None else y; t = s.t if t is None else t; Z = s.res(st, J)[:, None]; b, V = s.est(s.res(st, y), Z); g, Vg = s.est(s.res(st, t), Z)
        return dict(b=float(b[0]), se=float(math.sqrt(max(V[0, 0], 1e-12))), g=float(g[0]), se_g=float(math.sqrt(max(Vg[0, 0], 1e-12))))
    def stepB(s, J, Jrev, y=None):
        y = s.y if y is None else y; Z = np.column_stack([s.res('B', J), s.res('B', Jrev)]); b, V = s.est(s.res('B', y), Z)
        return dict(b=float(b[0]), se=float(math.sqrt(V[0, 0])), b_rev=float(b[1]), se_rev=float(math.sqrt(V[1, 1])), diff=float(b[0] - b[1]), se_diff=float(math.sqrt(max(V[0, 0] + V[1, 1] - 2 * V[0, 1], 1e-12))))
def reading(r, off=(0.0, 0.0)):
    b, sb, g, sg = r['b'] - off[0], r['se'], r['g'] - off[1], r['se_g']
    if (b <= -0.10 and b <= -3 * sb) or (g >= 0.10 and g >= 3 * sg): return 'MARKED'
    if (b >= 0.10 and b >= 3 * sb) or (g <= -0.10 and g <= -3 * sg): return 'WIDER'
    return 'NOT MARKED' if abs(b) + 2 * sb < 0.10 and abs(g) + 2 * sg < 0.10 else 'INCONCLUSIVE'
rd = lambda r: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
# ---- surrogate labels: same relation to glyph counts, glyphs and frequencies as the real label, random otherwise, drawn once per pair of vords
def propensity(key):
    from sklearn.linear_model import LogisticRegression
    pt = {}
    for x in ALL: pt.setdefault((x['L'], x['R']), x)
    keys = list(pt); P = [pt[k] for k in keys]; cont = np.array([[math.log2(1 + x['fL']), math.log2(1 + x['fR']), math.log2(1 + x['fP'])] for x in P]); cont = (cont - cont.mean(0)) / cont.std(0)
    Xp = np.column_stack([cont, cont ** 2, dum([min(x['nL'], 7) for x in P], 1), dum([min(x['nR'], 7) for x in P], 1), dum([x['lg'] for x in P], 30), dum([x['fg'] for x in P], 30)]); yv = np.array([x[key] for x in P])
    p = LogisticRegression(max_iter=3000, C=1.0).fit(Xp, yv).predict_proba(Xp)[:, 1]; o = np.argsort(p); rk = np.empty(len(p)); rk[o] = np.arange(len(p)); auc = (rk[yv == 1].sum() - yv.sum() * (yv.sum() - 1) / 2) / (yv.sum() * (len(yv) - yv.sum()))
    return dict(zip(keys, p)), float(auc), float(yv.mean()), float(p.mean())
def draw(D, prop, rng):
    keys = sorted({(x['L'], x['R']) for x in D.R}); u = dict(zip(keys, rng.random(len(keys)))); return np.array([float(u[(x['L'], x['R'])] < prop[(x['L'], x['R'])]) for x in D.R])
res = {}
if MODE == 'phase1':
    R = [x for x in ALL if x['f'] in (DEV if SUB == 'dev' else HELD)]; D = Data(R, ('A', 'B', 'C')); rng = np.random.default_rng(51 if SUB == 'dev' else 77); pj, auc, prev, pm = propensity('J'); pr, aucr, prevr, _ = propensity('Jrev')
    res['setup'] = dict(pages=len({x['f'] for x in R}), breaks=len(R), capped_share=round(float((D.raw > CAP).mean()), 4), p10=P10, propensity_auc_J=round(auc, 3), pair_types_J=round(prev, 4), auc_rev=round(aucr, 3), real_J_share_here=round(float(D.J.mean()), 4)); print(res['setup'])
    # K0: no effect planted
    K0 = []
    for _ in range(200):
        Js = draw(D, pj, rng); K0.append((D.step('A', Js), D.stepB(Js, draw(D, pr, rng)), D.step('C', Js), Js.mean()))
    mean = lambda f: float(np.mean([f(k) for k in K0])); sd = lambda f: float(np.std([f(k) for k in K0])); offA = (mean(lambda k: k[0]['b']), mean(lambda k: k[0]['g'])); offC = (mean(lambda k: k[2]['b']), mean(lambda k: k[2]['g'])); offD = mean(lambda k: k[1]['diff'])
    res['K0 nothing planted (200 draws)'] = dict(surrogate_share=round(mean(lambda k: k[3]), 4), offsets=dict(b_A=round(offA[0], 4), tight_A=round(offA[1], 4), b_B=round(mean(lambda k: k[1]['b']), 4), b_C=round(offC[0], 4), tight_C=round(offC[1], 4), J_minus_reversed=round(offD, 4)),
        sd_of_draws=dict(b_A=round(sd(lambda k: k[0]['b']), 4), b_C=round(sd(lambda k: k[2]['b']), 4), tight_C=round(sd(lambda k: k[2]['g']), 4)), mean_se=dict(b_A=round(mean(lambda k: k[0]['se']), 4), b_C=round(mean(lambda k: k[2]['se']), 4), tight_C=round(mean(lambda k: k[2]['se_g']), 4)),
        z_sd=dict(A=round(sd(lambda k: (k[0]['b'] - offA[0]) / k[0]['se']), 2), C=round(sd(lambda k: (k[2]['b'] - offC[0]) / k[2]['se']), 2), tight_C=round(sd(lambda k: (k[2]['g'] - offC[1]) / k[2]['se_g']), 2)),
        readings_A=dict(collections.Counter(reading(k[0], offA) for k in K0)), readings_C=dict(collections.Counter(reading(k[2], offC) for k in K0))); print('K0', res['K0 nothing planted (200 draws)'])
    # K1: narrowing planted on the surrogate-joined breaks
    for dl in ((0.05, 0.10, 0.15, 0.20) if SUB == 'dev' else (0.06, 0.12, 0.18)):
        bA, bC, mA, mC, sp = [], [], 0, 0, 0
        for _ in range(60):
            Js = draw(D, pj, rng); raw = np.maximum(0, D.raw - dl * Js); y = np.minimum(raw, CAP); t = (raw < D.p10).astype(float); a, c = D.step('A', Js, y, t), D.step('C', Js, y, t); b = D.stepB(Js, draw(D, pr, rng), y)
            bA.append(a['b']); bC.append(c['b']); mA += reading(a, offA) == 'MARKED'; mC += reading(c, offC) == 'MARKED'; sp += (b['diff'] - offD) <= -2 * b['se_diff']
        res[f'K1 planted {dl}'] = dict(mean_b_A=round(float(np.mean(bA)), 3), mean_b_C=round(float(np.mean(bC)), 3), marked_A=round(mA / 60, 2), marked_C=round(mC / 60, 2), J_below_reversed=round(sp / 60, 2)); print(f'K1 planted {dl}', res[f'K1 planted {dl}'])
    # K1m: a share of the surrogate-joined breaks given the gap of a doubtful-marked break
    dg = D.raw[np.array([x['mark'] == 2 for x in R])]
    for s_ in ((0.15, 0.30) if SUB == 'dev' else (0.20,)):
        bA, gA, mA, mC = [], [], 0, 0
        for _ in range(60):
            Js = draw(D, pj, rng); raw = D.raw.copy(); k = (Js == 1) & (rng.random(len(R)) < s_); raw[k] = rng.choice(dg, k.sum()); y = np.minimum(raw, CAP); t = (raw < D.p10).astype(float); a, c = D.step('A', Js, y, t), D.step('C', Js, y, t)
            bA.append(a['b']); gA.append(a['g']); mA += reading(a, offA) == 'MARKED'; mC += reading(c, offC) == 'MARKED'
        res[f'K1m mixture {s_}'] = dict(mean_b_A=round(float(np.mean(bA)), 3), mean_tight_A=round(float(np.mean(gA)), 3), marked_A=round(mA / 60, 2), marked_C=round(mC / 60, 2)); print(f'K1m mixture {s_}', res[f'K1m mixture {s_}'])
    # K2: a narrowing that belongs to the vords, not to the pair (must NOT come out as marked in step C)
    tf = collections.Counter(); [tf.update([x['L'], x['R']]) for x in ALL]; top = {w for w, _ in tf.most_common(30 if SUB == 'dev' else 20)}; inL = np.array([x['L'] in top for x in R], float); inR = np.array([x['R'] in top for x in R], float)
    for nm, eff in (('both sides', 0.15 * inL + 0.15 * inR), ('right vord only', 0.25 * inR)):
        bA, bC, mA, mC = [], [], 0, 0; raw = np.maximum(0, D.raw - eff); y = np.minimum(raw, CAP); t = (raw < D.p10).astype(float)
        for _ in range(60):
            Js = draw(D, pj, rng); a, c = D.step('A', Js, y, t), D.step('C', Js, y, t); bA.append(a['b']); bC.append(c['b']); mA += reading(a, offA) == 'MARKED'; mC += reading(c, offC) == 'MARKED'
        res[f'K2 vord-level narrowing, {nm}'] = dict(mean_b_A=round(float(np.mean(bA)), 3), mean_b_C=round(float(np.mean(bC)), 3), marked_A=round(mA / 60, 2), marked_C=round(mC / 60, 2)); print('K2', nm, res[f'K2 vord-level narrowing, {nm}'])
if MODE == 'machinery':
    D = Data(ALL, ('A', 'C')); lab = np.array([x['mark'] == 2 for x in ALL], float); par = np.array([x['line'] % 2 for x in ALL], float)
    for nm, v in (('doubtful mark as the label (known narrow)', lab), ('odd line number as the label (known nothing)', par)):
        a, c = D.step('A', v), D.step('C', v); res[nm] = dict(A=rd(a), reading_A=reading(a), C=rd(c), reading_C=reading(c)); print(nm, res[nm])
if MODE in ('real', 'power'):
    PROP = {k: propensity(k)[0] for k in ('J', 'Jrev')}
    def run(R, key='J', seed=0, pair_step='C', y=None, ndraw=200):
        """Steps A (layout), B (with the reversed-order label) and the pair step, each read as the excess over 200 surrogate draws."""
        if key not in PROP: PROP[key] = propensity(key)[0]
        D = Data(R, ('A', 'B', pair_step)); rng = np.random.default_rng(seed); Jv = np.array([x[key] for x in R], float); kw = {} if y is None else dict(y=y, t=y)
        K0 = []
        for _ in range(ndraw): Js = draw(D, PROP[key], rng); K0.append((D.step('A', Js, **kw), D.stepB(Js, draw(D, PROP['Jrev'], rng), y), D.step(pair_step, Js, **kw)))
        out = dict(breaks=len(R), joined_elsewhere=int(Jv.sum()), pages=len({x['f'] for x in R}))
        for nm, i, st in (('layout step', 0, 'A'), ('pair step', 2, pair_step)):
            r = D.step(st, Jv, **kw); off = (float(np.mean([k[i]['b'] for k in K0])), float(np.mean([k[i]['g'] for k in K0])))
            out[nm] = dict(b=round(r['b'], 4), se=round(r['se'], 4), surrogate_mean=round(off[0], 4), surrogate_sd=round(float(np.std([k[i]['b'] for k in K0])), 4), excess=round(r['b'] - off[0], 4), ratio=round((r['b'] - off[0]) / r['se'], 1),
                           tight=round(r['g'], 4), se_tight=round(r['se_g'], 4), tight_surrogate_mean=round(off[1], 4), tight_excess=round(r['g'] - off[1], 4), tight_ratio=round((r['g'] - off[1]) / r['se_g'], 1), reading=reading(r, off) if y is None else None)
        b = D.stepB(Jv, D.Jrev, y); od = float(np.mean([k[1]['diff'] for k in K0]))
        out['with the reversed-order label'] = dict(b=round(b['b'], 4), se=round(b['se'], 4), b_reversed=round(b['b_rev'], 4), se_reversed=round(b['se_rev'], 4), difference=round(b['diff'], 4), surrogate_mean=round(od, 4), excess=round(b['diff'] - od, 4), se_difference=round(b['se_diff'], 4), ratio=round((b['diff'] - od) / b['se_diff'], 1))
        return out, D, K0
    def show(nm, o): l, c = o['layout step'], o['pair step']; print(f"{nm:44s} n {o['breaks']:5d} joined {o['joined_elsewhere']:4d} | layout b {l['b']:+.3f} (SE {l['se']:.3f}) surrogates {l['surrogate_mean']:+.3f} excess {l['excess']:+.3f} ({l['ratio']}) tight {l['tight_excess']:+.3f} ({l['tight_ratio']}) {l['reading']} | pair b {c['b']:+.3f} (SE {c['se']:.3f}) surrogates {c['surrogate_mean']:+.3f} excess {c['excess']:+.3f} ({c['ratio']}) tight {c['tight_excess']:+.3f} ({c['tight_ratio']}) {c['reading']}")
if MODE == 'real':
    med = lambda v: round(float(np.median(v)), 3); j1 = [x for x in ALL if x['J']]; j0 = [x for x in ALL if not x['J']]; tg = [x for x in ALL if x['raw'] < P10[x['H']]]
    res['raw, nothing taken into account'] = dict(median_joined_elsewhere=med([x['raw'] for x in j1]), n_joined=len(j1), median_other=med([x['raw'] for x in j0]), n_other=len(j0), tight_share_joined=round(float(np.mean([x['raw'] < P10[x['H']] for x in j1])), 3), tight_share_other=round(float(np.mean([x['raw'] < P10[x['H']] for x in j0])), 3),
        share_joined_among_tight_breaks=round(float(np.mean([x['J'] for x in tg])), 3), share_joined_among_all=round(len(j1) / len(ALL), 3), tight_breaks=len(tg)); print('raw', res['raw, nothing taken into account'])
    main, D, K0 = run(ALL, seed=1); res['main'] = main; show('MAIN, all 65 pages', main); print('   reversed-order label:', main['with the reversed-order label'])
    B = res['bounds'] = {}
    for nm, R, kw in (('hand 2', [x for x in ALL if x['H'] == '2'], {}), ('hand 3', [x for x in ALL if x['H'] == '3'], {}), ('marked certain only', [x for x in ALL if x['mark'] == 1], {}), ('both vords two glyphs or more', [x for x in ALL if x['nL'] >= 2 and x['nR'] >= 2], {}),
                      ('both vords three glyphs or more', [x for x in ALL if x['nL'] >= 3 and x['nR'] >= 3], {}), ('right vord not beginning with a', [x for x in ALL if x['fg'] != 'a'], {}), ('contact described by two glyphs each side', ALL, dict(pair_step='G')),
                      ('label from the box source', ALL, dict(key='Jbox')), ('label from language B pages only', ALL, dict(key='JB')), ('joined form seen twice or more elsewhere', ALL, dict(key='J2'))):
        B[nm] = run(R, seed=2, **kw)[0]; show(nm, B[nm])
    R = [x for x in ALL if x['mark'] in (1, 2)]; o = run(R, seed=3, y=np.array([x['mark'] == 2 for x in R], float))[0]; res['outcome: ZL doubtful mark (share points)'] = o; print('outcome doubtful mark | layout excess %+.3f (SE %.3f) | pair excess %+.3f (SE %.3f)' % (o['layout step']['excess'], o['layout step']['se'], o['pair step']['excess'], o['pair step']['se']))
    # dose (descriptive, no surrogate reference): classes of joined tokens on other leaves; joined share where the pair is seen three times or more elsewhere
    Z = np.column_stack([D.res('C', np.array([f(x['joined']) for x in ALL], float)) for f in (lambda j: j == 1, lambda j: 2 <= j <= 4, lambda j: j >= 5)]); b, V = D.est(D.res('C', D.y), Z)
    res['dose: joined tokens elsewhere (pair step controls)'] = {k: dict(n=int(n), b=round(float(bb), 4), se=round(float(math.sqrt(v)), 4)) for k, n, bb, v in zip(('1', '2 to 4', '5 or more'), [sum(x['joined'] == 1 for x in ALL), sum(2 <= x['joined'] <= 4 for x in ALL), sum(x['joined'] >= 5 for x in ALL)], b, np.diag(V))}; print('dose', res['dose: joined tokens elsewhere (pair step controls)'])
    R = [x for x in ALL if x['joined'] + x['split'] >= 3]; D3 = Data(R, ('B',)); Z = D3.res('B', np.array([x['share'] for x in R]))[:, None]; b, V = D3.est(D3.res('B', D3.y), Z)
    res['dose: joined share, pairs seen three times or more elsewhere (frequency controls)'] = dict(n=len(R), with_any_joined=sum(x['joined'] > 0 for x in R), slope=round(float(b[0]), 4), se=round(float(math.sqrt(V[0, 0])), 4)); print('share slope', res['dose: joined share, pairs seen three times or more elsewhere (frequency controls)'])
    tp = collections.Counter((x['L'], x['R']) for x in j1).most_common(12); res['commonest joinable pairs (breaks, median ink gap)'] = [[a + ' ' + b_, n, med([x['raw'] for x in j1 if (x['L'], x['R']) == (a, b_)])] for (a, b_), n in tp]; print(res['commonest joinable pairs (breaks, median ink gap)'])
if MODE == 'power':
    main, D, K0 = run(ALL, seed=1); offC = (float(np.mean([k[2]['b'] for k in K0])), float(np.mean([k[2]['g'] for k in K0]))); rng = np.random.default_rng(91); dg = D.raw[np.array([x['mark'] == 2 for x in ALL])]; pw = {}
    for dl in (0.05, 0.075, 0.10, 0.125, 0.15):
        m = 0
        for _ in range(100): Js = draw(D, PROP['J'], rng); raw = np.maximum(0, D.raw - dl * Js); m += reading(D.step('C', Js, np.minimum(raw, CAP), (raw < D.p10).astype(float)), offC) == 'MARKED'
        pw[f'every joined break narrowed by {dl}'] = m / 100
    for s_ in (0.1, 0.2, 0.3):
        m = 0
        for _ in range(100): Js = draw(D, PROP['J'], rng); raw = D.raw.copy(); k = (Js == 1) & (rng.random(len(ALL)) < s_); raw[k] = rng.choice(dg, k.sum()); m += reading(D.step('C', Js, np.minimum(raw, CAP), (raw < D.p10).astype(float)), offC) == 'MARKED'
        pw[f'{int(100 * s_)}% of joined breaks given a doubtful-break gap'] = m / 100
    res['power: share of 100 draws read MARKED in the pair step'] = pw; print(pw)
json.dump(res, open(OUT, 'w'), indent=1)
