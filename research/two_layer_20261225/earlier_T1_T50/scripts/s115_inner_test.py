"""T17: are glyphs inside a vord written apart at the splitter's cuts?
Unit: a junction between two glyph units inside one word box (herbal A, hand 1; the box word is a vord type of the 20 T8 trees).
Outcome: sep = 1 if the atlas records a gap there (the two glyphs do not touch), else 0.   Predictor: c = share of the 20 trees that cut there.
Model P (primary): the same written word (every box its own level) + one level for every (glyph pair, junction number from the start, from the end).
Model N: P + the glyph before and the glyph after (triples seen 30 times or more).
b = difference in the separated share between a junction every tree cuts (c = 1) and one no tree cuts (c = 0), same word, same two glyphs, same place.
SE: cluster-robust, two-way (page, vord type).  Null: c dealt again among (vord type, junction) cells that share glyph pair and position.
Every effect is read as the excess over the dealt shares.
Reading: MARKED if excess >= SIZE, excess / SE >= 3 and z >= 3 against the dealt shares;  AVOIDED mirrored;
         NOT MARKED if |excess| + 2 x (larger of SE and null SD) < BOUND;  otherwise INCONCLUSIVE.
(v1: pair and position as separate terms: the dealt shares kept a link to the gap through their pair-by-position means, null mean -0.021.
 v2: every pair-by-position cell its own level; excess reading; the neighbour control drops the break itself.
 v3: v2 with the dealt shares drawn once into a bank and reused (speed only), and the extra models for the step table.)
Modes: design OUT | phase1 dev|heldout OUT | power OUT | real OUT.   The real c never meets a gap outside mode real."""
import sys, re, json, math, pickle, collections
import numpy as np
MODE = sys.argv[1]; OUT = sys.argv[-1]; SUB = sys.argv[2] if MODE == 'phase1' else None; SIZE, BOUND = (float(sys.argv[2]), float(sys.argv[3])) if MODE in ('real', 'power') and len(sys.argv) >= 5 else (0.03, 0.05)      # real / power: SIZE BOUND OUT
UNIT = re.compile(r'c[ktpf]h|ch|sh|[a-z]'); U = lambda w: tuple(UNIT.findall(w)); PK = pickle.load(open('work/T17_junctions.pkl', 'rb')); JALL = PK['J']
fk = lambda f: (int(re.match(r'f(\d+)', f).group(1)), f)
for x in JALL: u = U(x['word']); i = x['i']; x['prev'] = u[i - 2] if i >= 2 else '^'; x['next'] = u[i + 1] if i + 1 < x['n'] else '$'
def dum(vals, minn=1):
    c = collections.Counter(vals); lv = sorted((v for v, k in c.items() if k >= minn), key=str); ix = {v: j for j, v in enumerate(lv)}; M = np.zeros((len(vals), len(lv)))
    for r, v in enumerate(vals):
        j = ix.get(v)
        if j is not None: M[r, j] = 1
    return M
ind = lambda keys: np.unique(np.array([hash(k) for k in keys]), return_inverse=True)[1]
PS = lambda x: min(x['pos_s'], 5); PE = lambda x: min(x['pos_e'], 5)
class Model:
    """kind: P same word + pair x position | N = P + neighbour triples | M0 page | M1 page + pair | M2 page + pair + position | M3 page + pair x position | B same word + pair (no position)"""
    def __init__(s, R, kind='P', y='sep'):
        s.R = R; s.kind = kind; s.y0 = np.array([x[y] for x in R], float); s.fe = kind in ('P', 'N', 'B'); bl = []
        if kind in ('P', 'N', 'M3'): bl.append(dum([(x['a'], x['b'], PS(x), PE(x)) for x in R]))
        if kind in ('M1', 'M2', 'B'): bl.append(dum([(x['a'], x['b']) for x in R]))
        if kind == 'M2': bl += [dum([PS(x) for x in R]), dum([PE(x) for x in R])]
        if kind == 'N': bl += [dum([(x['prev'], x['a'], x['b']) for x in R], 30), dum([(x['a'], x['b'], x['next']) for x in R], 30)]
        if not s.fe: bl += [dum([x['f'] for x in R])]
        s.gi = ind([(x['f'], x['box']) for x in R]); s.gn = np.bincount(s.gi).astype(float); X0 = np.column_stack(bl); X0 = s.dm(X0) if s.fe else X0; X0 = X0[:, np.abs(X0).sum(0) > 1e-9]
        Uu, S, _ = np.linalg.svd(X0, full_matrices=False); s.U = Uu[:, S > S[0] * 1e-9]; s.cl = [ind([x['f'] for x in R]), ind([x['word'] for x in R]), ind([(x['f'], x['word']) for x in R])]
    def dm(s, M):
        M = np.asarray(M, float); one = M.ndim == 1; M = M[:, None] if one else M; S = np.zeros((len(s.gn), M.shape[1])); np.add.at(S, s.gi, M); O = M - S[s.gi] / s.gn[s.gi][:, None]; return O[:, 0] if one else O
    def rs(s, v): v = s.dm(v) if s.fe else np.asarray(v, float); return v - s.U @ (s.U.T @ v)
    def coef(s, z, y=None):
        zr = s.rs(np.asarray(z, float)); yr = s.rs(s.y0 if y is None else y); d = float(zr @ zr); b = float(zr @ yr) / d; sc = zr * (yr - zr * b); V = 0.0
        for c, sg in zip(s.cl, (1, 1, -1)): G = c.max() + 1; S = np.bincount(c, weights=sc, minlength=G); V += sg * float(S @ S) * G / (G - 1)
        return b, math.sqrt(max(V, 1e-18)) / d, zr, yr
    def coefm(s, Z, y=None):
        Zr = s.rs(np.asarray(Z, float)); yr = s.rs(s.y0 if y is None else y); br = np.linalg.inv(Zr.T @ Zr); b = br @ (Zr.T @ yr); sc = Zr * (yr - Zr @ b)[:, None]; k = Zr.shape[1]; V = np.zeros((k, k))
        for c, sg in zip(s.cl, (1, 1, -1)): G = c.max() + 1; S = np.zeros((G, k)); np.add.at(S, c, sc); V += sg * (S.T @ S) * G / (G - 1)
        return b, br @ V @ br
class Cells:
    """(vord type, junction) cells; c is dealt again among cells that share glyph pair and position"""
    def __init__(s, R, key='c'):
        uq = {}; s.row = np.array([uq.setdefault((x['word'], x['i']), len(uq)) for x in R]); s.c = np.zeros(len(uq)); st = {}
        for x, r in zip(R, s.row): s.c[r] = x[key]; st[r] = (x['a'], x['b'], PS(x), PE(x))
        g = collections.defaultdict(list); [g[v].append(k) for k, v in st.items()]; s.strata = [np.array(v) for v in g.values() if len(v) > 1]; s.free = sum(len(v) for v in s.strata if np.ptp(s.c[v]) > 0); s.n = len(uq)
    def perm(s, rng):
        c = s.c.copy()
        for ix in s.strata: c[ix] = s.c[rng.permutation(ix)]
        return c[s.row]
def reading(b, se, mu, sd):
    e = b - mu; z = e / sd
    if e >= SIZE and e / se >= 3 and z >= 3: return 'MARKED'
    if e <= -SIZE and e / se <= -3 and z <= -3: return 'AVOIDED'
    return 'NOT MARKED' if abs(e) + 2 * max(se, sd) < BOUND else 'INCONCLUSIVE'
def nullb(M, C, yr, rng, nperm, chunk=200):
    out = []
    for k in range(0, nperm, chunk):
        Zb = np.array([M.rs(C.perm(rng)) for _ in range(min(chunk, nperm - k))]); out.append((Zb @ yr) / (Zb ** 2).sum(1))
    return np.concatenate(out)
def test(M, C, z, rng, nperm=2000, y=None):
    b, se, zr, yr = M.coef(z, y); nul = nullb(M, C, yr, rng, nperm); mu, sd = float(nul.mean()), float(nul.std()); p = (1 + int((np.abs(nul - mu) >= abs(b - mu)).sum())) / (1 + nperm)
    return dict(b=round(b, 4), excess=round(b - mu, 4), se=round(se, 4), ratio=round((b - mu) / se, 1), null_mean=round(mu, 4), null_sd=round(sd, 4), z=round((b - mu) / sd, 1), p=round(p, 4), reading=reading(b, se, mu, sd))
def plant(R, cstar, delta, rng, ppair):
    y = np.array([x['sep'] for x in R], float); pr = np.minimum(1.0, delta * cstar / np.maximum(1 - ppair, 1e-6)); flip = (y == 0) & (rng.random(len(y)) < pr); y[flip] = 1; return y
def subset(pred, minpair=30):
    R = [x for x in JALL if pred(x)]; pc = collections.Counter((x['a'], x['b']) for x in R); return [x for x in R if pc[(x['a'], x['b'])] >= minpair]
TESTSET = lambda x: x['herbA'] and x['tree']; PAGES = sorted({x['f'] for x in JALL if x['herbA']}, key=fk); HALF = {f: j % 2 for j, f in enumerate(PAGES)}; ATL = sorted({x['f'] for x in JALL}, key=fk); AH = {f: j % 2 for j, f in enumerate(ATL)}
res = {}
def known(R, tag, rng, n0=200, levels=(0.03, 0.05, 0.075, 0.10), nd=40, models=('P', 'N'), nbank=300):
    C = Cells(R); pc = collections.defaultdict(list); [pc[(x['a'], x['b'])].append(x['sep']) for x in R]; ppair = np.array([np.mean(pc[(x['a'], x['b'])]) for x in R])
    res[tag + ' setup'] = dict(junctions=len(R), boxes=len({(x['f'], x['box']) for x in R}), pages=len({x['f'] for x in R}), cells=C.n, cells_free_to_move=C.free, separated_share=round(float(np.mean([x['sep'] for x in R])), 4)); print(tag, res[tag + ' setup'], flush=True)
    for k in models:
        M = Model(R, k); Zb = np.array([M.rs(C.perm(rng)) for _ in range(nbank)]); dz = (Zb ** 2).sum(1); nul = (Zb @ M.rs(M.y0)) / dz; mu, sd = float(nul.mean()), float(nul.std()); rd = collections.Counter(); ses = []
        for _ in range(n0): b, se, _, _ = M.coef(C.perm(rng)); ses.append(se); rd[reading(b, se, mu, sd)] += 1
        res[f'{tag} model {k}: nothing planted'] = dict(draws=n0, readings=dict(rd), null_mean=round(mu, 4), null_sd=round(sd, 4), mean_cluster_se=round(float(np.mean(ses)), 4)); print(tag, k, 'nothing planted', res[f'{tag} model {k}: nothing planted'], flush=True)
        for d in levels:
            rd = collections.Counter(); es = []
            for _ in range(nd): cs = C.perm(rng); y = plant(R, cs, d, rng, ppair); b, se, zr, yr2 = M.coef(cs, y); n2 = (Zb @ yr2) / dz; es.append(b - float(n2.mean())); rd[reading(b, se, float(n2.mean()), float(n2.std()))] += 1
            res[f'{tag} model {k}: planted {d}'] = dict(draws=nd, readings=dict(rd), mean_excess=round(float(np.mean(es)), 4), sd_excess=round(float(np.std(es)), 4)); print(tag, k, 'planted', d, res[f'{tag} model {k}: planted {d}'], flush=True)
def positive(R, tag):
    """ZL word breaks that fall inside one box, as the label; then the junction next to each, with the breaks themselves taken out"""
    M = Model(R, 'P'); z = np.array([float(x['zl'] is not None) for x in R]); key = {(x['f'], x['box'], x['i']): j for j, x in enumerate(R)}; sh = np.zeros(len(R))
    for j, x in enumerate(R):
        if x['zl'] is not None:
            k = key.get((x['f'], x['box'], x['i'] + 1), key.get((x['f'], x['box'], x['i'] - 1)))
            if k is not None and R[k]['zl'] is None: sh[k] = 1
    o = {}; keep = z == 0; M2 = Model([x for x, k in zip(R, keep) if k], 'P')
    for nm, lab, Mx in (('ZL break inside the box', z, M), ('the junction next to it, breaks taken out', sh[keep], M2)):
        b, se, _, _ = Mx.coef(lab); o[nm] = dict(junctions_labelled=int(lab.sum()), b=round(b, 4), se=round(se, 4), ratio=round(b / se, 1), separated_share_labelled=round(float(Mx.y0[lab == 1].mean()), 4), separated_share_rest=round(float(Mx.y0[lab == 0].mean()), 4))
    res[tag] = o; print(tag, o, flush=True)
if MODE == 'design':
    R = subset(TESTSET); C = Cells(R); c = np.array([x['c'] for x in R]); o = dict(junctions=len(R), dropped_rare_pairs=sum(1 for x in JALL if TESTSET(x)) - len(R), boxes=len({(x['f'], x['box']) for x in R}), cells=C.n, cells_free_to_move=C.free, sd_c=round(float(c.std()), 4))
    for k in ('M1', 'M2', 'M3', 'B', 'P', 'N'): M = Model(R, k); o[f'sd of c left after the controls of model {k}'] = round(float(M.rs(c).std()), 4); o[f'control columns {k}'] = int(M.U.shape[1])
    R2 = subset(lambda x: x['tree']); o['secondary sample (every atlas page, box word is a herbal A vord type)'] = dict(junctions=len(R2), boxes=len({(x['f'], x['box']) for x in R2}), pages=len({x['f'] for x in R2}), hands=dict(collections.Counter(x['H'] for x in R2)), sd_c_left_P=round(float(Model(R2, 'P').rs(np.array([x['c'] for x in R2])).std()), 4)); res['design'] = o; print(o)
if MODE == 'phase1':
    h = 0 if SUB == 'dev' else 1; rng = np.random.default_rng(1700 + h); known(subset(lambda x: TESTSET(x) and HALF[x['f']] == h), f'{SUB} pages', rng); positive(subset(lambda x: AH[x['f']] == h), f'{SUB} pages, positive control (all atlas pages of this half)')
if MODE == 'power':
    rng = np.random.default_rng(1717); known(subset(TESTSET), 'all herbal A pages', rng, n0=300, levels=(0.03, 0.05, 0.075, 0.10, 0.125, 0.15), nd=60); known(subset(lambda x: x['tree']), 'secondary sample, every atlas page', rng, n0=200, levels=(0.05, 0.075, 0.10), nd=40, models=('P',), nbank=200)
if MODE == 'real':
    rng = np.random.default_rng(1733); R = subset(TESTSET); c = np.array([x['c'] for x in R]); C = Cells(R); y = np.array([x['sep'] for x in R], float); w = np.array([x['w'] for x in R]); r4 = lambda v: round(float(v), 4)
    def cl3(v): return np.where(v >= 0.8, 2, np.where(v <= 0.2, 0, 1))
    k3 = cl3(c); raw = {}
    for nm, m in (('cut by 80% of trees or more', k3 == 2), ('undecided', k3 == 1), ('cut by 20% or fewer', k3 == 0), ('every tree cuts', c == 1.0), ('no tree cuts', c == 0.0)):
        raw[nm] = dict(junctions=int(m.sum()), separated_share=r4(y[m].mean()), median_gap_when_separated=r4(np.median(w[m & (y == 1)])) if (m & (y == 1)).any() else None)
    res['A raw shares, no controls'] = raw; print('raw', raw, flush=True); steps = {}
    for k, nm in (('M0', 'same page'), ('M1', 'same page, same two glyphs'), ('M2', 'same page, same two glyphs, junction number as separate terms'), ('M3', 'same page, same two glyphs at the same place')):
        b, se, _, _ = Model(R, k).coef(c); steps[nm] = dict(b=r4(b), se=r4(se), ratio=round(b / se, 1))
    res['B steps (cluster SE only)'] = steps; print('steps', steps, flush=True)
    MP = Model(R, 'P'); res['C primary: same written word, same two glyphs at the same place'] = test(MP, C, c, rng, 2000); print('P', res['C primary: same written word, same two glyphs at the same place'], flush=True)
    res['D with the glyph on either side fixed as well'] = test(Model(R, 'N'), C, c, rng, 2000); print('N', res['D with the glyph on either side fixed as well'], flush=True)
    for h in (0, 1):
        Rh = [x for x in R if HALF[x['f']] == h]; res[f'E primary, page half {h + 1}'] = dict(junctions=len(Rh), **test(Model(Rh, 'P'), Cells(Rh), np.array([x['c'] for x in Rh]), rng, 1000)); print('half', h + 1, res[f'E primary, page half {h + 1}'], flush=True)
    b, V = MP.coefm(np.column_stack([(k3 == 1).astype(float), (k3 == 2).astype(float)])); res['F three classes in the primary model (against cut by 20% or fewer)'] = dict(undecided=[r4(b[0]), r4(math.sqrt(V[0, 0]))], cut=[r4(b[1]), r4(math.sqrt(V[1, 1]))]); print('classes', res['F three classes in the primary model (against cut by 20% or fewer)'], flush=True)
    MB = Model(R, 'B'); ps = np.array([x['pos_s'] for x in R]); pe = np.array([x['pos_e'] for x in R]); nv = {'cut share': c, 'after the first glyph': (ps == 1).astype(float), 'after the second glyph': (ps == 2).astype(float), 'before the last glyph': (pe == 1).astype(float), 'before the last two glyphs': (pe == 2).astype(float), 'before the last three glyphs': (pe == 3).astype(float)}; base = {}
    for nm, z in nv.items(): b_, se_, _, _ = MB.coef(z); base[nm] = dict(b=r4(b_), se=r4(se_), ratio=round(b_ / se_, 1))
    bj, Vj = MB.coefm(np.column_stack(list(nv.values()))); base['all six together'] = {nm: [r4(bj[j]), r4(math.sqrt(Vj[j, j])), round(float(bj[j] / math.sqrt(Vj[j, j])), 1)] for j, nm in enumerate(nv)}
    res['G plain-position baseline: same written word and same two glyphs, no position terms'] = base; print('baseline', base, flush=True)
    Rs = [x for x in R if x['sep']]; res['H gap width where there is a gap (same page, same two glyphs at the same place; character widths)'] = dict(junctions=len(Rs), **test(Model(Rs, 'M3', y='w'), Cells(Rs), np.array([x['c'] for x in Rs]), rng, 1000)); print('width', res['H gap width where there is a gap (same page, same two glyphs at the same place; character widths)'], flush=True)
    res['I clearance (gap width, zero where the glyphs touch) in the primary model'] = test(Model(R, 'P', y='w'), C, c, rng, 1000); print('clearance', res['I clearance (gap width, zero where the glyphs touch) in the primary model'], flush=True)
    pr = collections.defaultdict(lambda: [[0, 0], [0, 0], [0, 0]])
    for x, k in zip(R, k3): pr[(x['a'], x['b'])][k][0] += 1; pr[(x['a'], x['b'])][k][1] += x['sep']
    res['J glyph pairs with 30 junctions of each kind (not cut / undecided / cut: junctions, separated share)'] = {f'{a}|{b}': [[v[k][0], r4(v[k][1] / v[k][0]) if v[k][0] else None] for k in range(3)] for (a, b), v in sorted(pr.items(), key=lambda t: -sum(q[0] for q in t[1])) if v[0][0] >= 30 and v[2][0] >= 30}; print('pairs', res['J glyph pairs with 30 junctions of each kind (not cut / undecided / cut: junctions, separated share)'], flush=True)
    sec = {}
    for nm, pred in (('every atlas page', lambda x: x['tree']), ('hand 1, outside herbal A', lambda x: x['tree'] and x['H'] == '1' and not x['herbA']), ('hand 2', lambda x: x['tree'] and x['H'] == '2'), ('hand 3', lambda x: x['tree'] and x['H'] == '3')):
        R2 = subset(pred); sec[nm] = dict(junctions=len(R2), boxes=len({(x['f'], x['box']) for x in R2}), **test(Model(R2, 'P'), Cells(R2), np.array([x['c'] for x in R2]), rng, 600)); print('secondary', nm, sec[nm], flush=True)
    res['K secondary: the same herbal A vord types wherever they are written'] = sec; res['rule'] = dict(SIZE=SIZE, BOUND=BOUND)
json.dump(res, open(OUT, 'w'), indent=1)
