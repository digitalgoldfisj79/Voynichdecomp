"""T16-c: bounds on 'the first glyph of a vord predicts the gap after it'.  Usage: python3 -I s107_first_glyph_bounds.py OUTJSON
C1 null for the leave-one-out share;  C2 all-breaks regression with clustered SEs, within lines, per hand;  C3 language A against B on box widths, with power."""
import sys
OUTC = sys.argv[1]; sys.argv = ['s103', '/dev/null']; src = open('scripts/s103_lean_bounds.py').read().split("res = {}; rng = np.random.default_rng(505)")[0].replace("OUTB = sys.argv[1]; ", ""); exec(src)
GU = re.compile(r'c[ktpf]h|ch|sh|[a-z]'); g1 = lambda w: GU.findall(w)[0]; res = {}; rng = np.random.default_rng(707)
# ---------- C1
def cvpart(Lz, ws, lab, comp):
    y = np.array([comp(Lz[w]) for w in ws]); wt = 1 / np.array([Lz[w][2] + Lz[w][3] for w in ws]); tot = (wt * y).sum(); W = wt.sum(); g0 = (tot - wt * y) / (W - wt); sst = float((wt * (y - g0) ** 2).sum()); pred = g0.copy(); grp = collections.defaultdict(list); [grp[l].append(j) for j, l in enumerate(lab)]
    for ix in grp.values():
        ix = np.array(ix)
        if len(ix) > 1: sw, sy = wt[ix].sum(), (wt[ix] * y[ix]).sum(); pred[ix] = (sy - wt[ix] * y[ix]) / (sw - wt[ix])
    return 1 - float((wt * (y - pred) ** 2).sum()) / sst
FA = Fit(ALL, m=20); LA = FA.leans(); ws = sorted(LA); lab = [ROLE[w]['first_1'] for w in ws]; NUL = [FA.leans(FA.synth(rng)) for _ in range(200)]; c1 = {}
for nm, comp in (('gap after', AFT), ('lean', LEAN), ('gap before', BEF)):
    ob = cvpart(LA, ws, lab, comp); pm = np.array([cvpart(LA, ws, [lab[j] for j in rng.permutation(len(lab))], comp) for _ in range(5000)]); rf = np.array([cvpart(z, ws, lab, comp) for z in NUL])
    c1[nm] = dict(share=round(ob, 3), labels_permuted=dict(mean=round(float(pm.mean()), 3), sd=round(float(pm.std()), 3), z=round((ob - float(pm.mean())) / float(pm.std()), 1), p=round((1 + int((pm >= ob).sum())) / 5001, 4)), shuffled_refits=dict(mean=round(float(rf.mean()), 3), sd=round(float(rf.std()), 3), z=round((ob - float(rf.mean())) / float(rf.std()), 1), max=round(float(rf.max()), 3))); print('C1', nm, c1[nm])
res['C1 null for the first-glyph share (127 vords)'] = c1
# ---------- C2 / C3
class Reg:
    def __init__(s, R, col='raw', width=False, pos=False, rightid=False, line_fe=False, perglyph=None):
        s.R = R; s.y0 = np.minimum(np.array([x[col] for x in R], float), CAP); band = lambda v: list(np.searchsorted(np.quantile(v, np.arange(.1, 1, .1)), v))
        bl = [dumx([x['f'] for x in R], 1)[0], dumx([x['lg'] for x in R], 30)[0], dumx([x['fg'] for x in R], 30)[0], dumx([(x['lg'], x['fg']) for x in R], 60)[0], dumx([x['l2'] if x['nL'] >= 2 else None for x in R], 30)[0], dumx([x['r2'] if x['nR'] >= 2 else None for x in R], 30)[0],
              dumx([min(x['nL'], 7) for x in R], 1)[0], dumx([min(x['nR'], 7) for x in R], 1)[0], dumx([place(x) for x in R], 1)[0]]
        if width: bl += [dumx(band(np.array([x['wL'] for x in R])), 1)[0], dumx(band(np.array([x['wR'] for x in R])), 1)[0]]
        if pos: bl += [dumx(list(np.minimum((np.array([x['i'] / (x['n'] + 1) for x in R]) * 10).astype(int), 9)), 1)[0]]
        if rightid: bl += [dumx([x['R'] if x['nR'] >= 2 else None for x in R], 20)[0]]
        X0 = np.column_stack(bl); two = np.array([x['nL'] >= 2 for x in R]); f1 = [g1(x['L']) for x in R]
        if perglyph: Z = np.column_stack([np.array([float(t and g == k) for t, g in zip(two, f1)]) for k in perglyph]); s.names = list(perglyph)
        else: Z = np.column_stack([np.array([float(t and g in ('ch', 'sh')) for t, g in zip(two, f1)]), np.array([float(t and g in ('q', 'o', 'd')) for t, g in zip(two, f1)])]); s.names = ['bench', 'qod']
        s.Zraw = Z.copy(); s.line_fe = line_fe
        if line_fe:
            s.gi = np.unique(np.array([hash((x['f'], x['line'])) for x in R]), return_inverse=True)[1]; s.gn = np.bincount(s.gi).astype(float); X0 = s.dm(X0); Z = s.dm(Z); X0 = X0[:, np.abs(X0).sum(0) > 1e-9]
        s.U = basis(X0); s.Zr = Z - s.U @ (s.U.T @ Z); s.br = np.linalg.inv(s.Zr.T @ s.Zr); ind = lambda keys: np.unique(np.array([hash(k) for k in keys]), return_inverse=True)[1]
        s.cl = [ind([x['f'] for x in R]), ind([x['L'] for x in R]), ind([(x['f'], x['L']) for x in R])]; pg = collections.defaultdict(list); [pg[x['f']].append(j) for j, x in enumerate(R)]; s.pg = [np.array(v) for v in pg.values()]
    def dm(s, M):
        M = np.asarray(M, float); one = M.ndim == 1; M = M[:, None] if one else M; S = np.zeros((len(s.gn), M.shape[1])); np.add.at(S, s.gi, M); O = M - S[s.gi] / s.gn[s.gi][:, None]; return O[:, 0] if one else O
    def run(s, y=None):
        y = s.y0 if y is None else y; y = s.dm(y) if s.line_fe else y; yr = y - s.U @ (s.U.T @ y); b = s.br @ (s.Zr.T @ yr); sc = s.Zr * (yr - s.Zr @ b)[:, None]; k = s.Zr.shape[1]; V = np.zeros((k, k))
        for c, sg in zip(s.cl, (1, 1, -1)):
            G = c.max() + 1; S = np.zeros((G, k)); np.add.at(S, c, sc); V += sg * (S.T @ S) * G / (G - 1)
        V = s.br @ V @ s.br; o = dict(breaks=len(s.R), n_by_group={nm: int(s.Zraw[:, j].sum()) for j, nm in enumerate(s.names)})
        for j, nm in enumerate(s.names): o[nm] = round(float(b[j]), 4); o['se_' + nm] = round(float(math.sqrt(max(V[j, j], 1e-12))), 4)
        if s.names == ['bench', 'qod']: c_ = float(b[0] - b[1]); se = math.sqrt(max(V[0, 0] + V[1, 1] - 2 * V[0, 1], 1e-12)); o.update(contrast=round(c_, 4), se=round(se, 4), ratio=round(c_ / se, 1))
        return o
    def layoutfit(s): 
        s.f0 = s.U @ (s.U.T @ s.y0) if not s.line_fe else None; return s.y0 - s.f0
c2 = {}; H2 = [x for x in ALL if x['H'] == '2']; H3 = [x for x in ALL if x['H'] == '3']
for nm, R, kw in (('pooled, layout', ALL, {}), ('pooled, + physical width and line position', ALL, dict(width=True, pos=True)), ('pooled, + identity of the right vord', ALL, dict(rightid=True)), ('pooled, within lines', ALL, dict(line_fe=True)), ('pooled, within lines + width, position, right vord', ALL, dict(line_fe=True, width=True, pos=True, rightid=True)),
                  ('hand 2, layout', H2, {}), ('hand 3, layout', H3, {}), ('hand 2, within lines', H2, dict(line_fe=True)), ('hand 3, within lines', H3, dict(line_fe=True)), ('pooled, certain-marked breaks only', [x for x in ALL if x['mark'] == 1], {})):
    c2[nm] = Reg(R, **kw).run(); print('C2', nm, c2[nm])
PG_ = ('sh', 'ch', 'q', 'o', 'd', 'a', 'l', 'k', 's', 'y', 't'); c2['per first glyph, layout (reference: all other left vords)'] = Reg(ALL, perglyph=PG_).run(); c2['per first glyph, within lines'] = Reg(ALL, perglyph=PG_, line_fe=True).run(); print('C2 per glyph', c2['per first glyph, layout (reference: all other left vords)']); print('C2 per glyph within lines', c2['per first glyph, within lines'])
p, w = c2['pooled, layout'], c2['pooled, within lines']; ok = lambda r: r['contrast'] >= 0.05 and r['ratio'] >= 3; hands = all(c2[k]['contrast'] > 0 and c2[k]['ratio'] >= 2 for k in ('hand 2, layout', 'hand 3, layout'))
c2['reading'] = 'CONFIRMED' if ok(p) and ok(w) and hands else 'FALSIFIED' if abs(p['contrast']) + 2 * p['se'] < 0.05 else 'INCONCLUSIVE'; print('C2 reading', c2['reading']); res['C2 all breaks: gap after bench-initial against q/o/d-initial left vords'] = c2
# ---------- C3
c3 = {}; RB = Reg(ALL, col='box_page'); cb = RB.run(); c3['B pages, box widths'] = cb; print('C3 B box', cb); c3['B pages, box widths, within lines'] = Reg(ALL, col='box_page', line_fe=True).run(); print('C3 B box within lines', c3['B pages, box widths, within lines'])
RA = box_rows(lambda h: h.get('$L') == 'A' and h.get('$H') == '1'); A = Reg(RA); ca = A.run(); c3['language A, hand 1, box widths'] = ca; print('C3 A box', ca); c3['language A, hand 1, box widths, within lines'] = Reg(RA, line_fe=True).run(); print('C3 A box within lines', c3['language A, hand 1, box widths, within lines'])
c3['language A per first glyph (reference: all other left vords)'] = Reg(RA, perglyph=('ch', 'sh', 'o', 'd', 'q', 'k', 's', 'cth', 'y', 't')).run(); print('C3 A per glyph', c3['language A per first glyph (reference: all other left vords)']); c3['B pages per first glyph, box widths'] = Reg(ALL, col='box_page', perglyph=PG_).run()
e = A.layoutfit(); hit2 = hit3 = 0; cs = []
for _ in range(200):
    e2 = e.copy()
    for ix in A.pg: e2[ix] = e[rng.permutation(ix)]
    r = A.run(A.f0 + e2 + cb['bench'] * A.Zraw[:, 0] + cb['qod'] * A.Zraw[:, 1]); cs.append(r['contrast']); hit2 += r['ratio'] >= 2; hit3 += r['ratio'] >= 3
nul = []
for _ in range(200):
    e2 = e.copy()
    for ix in A.pg: e2[ix] = e[rng.permutation(ix)]
    nul.append(A.run(A.f0 + e2)['ratio'])
c3['power in language A: B box effect planted'] = dict(planted_contrast=cb['contrast'], mean_read=round(float(np.mean(cs)), 4), found_at_2se=round(hit2 / 200, 3), found_at_3se=round(hit3 / 200, 3), nothing_planted_at_2se=round(float(np.mean(np.array(nul) >= 2)), 3)); print('C3 power', c3['power in language A: B box effect planted'])
c3['reading'] = 'SHARED' if ca['contrast'] > 0 and ca['ratio'] >= 2 else 'NOT SHARED' if ca['contrast'] + 2 * ca['se'] < cb['contrast'] / 2 and hit2 / 200 >= 0.8 else 'INCONCLUSIVE'; print('C3 reading', c3['reading']); res['C3 language A against B on box widths'] = c3
json.dump(res, open(OUTC, 'w'), indent=1)
