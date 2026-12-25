"""T16-c last bound: is it the first glyph of the left vord or whether the vord contains a gallows?  Usage: python3 -I s110_first_glyph_or_gallows.py OUTJSON"""
import sys
OUTF = sys.argv[1]; s7 = open('scripts/s107_first_glyph_bounds.py').read(); sys.argv = ['x', '/dev/null']; exec(s7.split("# ---------- C1")[0].replace("OUTC = sys.argv[1]; ", "")); exec(s7.split("# ---------- C2 / C3")[1].split("c2 = {}; H2")[0]); exec(s7.split("# ---------- C1")[1].split("FA = Fit(ALL, m=20)")[0])
GAL = {'k', 't', 'p', 'f', 'ckh', 'cth', 'cph', 'cfh'}; hasg = lambda w: any(u in GAL for u in GU.findall(w)); res = {}
def fit(A, Z):
    Zc = A.dm(Z) if A.line_fe else Z; Zr = Zc - A.U @ (A.U.T @ Zc); br = np.linalg.inv(Zr.T @ Zr); y = A.dm(A.y0) if A.line_fe else A.y0; yr = y - A.U @ (A.U.T @ y); b = br @ (Zr.T @ yr); sc = Zr * (yr - Zr @ b)[:, None]; k = Z.shape[1]; V = np.zeros((k, k))
    for c, sg in zip(A.cl, (1, 1, -1)):
        G = c.max() + 1; S = np.zeros((G, k)); np.add.at(S, c, sc); V += sg * (S.T @ S) * G / (G - 1)
    return b, br @ V @ br
def con(b, V, c): c = np.array(c, float); v = float(c @ b); s = math.sqrt(max(float(c @ V @ c), 1e-12)); return [round(v, 4), round(s, 4), round(v / s, 1)]
def block(R, tag, **kw):
    A = Reg(R, **kw); two = np.array([x['nL'] >= 2 for x in R]); f1 = [g1(x['L']) for x in R]; g = np.array([hasg(x['L']) for x in R]); be = two & np.array([q in ('ch', 'sh') for q in f1]); qo = two & np.array([q in ('q', 'o', 'd') for q in f1])
    Z = np.column_stack([be & ~g, be & g, qo & ~g, qo & g]).astype(float); b, V = fit(A, Z); nm = ['bench, no gallows', 'bench, gallows', 'q/o/d, no gallows', 'q/o/d, gallows']
    o = dict(breaks={n: int(Z[:, j].sum()) for j, n in enumerate(nm)}, vord_types={n: len({x['L'] for x, z in zip(R, Z[:, j]) if z}) for j, n in enumerate(nm)}, coefficients={n: [round(float(b[j]), 4), round(float(math.sqrt(V[j, j])), 4)] for j, n in enumerate(nm)},
             first_glyph_contrast_without_gallows=con(b, V, [1, 0, -1, 0]), first_glyph_contrast_with_gallows=con(b, V, [0, 1, 0, -1]), gallows_contrast_in_bench=con(b, V, [-1, 1, 0, 0]), gallows_contrast_in_qod=con(b, V, [0, 0, -1, 1]))
    a, c, d, e = o['first_glyph_contrast_without_gallows'], o['first_glyph_contrast_with_gallows'], o['gallows_contrast_in_bench'], o['gallows_contrast_in_qod']
    o['reading'] = 'FIRST GLYPH' if (a[0] >= 0.04 and a[2] >= 3 and c[0] > 0 and abs(d[2]) < 2 and abs(e[2]) < 2) else 'GALLOWS' if (abs(d[0]) >= 0.04 and abs(d[2]) >= 3 and abs(e[0]) >= 0.04 and abs(e[2]) >= 3 and abs(a[2]) < 2 and abs(c[2]) < 2) else 'BOTH OR NOT SEPARABLE'; res[tag] = o; print(tag, o)
block(ALL, 'pooled, layout'); block(ALL, 'pooled, within lines', line_fe=True); block(ALL, 'pooled, + physical width and line position', width=True, pos=True); block([x for x in ALL if x['H'] == '2'], 'hand 2, layout'); block([x for x in ALL if x['H'] == '3'], 'hand 3, layout')
FA = Fit(ALL, m=20); LA = FA.leans(); ws = sorted(LA); sh = {}
for nm, lab in (('first glyph', [ROLE[w]['first_1'] for w in ws]), ('contains a gallows', [hasg(w) for w in ws]), ('first glyph and gallows', [(ROLE[w]['first_1'], hasg(w)) for w in ws]), ('bench / q,o,d / other start', ['b' if ROLE[w]['first_1'] in ('ch', 'sh') else 'q' if ROLE[w]['first_1'] in ('q', 'o', 'd') else 'x' for w in ws])): sh[nm] = round(cvpart(LA, ws, lab, AFT), 3)
res['leave-one-out share of the gap after, 127 vords'] = sh; res['127 vords by start and gallows'] = dict(collections.Counter(('bench' if ROLE[w]['first_1'] in ('ch', 'sh') else 'q/o/d' if ROLE[w]['first_1'] in ('q', 'o', 'd') else 'other') + (', gallows' if hasg(w) else ', no gallows') for w in ws)); print(sh); print(res['127 vords by start and gallows'])
json.dump(res, open(OUTF, 'w'), indent=1)
