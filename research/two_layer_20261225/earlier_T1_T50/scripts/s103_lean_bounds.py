"""T16 bounds, added after the real run: (B1) physical vord width added to the layout model; (B2) language A with the plain-glyph baseline and the same control.
Usage: python3 -I s103_lean_bounds.py OUTJSON"""
import sys
OUTB = sys.argv[1]; sys.argv = ['s102', 'none', '/dev/null']; exec(open('scripts/s102_lean.py').read())
geo = {int(r['id']): r for r in csv.DictReader(open('work/T14_manifest_blind.csv'))}
for x in ALL: g = geo[x['id']]; c = float(g['cw']); x['wL'] = (float(g['lx1']) - float(g['lx0'])) / c; x['wR'] = (float(g['rx1']) - float(g['rx0'])) / c
class FitW(Fit):
    def __init__(s, R, m=15, col='raw'):
        s.R = R; s.y = np.minimum(np.array([x[col] for x in R], float), CAP); band = lambda v: list(np.searchsorted(np.quantile(v, np.arange(.1, 1, .1)), v))
        bl = [dumx([x['f'] for x in R], 1), dumx([x['lg'] for x in R], 30), dumx([x['fg'] for x in R], 30), dumx([(x['lg'], x['fg']) for x in R], 60), dumx([x['l2'] if x['nL'] >= 2 else None for x in R], 30), dumx([x['r2'] if x['nR'] >= 2 else None for x in R], 30),
              dumx([min(x['nL'], 7) for x in R], 1), dumx([min(x['nR'], 7) for x in R], 1), dumx([place(x) for x in R], 1), dumx(band(np.array([x['wL'] for x in R])), 1), dumx(band(np.array([x['wR'] for x in R])), 1)]
        X0 = np.column_stack([b[0] for b in bl]); LT = dumx([x['L'] if x['nL'] >= 2 else None for x in R], m); RT = dumx([x['R'] if x['nR'] >= 2 else None for x in R], m); X = np.column_stack([X0, LT[0], RT[0]]); p0 = X0.shape[1]
        s.iL = {w: p0 + j for j, w in enumerate(LT[1])}; s.iR = {w: p0 + len(LT[1]) + j for j, w in enumerate(RT[1])}; U, S, Vt = np.linalg.svd(X, full_matrices=False); k = S > S[0] * 1e-9; G = Vt[k].T / S[k]; s.P = G @ U[:, k].T; s.vf = (G ** 2).sum(1); s.rank = int(k.sum()); s.X = X
        U0, S0, _ = np.linalg.svd(X0, full_matrices=False); s.U0 = U0[:, S0 > S0[0] * 1e-9]; s.types = sorted(set(s.iL) & set(s.iR)); s.nL = collections.Counter(x['L'] for x in R); s.nR = collections.Counter(x['R'] for x in R)
        pg = collections.defaultdict(list); [pg[x['f']].append(j) for j, x in enumerate(R)]; s.pg = [np.array(v) for v in pg.values()]; s.Lw = [x['L'] for x in R]; s.Rw = [x['R'] for x in R]
def byfirst(Lz, F, comp=AFT):
    g = collections.defaultdict(lambda: [0.0, 0.0, 0]); 
    for w, t in Lz.items(): k = ROLE[w]['first_1']; wt = 1 / (t[2] if comp is AFT else t[3]); g[k][0] += wt * comp(t); g[k][1] += wt; g[k][2] += 1
    return {k: [v[2], round(v[0] / v[1], 3)] for k, v in sorted(g.items(), key=lambda kv: -kv[1][2]) if v[2] >= 3}
def report(tag, F, Lz, F2=None, F3=None, rng=None):
    o = dict(vords=len(Lz), present=present(F, Lz, rng), role=roletest(Lz, F, nperm=5000, seed=21), role_among_same_first_glyph=roletest(Lz, F, within='first_1', nperm=5000, seed=22), role_among_same_last_glyph=roletest(Lz, F, within='last_1', nperm=5000, seed=23),
             share_lean=cv(Lz), share_after=cv(Lz, AFT), share_before=cv(Lz, BEF), gap_after_by_first_glyph=byfirst(Lz, F), gap_before_by_last_glyph={k: v for k, v in byfirst({w: t for w, t in Lz.items()}, F, BEF).items()})
    if F2 is not None: L2, L3 = F2.leans(), F3.leans(); o['across_hands'] = {nm: agree(L2, L3, f, None, nperm=5000, seed=24) for nm, f in (('lean', LEAN), ('gap after', AFT), ('gap before', BEF))}
    res[tag] = o; pr = o['present']; print(tag, '| vords', o['vords'], '| spread: lean', pr['lean'], 'after', pr['after'], 'before', pr['before'])
    print('   role', o['role']); print('   role, same first glyph', o['role_among_same_first_glyph']); print('   role, same last glyph', o['role_among_same_last_glyph'])
    print('   share of lean predicted', o['share_lean']); print('   share of gap after', o['share_after']); print('   share of gap before', o['share_before']); print('   gap after by first glyph', o['gap_after_by_first_glyph'])
    if F2 is not None: print('   across hands', o['across_hands'])
res = {}; rng = np.random.default_rng(505)
FA = Fit(ALL, m=20); res['B hands, ink, as registered: gap after by first glyph'] = byfirst(FA.leans(), FA); print('as registered, gap after by first glyph', res['B hands, ink, as registered: gap after by first glyph'])
FW = FitW(ALL, m=20); report('B1 hands 2 and 3, ink, physical width in the model', FW, FW.leans(), FitW([x for x in ALL if x['H'] == '2']), FitW([x for x in ALL if x['H'] == '3']), rng)
# language A, hand 1, box widths
D_ = 'ext3/voynichstats_spaces/'; G = json.load(open(D_ + 'space-gaps.json')); BXA = json.load(open(D_ + 'voynichese-boxes.json'))['folios']; RA = box_rows(lambda h: h.get('$L') == 'A' and h.get('$H') == '1'); cwp = {}
for f in {x['f'] for x in RA}: bx = BXA[f]['boxes']; cwp[f] = float(np.median([b[2] / len(b[5]) for b in bx if re.fullmatch(r'[a-z]+', b[5] or '') and len(b[5]) >= 3 and b[4] > 0]))
wid = collections.defaultdict(dict)
for f in cwp:
    for b in BXA[f]['boxes']: wid[f][(b[4], b[5])] = b[2] / cwp[f]
for x in RA: x['wL'] = wid[x['f']].get((x['line'], x['L']), 0.0); x['wR'] = wid[x['f']].get((x['line'], x['R']), 0.0)
F1 = Fit(RA); report('B2 language A, hand 1, box widths, as registered', F1, F1.leans(), rng=rng); F1w = FitW(RA); report('B2 language A, hand 1, box widths, physical width in the model', F1w, F1w.leans(), rng=rng)
json.dump(res, open(OUTB, 'w'), indent=1)
