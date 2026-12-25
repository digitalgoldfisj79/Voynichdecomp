"""T16 bound on the 'REPLACED' entry: does the T15 order contrast survive the left vord's first glyph?  Usage: python3 -I s106_order_first_glyph.py OUTJSON"""
import sys, json, re
OUTB = sys.argv[1]; sys.argv = ['s97', 'none', '/dev/null']; src = open('scripts/s97_join_test.py').read().split("\nres = {}\n")[0]; exec(src)
GU = re.compile(r'c[ktpf]h|ch|sh|[a-z]'); g1 = lambda w: (GU.findall(w) or ['?'])[0]; g2 = lambda w: ''.join(GU.findall(w)[:2]); gl = lambda w: (GU.findall(w) or ['?'])[-1]
res = {}; D = Data(ALL, ('A', 'B')); base = [D.U['B'], dum([x['l2'] for x in ALL], 30), dum([x['r2'] for x in ALL], 30)]; rng = np.random.default_rng(7)
pj, pr = propensity('J')[0], propensity('Jrev')[0]; DR = [(draw(D, pj, rng), draw(D, pr, rng)) for _ in range(200)]
VAR = {'V0 two-glyph contact control (as T15)': [],
       'V1 + first glyph of the left vord': [dum([g1(x['L']) for x in ALL], 30)],
       'V1b + first two glyphs of the left vord': [dum([g1(x['L']) for x in ALL], 30), dum([g2(x['L']) for x in ALL], 30)],
       'V1c + first glyph of the left vord and last glyph of the right vord': [dum([g1(x['L']) for x in ALL], 30), dum([gl(x['R']) for x in ALL], 30)],
       'V2 + identity of both vords (20 breaks or more)': [dum([x['L'] for x in ALL], 20), dum([x['R'] for x in ALL], 20)],
       'V3 + first glyph of the left vord + identity of both vords': [dum([g1(x['L']) for x in ALL], 30), dum([x['L'] for x in ALL], 20), dum([x['R'] for x in ALL], 20)]}
for nm, extra in VAR.items():
    D.U['B'] = basis(np.column_stack(base + extra)); K0 = [D.stepB(a, b) for a, b in DR]; b = D.stepB(D.J, D.Jrev); od = float(np.mean([k['diff'] for k in K0])); orv = float(np.mean([k['b_rev'] for k in K0])); oj = float(np.mean([k['b'] for k in K0])); sdn = float(np.std([k['diff'] for k in K0]))
    r = dict(columns=int(D.U['B'].shape[1]), J_excess=round(b['b'] - oj, 4), se_J=round(b['se'], 4), reversed_excess=round(b['b_rev'] - orv, 4), se_reversed=round(b['se_rev'], 4), contrast_excess=round(b['diff'] - od, 4), se=round(b['se_diff'], 4), ratio=round((b['diff'] - od) / b['se_diff'], 1), surrogate_sd=round(sdn, 4))
    c = r['contrast_excess']; r['reading'] = 'SUPPORTED' if (c > -0.045 and abs(c) < 2 * r['se']) else 'WRONG' if (c <= -0.07 and abs(c) >= 3 * r['se']) else 'PARTLY'; res[nm] = r; print(nm, r)
# descriptive: first glyph of the left vord among joinable, reversed and other breaks
def comp(sel):
    R = [x for x in ALL if sel(x)]; c = collections.Counter(g1(x['L']) for x in R); n = len(R); return dict(breaks=n, shares={k: round(v / n, 3) for k, v in c.most_common(8)}, bench=round(sum(v for k, v in c.items() if k in ('ch', 'sh')) / n, 3), q_o_d=round(sum(v for k, v in c.items() if k in ('q', 'o', 'd')) / n, 3), top_left_vords=[(w, k) for w, k in collections.Counter(x['L'] for x in R).most_common(8)])
res['first glyph of the left vord'] = {'joinable (J)': comp(lambda x: x['J'] == 1), 'reversed (Jrev)': comp(lambda x: x['Jrev'] == 1 and x['J'] == 0), 'neither': comp(lambda x: x['J'] == 0 and x['Jrev'] == 0)}
for k, v in res['first glyph of the left vord'].items(): print(k, v)
json.dump(res, open(OUTB, 'w'), indent=1)
