"""T15 bound, added after the real run: (i) J against the reversed-order label with a two-glyph contact control; (ii) gap after and before the commonest vords
(residuals from the layout model).  Usage: python3 -I s99_order_bound.py OUTJSON"""
import sys, json
OUTB = sys.argv[1]; sys.argv = ['s97', 'none', '/dev/null']; src = open('scripts/s97_join_test.py').read().split("\nres = {}\n")[0]; exec(src)
res = {}; D = Data(ALL, ('A', 'B')); lay_plus = np.column_stack([D.U['B'], dum([x['l2'] for x in ALL], 30), dum([x['r2'] for x in ALL], 30)]); D.U['B'] = basis(lay_plus); rng = np.random.default_rng(7)
pj, pr = propensity('J')[0], propensity('Jrev')[0]; K0 = [D.stepB(draw(D, pj, rng), draw(D, pr, rng)) for _ in range(200)]; b = D.stepB(D.J, D.Jrev); od = float(np.mean([k['diff'] for k in K0])); orv = float(np.mean([k['b_rev'] for k in K0])); oj = float(np.mean([k['b'] for k in K0]))
res['order contrast, two-glyph contact control'] = dict(b_J=round(b['b'], 4), J_excess=round(b['b'] - oj, 4), se_J=round(b['se'], 4), b_reversed=round(b['b_rev'], 4), reversed_excess=round(b['b_rev'] - orv, 4), se_reversed=round(b['se_rev'], 4), contrast_excess=round(b['diff'] - od, 4), se=round(b['se_diff'], 4), ratio=round((b['diff'] - od) / b['se_diff'], 1)); print(res['order contrast, two-glyph contact control'])
D2 = Data(ALL, ('A',)); r = D2.res('A', D2.y); L = collections.defaultdict(list); R = collections.defaultdict(list)
for x, v in zip(ALL, r): L[x['L']].append(v); R[x['R']].append(v)
tab = []
for w in sorted(set(L) & set(R), key=lambda w: -(len(L[w]) + len(R[w]))):
    if len(L[w]) >= 40 and len(R[w]) >= 40: a, c = np.array(L[w]), np.array(R[w]); tab.append([w, len(a), round(float(a.mean()), 3), round(float(a.std() / math.sqrt(len(a))), 3), len(c), round(float(c.mean()), 3), round(float(c.std() / math.sqrt(len(c))), 3), round(float(a.mean() - c.mean()), 3)])
res['gap after and before the commonest vords (layout residuals)'] = tab[:24]; print('vord | n as left vord, gap after (SE) | n as right vord, gap before (SE) | after minus before')
for t in tab[:24]: print(f"  {t[0]:9s} {t[1]:4d} {t[2]:+.3f} ({t[3]:.3f}) | {t[4]:4d} {t[5]:+.3f} ({t[6]:.3f}) | {t[7]:+.3f}")
json.dump(res, open(OUTB, 'w'), indent=1)
