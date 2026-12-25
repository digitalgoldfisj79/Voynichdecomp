"""Checks on T30 and T31 by a second route, and the tables.  Usage: python3 s190_checks.py"""
import sys, csv; sys.argv = ['x', 'none']; exec(compile(open('/home/claude/scripts/s178_depth.py').read().rsplit("if __name__ ==", 1)[0], 's178', 'exec'), globals())
from s179_stretches import stretches
os.makedirs('out/one_rule', exist_ok=True); L = herbal('ZLZB'); I = [(pg, ws[i - 1][-1], ws[i][0]) for pg, ws in L for i in range(1, len(ws) - 1)]
# 1. exact expectation of ch/sh at the 2nd place under the one rule, no simulation: average over real first vords of P(ch or sh | its last glyph) on other pages
by = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0])); al = collections.defaultdict(lambda: [0, 0])
for pg, a, b in I: x = by[pg][a]; x[0] += b in BENCH; x[1] += 1; y = al[a]; y[0] += b in BENCH; y[1] += 1
e = []; r = []
for pg, ws in L:
    if len(ws) < 5: continue
    a = ws[0][-1]; n = al[a][1] - by[pg][a][1]
    if n >= 5: e.append((al[a][0] - by[pg][a][0]) / n)
    r.append(ws[1][0] in BENCH)
R = json.load(open('work/T30_real.json')); print(f'ch/sh at the 2nd place under the one rule: exact {np.mean(e):.1%}, simulated {R["ZLZB"]["A"]["lead"][0]:.1%}; real {np.mean(r):.1%} (file {R["ZLZB"]["lead"][0]:.1%})')
# 2. the join with and without the doubtful spaces, by the measure used in T25 to T30
sys.argv = ['x', 'none']; src = open('scripts/s187_join_bounds.py').read().rsplit("if __name__ ==", 1)[0]; G = {}; exec(compile(src, 's187', 'exec'), G); J = [a for a in G['junctions']('ZL') if not a[6] and not a[7] and a[5] != '|']
def mi(P, nsh=200):
    rg = np.random.default_rng(1); a = np.unique([p[0] for p in P], return_inverse=True)[1]; b = np.unique([p[1] for p in P], return_inverse=True)[1]
    def m(x, y): c = np.zeros((a.max() + 1, b.max() + 1)); np.add.at(c, (x, y), 1); p = c / c.sum(); q = p.sum(1, keepdims=True) * p.sum(0, keepdims=True); k = p > 0; return float((p[k] * np.log2(p[k] / q[k])).sum())
    s = [m(a, rg.permutation(b)) for _ in range(nsh)]; return m(a, b) - np.mean(s), np.std(s)
D = {}
for nm, P in (('all spaces', J), ('plain spaces', [a for a in J if a[5] == '.']), ('doubtful spaces', [a for a in J if a[5] == ','])): v = mi([(a[3], a[4]) for a in P]); D[nm] = [float(v[0]), float(v[1]), len(P)]; print(f'   join, {nm}: {v[0]:.3f} bits above shuffles (SD {v[1]:.4f}, {len(P)} pairs)')
json.dump(D, open('work/T31b_join_plain.json', 'w'))
# 3. tables
W = lambda p, h, rows: csv.writer(open(p, 'w', newline='')).writerows([h] + rows); NM = {'0': 'no memory', 'A': 'last glyph (the one rule)', 'B': 'first and last glyph', 'C': 'whole last vord', 'D': 'first and last glyphs of the last two vords'}
W('out/one_rule/T30_one_rule.csv', ['memory', 'text', 'slope mean of 500', 'SD', '2.5%', '97.5%', 'real slope', 'share explained', 'fall in ch/sh 2nd to 5th', 'SD', 'real fall'], [[NM[k], t, *(round(R[t][k][x], 4) for x in ('mean', 'sd', 'lo', 'hi')), round(R[t]['real'], 4), round(R[t][k]['S'], 3), *(round(z, 3) for z in R[t][k]['fall']), round(R[t]['lead'][0] - R[t]['lead'][3], 3)] for t in R for k in NM])
W('out/one_rule/T30_by_place.csv', ['text', 'opening', 'source', *PL], [[t, o, s, *(round(100 * x, 1) for x in v)] for t in R for o, key in (('ch or sh', 'lead'), ('d', 'trail')) for s, v in (('herbal A', R[t][key]), ('one rule', R[t]['A'][key]), ('last two vords', R[t]['D'][key]))])
V = json.load(open('work/T30_verse.json')); W('out/one_rule/T30_period_texts.csv', ['text (one verse or entry a line)', 'slope', 'share made by last letter to next first letter', 'share made by first and last letter'], [[k, round(r_, 4), round(a, 3), round(b, 3)] for k, r_, a, b, *_ in sorted(V, key=lambda x: -x[2])])
Q = json.load(open('work/T30_depth.json')); W('out/one_rule/T30_depth.csv', ['text', 'interior places the writer knows', 'slope', 'SD', 'share'], [[t, d, round(m, 4), round(s, 4), round(m / Q[t]['real'], 2)] for t in Q for d, m, s in Q[t]['depth']])
F = json.load(open('work/T31_final.json')); KN = ('ch', 'sh', 'd', 'o', 'q', 'y', 's', 'k t p f', 'fused gallows', 'other'); W('out/one_rule/T31_after_the_plant.csv', ['text', 'reading', 'vords', 'weight (0 carries on, 1 starts again)', 'SE', '95% low', '95% high', '2nd vord', 'SE', '3rd on', 'SE'], [[t, n, F[t][n]['scored'], *(round(F[t][n][x], 2) for x in ('cal', 'se', 'lo', 'hi')), *(round(z, 2) for p in F[t][n]['parts'].values() for z in p[1:])] for t in F for n in ('whole build', 'plain first glyph')])
W('out/one_rule/T31_first_glyphs.csv', ['text', 'first glyph', 'seen after the drawing', 'if the count carries on', 'if it starts again'], [[t, KN[k], *(round(100 * F[t][x][k], 1) for x in ('seen', 'carry', 'restart'))] for t in F for k in range(10)])
for t in F: s, c, f_ = (F[t][x] for x in ('seen', 'carry', 'restart')); print(f'   {t}: ch or sh after the drawing {s[0] + s[1]:.0%}; carries on {c[0] + c[1]:.0%}; starts again {f_[0] + f_[1]:.0%} | d- {s[2]:.0%}; {c[2]:.0%}; {f_[2]:.0%}')
B = json.load(open('work/T31b.json')); X = json.load(open('work/T31b_bounds.json')); rows = [[t, n, *(round(z, 3) if isinstance(z, float) else z for z in B[t][n])] for t in B for n in ('plain spaces', 'doubtful spaces', 'across a drawing') if n in B[t]]; rows += [[t, 'matched check: ' + n, round(B[t][n]['kept'], 3), round(B[t][n]['se'], 3), B[t][n]['pairs'], 'same glyphs at plain spaces', round(B[t][n]['matched'], 3), round(B[t][n]['matched_sd'], 3)] for t in B for n in ('drawings', 'line breaks')]; W('out/one_rule/T31b_join.csv', ['text', 'where', 'join, bits a pair', 'SE', 'pairs', 'compared with', 'its join', 'SD'], rows)
W('out/one_rule/T31b_join_by_width.csv', ['set', 'breaks', 'width narrow', 'middle', 'wide', 'join narrow', 'middle', 'wide', 'SE narrow', 'middle', 'wide', 'wide keeps of narrow', 'of the rest'], [[n, v['n'], *(round(z, 2) for z in v['width']), *(round(z, 3) for z in v['join']), *(round(z, 3) for z in v['se']), round(v['keeps'], 2), round(v['keeps_near'], 2)] for n, v in X.items()])
print('period texts: median share A', round(float(np.median([v[2] for v in V])), 2), 'range', round(min(v[2] for v in V), 2), round(max(v[2] for v in V), 2), 'n', len(V)); print(os.listdir('out/one_rule'))
