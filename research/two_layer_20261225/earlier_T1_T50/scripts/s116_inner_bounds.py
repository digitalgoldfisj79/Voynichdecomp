"""T17 bounds, registered after the real run.  Usage: python3 -I s116_inner_bounds.py OUTJSON"""
import sys
OUTB = sys.argv[1]; sys.argv = ['s115', 'none', '0.03', '0.10', '/dev/null']; exec(open('scripts/s115_inner_test.py').read()); SIZE, BOUND = 0.03, 0.10
res = {}; rng = np.random.default_rng(1750); R = subset(TESTSET)
# B1 mapping check
seen = {}; 
for x in R:
    if x['word'] in ('daiin', 'chol', 'otchy', 'okaiin', 'chor', 'qokol') and (x['word'], x['i']) not in seen: seen[(x['word'], x['i'])] = (x['a'] + '|' + x['b'], x['c'])
res['B1 cut shares of six vords'] = {w: [seen[(w, i)] for i in sorted(i for (w2, i) in seen if w2 == w)] for w in ('daiin', 'chol', 'otchy', 'okaiin', 'chor', 'qokol')}; print('B1', res['B1 cut shares of six vords'])
# B2 boxes with at least one gap
gb = {(x['f'], x['box']) for x in R if x['sep']}; R2 = [x for x in R if (x['f'], x['box']) in gb]; res['B2 boxes with at least one gap'] = dict(junctions=len(R2), boxes=len(gb), boxes_all=len({(x['f'], x['box']) for x in R}), **test(Model(R2, 'P'), Cells(R2), np.array([x['c'] for x in R2]), rng, 1000)); print('B2', res['B2 boxes with at least one gap'])
# B3 unanimous junctions
R3 = [x for x in R if x['c'] in (0.0, 1.0)]; res['B3 junctions where the trees are unanimous'] = dict(junctions=len(R3), every_tree=sum(1 for x in R3 if x['c'] == 1.0), **test(Model(R3, 'P'), Cells(R3), np.array([x['c'] for x in R3]), rng, 1000)); print('B3', res['B3 junctions where the trees are unanimous'])
# B4 the first and the second junction, pair by pair
def bypair(rows):
    g = collections.defaultdict(lambda: [[0, 0], [0, 0]])
    for x in rows:
        k = 1 if x['c'] >= 0.8 else 0 if x['c'] <= 0.2 else None
        if k is not None: g[(x['a'], x['b'])][k][0] += 1; g[(x['a'], x['b'])][k][1] += x['sep']
    num = den = 0.0; n = 0
    for v in g.values():
        if v[0][0] >= 10 and v[1][0] >= 10: wt = 1 / (1 / v[0][0] + 1 / v[1][0]); num += wt * (v[1][1] / v[1][0] - v[0][1] / v[0][0]); den += wt; n += 1
    return (num / den if den else float('nan')), n
for j in (1, 2):
    Rj = [x for x in R if x['pos_s'] == j]; cut = [x for x in Rj if x['c'] >= 0.8]; not_ = [x for x in Rj if x['c'] <= 0.2]; d, npairs = bypair(Rj); types = sorted({x['word'] for x in Rj}); byt = collections.defaultdict(list); [byt[x['word']].append(x) for x in Rj]; bs = []
    for _ in range(500):
        samp = [x for w in rng.choice(types, len(types)) for x in byt[w]]; bs.append(bypair(samp)[0])
    se = float(np.nanstd(bs)); res[f'B4 junction {j} of the vord'] = dict(cut=dict(junctions=len(cut), separated_share=round(float(np.mean([x['sep'] for x in cut])), 4)), not_cut=dict(junctions=len(not_), separated_share=round(float(np.mean([x['sep'] for x in not_])), 4)), pairs_with_both=npairs, difference_within_glyph_pair=round(d, 4), se=round(se, 4), ratio=round(d / se, 1)); print('B4', j, res[f'B4 junction {j} of the vord'])
json.dump(res, open(OUTB, 'w'), indent=1)
