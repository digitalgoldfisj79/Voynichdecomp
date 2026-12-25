"""T17 follow-up: the cut share split into first junction and later junctions, inside the registered models.  Usage: python3 -I s117_first_junction.py OUTJSON"""
import sys
OUTB = sys.argv[1]; sys.argv = ['s115', 'none', '0.03', '0.10', '/dev/null']; exec(open('scripts/s115_inner_test.py').read())
res = {}; R = subset(TESTSET); c = np.array([x['c'] for x in R]); first = np.array([x['pos_s'] == 1 for x in R]); Z = np.column_stack([c * first, c * ~first])
for k, nm in (('M1', 'same page, same two glyphs'), ('M3', 'same page, same two glyphs at the same place'), ('P', 'same written word, same two glyphs at the same place'), ('N', 'P with the glyph on either side fixed')):
    M = Model(R, k); b, V = M.coefm(Z); res[nm] = dict(first_junction=[round(float(b[0]), 4), round(float(math.sqrt(V[0, 0])), 4), round(float(b[0] / math.sqrt(V[0, 0])), 1)], later_junctions=[round(float(b[1]), 4), round(float(math.sqrt(V[1, 1])), 4), round(float(b[1] / math.sqrt(V[1, 1])), 1)], sd_of_cut_share_left_first=round(float(M.rs(Z[:, 0]).std()), 4)); print(nm, res[nm])
g = collections.defaultdict(lambda: [[0, 0], [0, 0]])
for x in R:
    if x['pos_s'] != 1: continue
    k = 1 if x['c'] >= 0.8 else 0 if x['c'] <= 0.2 else None
    if k is not None: g[(x['a'], x['b'])][k][0] += 1; g[(x['a'], x['b'])][k][1] += x['sep']
res['first junction, pairs with 10 of each kind (not cut: n, share; cut: n, share)'] = {f'{a}|{b}': [v[0][0], round(v[0][1] / v[0][0], 3), v[1][0], round(v[1][1] / v[1][0], 3)] for (a, b), v in g.items() if v[0][0] >= 10 and v[1][0] >= 10}; print(res['first junction, pairs with 10 of each kind (not cut: n, share; cut: n, share)'])
ex = collections.defaultdict(collections.Counter)
for x in R:
    if x['pos_s'] == 1 and (x['a'], x['b']) in (('ch', 'o'), ('d', 'a'), ('sh', 'o'), ('o', 'k'), ('ch', 'e'), ('o', 't')) and x['c'] <= 0.2: ex[x['a'] + '|' + x['b']][x['word']] += 1
res['vords where the first junction is NOT cut (commonest)'] = {k: v.most_common(6) for k, v in ex.items()}; print(res['vords where the first junction is NOT cut (commonest)'])
json.dump(res, open(OUTB, 'w'), indent=1)
