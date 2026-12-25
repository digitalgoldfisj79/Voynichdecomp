"""T28 closing checks (a) to (g).  Usage: python3 s165_checks.py"""
import json, pickle, collections, statistics as st, math, sys, os, numpy as np
sys.path.insert(0, 'scripts'); os.chdir('/home/claude'); import s155_slope_lib as Q
R = json.load(open('work/T28_bounds.json')); BY = {o['text']: o for o in R}; S0 = {o['text']: o for o in json.load(open('work/T28_slopes.json'))}; D = pickle.load(open('work/T28_texts.pkl', 'rb'))['T']; BR = pickle.load(open('work/T28_broken.pkl', 'rb')); HA = pickle.load(open('work/T28_herbalA.pkl', 'rb'))
src = open('scripts/s161_bounds.py').read().split("LINEGROUPS =")[0]; ns = {}; exec(compile(src, 's161', 'exec'), ns); enc, place = ns['enc'], ns['place']
print('(b, c) as the scribe wrote them:'); [print(f"   {k:32s} {S0[k]['title'][:46]:46s} first {S0[k]['first']['effect']:+.4f} ({S0[k]['first']['null_sd']:.4f}; {S0[k]['first']['z']:.1f} SD)  length {S0[k]['length']['effect']:+.4f}") for k in ('ReM M539', 'ReF F116', 'GEO two-column prose 1432', 'GEO Judocus prose 1418', 'GEO Judocus prose 1425', 'GEO Macer, verse herbal')]
print('(a) line ends in prose, last letter, broken words left broken against rejoined:')
pr = [o['text'] for o in R if o['group'] == 'prose' and o['text'] in BR]; a, b, s1, s2 = [], [], [], []
for k in pr:
    for lines, e, s in (([l for bl in D[k]['blocks'] for l in bl], a, s1), ([l for bl in BR[k] for l in bl], b, s2)):
        ln = np.array([len(l) for l in lines], dtype=np.int32); c, K = enc(lines, lambda w: w[-1]); e.append(place(c, K, ln, 4, 60)['e']); c, K = enc(lines, lambda w: w[0]); s.append(place(c, K, ln, 3, 60)['e'])
h = [o for o in R if o['group'] == 'HERBAL A'][0]; print(f"   {len(pr)} texts: line end median {st.median(a):.4f} (at or above herbal A's {h['line end']['e']:.4f}: {sum(x >= h['line end']['e'] for x in a)}) broken; {st.median(b):.4f} ({sum(x >= h['line end']['e'] for x in b)}) rejoined | line start median {st.median(s1):.4f} (max {max(s1):.4f}) broken; {st.median(s2):.4f} (max {max(s2):.4f}) rejoined")
print('(d) difference in written width between lines 1, 2, 3 and 5 apart (letters or glyph units; median):')
def steps(blocks, wid): return [st.median(math.exp(abs(math.log(wid(b[i]) / wid(b[i + d])))) - 1 for b in blocks for i in range(len(b) - d) if b[i] and b[i + d]) for d in (1, 2, 3, 5)]
WL = lambda l: sum(map(len, l)) + len(l) - 1
for g in ('verse by the line', 'prose', 'records'):
    x = [steps(D[o['text']]['blocks'], WL) for o in R if o['group'] == g and o['text'] in D]; print(f"   {g:20s} " + ' '.join(f'{st.median(c):.1%}' for c in zip(*x)))
s2 = open('scripts/s147_row_test.py').read().split("rg = np.random.default_rng(20262600")[0]; n2 = {'__name__': 'R'}; sys.argv = ['x', 'real']; exec(compile(s2, 's147', 'exec'), n2); U = n2['U']; rows = n2['herbalA'](); pg = collections.OrderedDict()
for i, (p, f, w) in enumerate(rows):
    if i + 1 < len(rows) and rows[i + 1][0] == p and not rows[i + 1][1]: pg.setdefault(p, []).append(w)
print('   herbal A             ' + ' '.join(f'{x:.1%}' for x in steps(list(pg.values()), lambda l: sum(len(U(w)) for w in l) + len(l) - 1)), '(paragraph-last lines left out)')
print('(e) words that lead and trail inside the line (second place against last but one; lines of five or more; words seen 40 times or more there):')
for k in ('ENI Enikel Weltchronik 1397', 'GEO Macer, verse herbal', 'ReF F281', 'ReM M539 | clauses'):
    lines = [l for b in D[k]['blocks'] for l in b] if k in D else pickle.load(open('work/T28_clauses.pkl', 'rb'))[k.split(' | ')[0]]['lines']; lines = [l for l in lines if len(l) >= 5]; e = collections.Counter(l[1] for l in lines); z = collections.Counter(l[-2] for l in lines); m = 40 if len(lines) > 1500 else 12; c = sorted(((e[w] - z[w]) / (e[w] + z[w]), w, e[w], z[w]) for w in set(e) | set(z) if e[w] + z[w] >= m); print(f'   {k}: early', ', '.join(f'{w} {x}:{y}' for _, w, x, y in c[::-1][:8]), '| late', ', '.join(f'{w} {x}:{y}' for _, w, x, y in c[:8]))
    f = collections.Counter(l[1][0] for l in lines); g = collections.Counter(l[-2][0] for l in lines); n = len(lines); print('      first letters, share at second place against last but one:', ', '.join(f'{x} {f[x] / n:.0%}:{g[x] / n:.0%}' for x, _ in (f + g).most_common(7)))
print('(f) prose that leans most: share of lines opening with item, jtem or it'); [print(f"   {k:10s} {D[k]['title'][:44]:44s} slope {BY[k]['slope']['e']:+.4f}  item lines {sum(l[0] in ('item', 'jtem', 'ytem', 'it', 'jt', 'jte', 'ite') for b in D[k]['blocks'] for l in b if l) / D[k]['n_lines']:.1%}") for k in sorted((o['text'] for o in R if o['group'] == 'prose' and o['text'] in D), key=lambda k: -BY[k]['slope']['e'])[:6]]
print('(g) the two "written on" verse texts that lean: does the rhyme fall inside the line?'); e2 = lambda w: w.replace('v', 'u').replace('y', 'i').replace('j', 'i')[-2:]
for k in ('ReF F219', 'ReF F096', 'ReF F246', 'ReF F027'):
    L = [l for b in D[k]['blocks'] for l in b if len(l) >= 5]; ends = collections.Counter(e2(l[-1]) for l in L); n = len(L); ch = sum(v * v for v in ends.values()) / n / n; best = max(((sum(e2(l[-1]) == e2(l[-1 - j]) for l in L if len(l) > j + 1) / n), j) for j in range(2, 9)); print(f"   {k} {D[k]['title'][:36]:36s} slope {BY[k]['slope']['e']:+.4f} best match of the line's last word with a word {best[1]} places before it {best[0]:.1%} (chance about {ch:.1%}) | e.g. {' '.join(L[40])} / {' '.join(L[41])}")
