import sys, random, pickle, csv, collections, numpy as np
sys.path.insert(0, '/home/claude/fresh_20261223/scripts')
from t58_split import *
H = pickle.load(open('/home/claude/fresh_20261223/work/t58_held.pkl', 'rb')); pages = parse(); A, B = halves_B(); L = layout(pages, sorted(A + B, key=fkey)); real = [w for _, ls in L for _, l in ls for w in l]; blt = [w for pg in H['B herbal']['sample']['SPLIT (K2, S11)'] for l in pg for w in l]
def sq(ws): return [x for w in ws for x in glyphs(w) + ['_']]
def bgc(ws): s = sq(ws); c = collections.Counter(zip(s, s[1:])); n = len(s) - 1; return {k: v / n for k, v in c.items()}
r, b = bgc(real), bgc(blt); print('largest two-glyph differences, build minus manuscript, per 100 sequences:', [(''.join(k), round(100 * (b.get(k, 0) - r.get(k, 0)), 2)) for k in sorted(set(r) | set(b), key=lambda k: -abs(b.get(k, 0) - r.get(k, 0)))[:12]])
sg = lambda ws: collections.Counter(split(w)[1] for w in ws if split(w)[1]); a, c = sg(real), sg(blt); na, nc = sum(a.values()), sum(c.values()); print('signs, manuscript top 8', [(k, round(100 * v / na, 1)) for k, v in a.most_common(8)]); print('signs, build top 8', [(k, round(100 * v / nc, 1)) for k, v in c.most_common(8)])
print('share of the three commonest signs: manuscript %.1f%%, build %.1f%%; ten: %.1f%%, %.1f%%' % tuple(100 * x for x in (sum(v for _, v in a.most_common(3)) / na, sum(v for _, v in c.most_common(3)) / nc, sum(v for _, v in a.most_common(10)) / na, sum(v for _, v in c.most_common(10)) / nc)))
jab = [said_pages(f'T41__build_jab_{i}.said.txt') for i in range(5)]; jba = [said_pages(f'T41__build_jba_{i}.said.txt') for i in range(5)]
l1, l2 = leaves2([x for x in layout(pages, A)], props_of(jab + jba), 'K2', 'S11'); w = csv.writer(open('T58_leaf1_list.csv', 'w')); w.writerow(['property', 'sign']); w.writerows(l1.items())
w = csv.writer(open('T58_leaf2_fronts.csv', 'w')); w.writerow(['where you are', 'sign begins with'] + [f'dice total {t}' for t in range(2, 13)]); nm = {'para': 'paragraph start', 'line': 'line start', 'other': 'after anything else'}
for (rw, q), row in l2.items(): w.writerow([nm.get(rw, 'after -' + rw), 'e' if q == 'e' else 'a, o or y'] + [row[(t,)] or '(none)' for t in range(2, 13)])
print(open('T58_leaf2_fronts.csv').read()); print({k: l1[k] for k in ('part/seed', 'part/leaf', 'part/flower', 'med/head')})
