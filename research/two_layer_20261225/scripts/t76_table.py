"""T76/T77 table. args: tag, base arm, test arm, arms..."""
import sys, pickle, csv, re, numpy as np
B = '/home/claude/fresh_20261223/'; tag, a, b, *arms = sys.argv[1:]
R = {k: pickle.load(open(B + f'work/{tag}_{k}.pkl', 'rb')) for k in arms}; D = {m[0]: (float(m[1]), float(m[2])) for m in re.findall(r'(\S+)\s+([\d.]+) \(SD ([\d.]+)', open(B + f'work/{tag}_distance.txt').read())}
KS = ['different vords in all', 'types seen once', 'commonest vord', '70 commonest vords', 'different per 1,000', 'place in line, first glyph', 'last glyph to next first', 'paragraph opens with tall sign', 'same vord twice running', 'long-range slope']
MS = [4401, .687, .0218, .434, .495, .135, .258, .86, None, .695]
f = lambda k, r: (np.mean([x[r] for x in R[k]]), np.std([x[r] for x in R[k]], ddof=1))
w = csv.writer(open(B + f'{tag.upper()}_results_table.csv', 'w')); w.writerow(['source', 'read back', 'cells', '42 measures same pages', 'SD'] + [x for k in KS for x in (k, 'SD')]); w.writerow(['manuscript', '', '', 0, ''] + [x for m in MS for x in ('' if m is None else m, '')])
for k in arms: w.writerow([k, round(f(k, 'read back')[0], 4), round(f(k, 'cells')[0]), *D[k]] + [round(x, 4) for r in KS for x in f(k, r)])
def line(n, x, y, m=None): s = (x[1] ** 2 + y[1] ** 2) ** .5; print(f"{n:32s} {a} {x[0]:.4f} ({x[1]:.4f})  {b} {y[0]:.4f} ({y[1]:.4f})  diff {y[0]-x[0]:+.4f} ratio {abs(y[0]-x[0])/s:.1f}  ms {m}")
line('42 measures', D[a], D[b], 0)
for r, m in zip(KS, MS): line(r, f(a, r), f(b, r), m)
print('\nratios against', a)
for k in arms: print(f"{k:16s}", ' '.join(f"{abs(p[0]-q[0])/((p[1]**2+q[1]**2)**.5):.1f}" for p, q in [(D[k], D[a])] + [(f(k, r), f(a, r)) for r in KS[:8]]))
