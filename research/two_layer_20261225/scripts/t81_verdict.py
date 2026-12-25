import pickle, re, csv, numpy as np
B = '/home/claude/fresh_20261223/'; A = 'L104_5 L104_4 L150_5 L150_4'.split(); R = {k: pickle.load(open(B + f'work/t81_{k}.pkl', 'rb')) for k in A}; D = {m[0]: (float(m[1]), float(m[2])) for m in re.findall(r'(\S+)\s+([\d.]+) \(SD ([\d.]+)', open(B + 'work/t81_distance.txt').read())}
f = lambda k, r: D[k] if r == '42' else (np.mean([x[r] for x in R[k]]), np.std([x[r] for x in R[k]], ddof=1))
M = {'42': 0, 'different vords in all': 4401, 'types seen once': .687, 'commonest vord': .0218, '70 commonest vords': .434, 'different per 1,000': .495, 'place in line, first glyph': .135, 'last glyph to next first': .258, 'paragraph opens with tall sign': .86, 'character entropy': 3.859, 'conditional entropy': 1.925, 'mean type length': 5.62, 'long-range slope': .695, 'cells': None, 'usual share': None}
for r, m in M.items():
    x = f('L104_5', r); print(f"{r:32s} ms {m} | L104_5 {x[0]:.4g} ({x[1]:.2g}) | " + ' | '.join(f"{k} {f(k, r)[0]:.4g} ({f(k, r)[1]:.2g}) ratio {abs(f(k, r)[0]-x[0])/max((x[1]**2+f(k, r)[1]**2)**.5, 1e-9):.1f}" for k in A[1:]))
w = csv.writer(open(B + 'T81_results_table.csv', 'w')); w.writerow(['list'] + [x for r in M for x in (r if r != '42' else '42 measures same pages', 'SD')]); w.writerow(['manuscript'] + [x for m in M.values() for x in ('' if m is None else m, '')])
for k in A: w.writerow([k] + [round(float(x), 4) for r in M for x in f(k, r)])
