import pickle, re, csv, numpy as np
B = '/home/claude/fresh_20261223/'; N = 'silvatico verse gart herbal1511 latin'.split(); A = N + [n + '+own' for n in N]
R = {k: pickle.load(open(B + f'work/t79_{k}.pkl', 'rb')) for k in A}; D = {m[0]: (float(m[1]), float(m[2])) for m in re.findall(r'(\S+)\s+([\d.]+) \(SD ([\d.]+)', open(B + 'work/t79_distance.txt').read())}
f = lambda k, r: D[k] if r == '42' else (np.mean([x[r] for x in R[k]]), np.std([x[r] for x in R[k]], ddof=1)); V = 'different vords in all'; M = {'42': 0, V: 4401, 'types seen once': .687, 'commonest vord': .0218, '70 commonest vords': .434, 'different per 1,000': .495, 'place in line, first glyph': .135, 'last glyph to next first': .258, 'paragraph opens with tall sign': .86}
def line(r, a, b): x, y = f(a, r), f(b, r); s = (x[1] ** 2 + y[1] ** 2) ** .5; return f"{b} - {a}: {y[0]:.4g} ({y[1]:.2g}) v {x[0]:.4g} ({x[1]:.2g}) diff {y[0]-x[0]:+.4g} SD {s:.2g} ratio {abs(y[0]-x[0])/s:.1f}"
for h in ('gart', 'herbal1511'):
    g = [np.mean([f(s + o, V)[0] for s in ('silvatico', 'verse')]) - f(h + o, V)[0] for o in ('', '+own')]; print(f"{h}: gap old list {g[0]:.0f}, own lists {g[1]:.0f} = {g[1]/g[0]:.0%} of it"); [print('   ', line(V, s + '+own', h + '+own')) for s in ('silvatico', 'verse')]
print(); [print(r, 'ms', m, '|', line(r, 'latin', 'latin+own')) for r, m in M.items()]
print(); [print('42', line('42', 'latin' + o, h + o)) for o in ('', '+own') for h in N[:4]]
for r in ('different per 1,000', '70 commonest vords', 'commonest vord', 'last glyph to next first', 'place in line, first glyph'): print(r, {k: round(float(f(k, r)[0]), 4) for k in A})
w = csv.writer(open(B + 'T79_results_table.csv', 'w')); w.writerow(['source', 'list'] + [x for r in M for x in (r if r != '42' else '42 measures same pages', 'SD')]); w.writerow(['manuscript', ''] + [x for m in M.values() for x in (m, '')])
for k in A: w.writerow([k.split('+')[0], 'own 104' if '+' in k else 'old 104'] + [round(float(x), 4) for r in M for x in f(k, r)])
