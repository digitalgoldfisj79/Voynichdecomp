import csv, collections, pickle, numpy as np
B = '/home/claude/fresh_20261223/'; G = B + 'ext_naibbe/repo/figure_utils/gaskell_bowern_2022/'; rd = lambda p: {r['text']: r for r in csv.DictReader(open(p, encoding='utf-8', errors='replace'))}
enc = rd(G + 'results/metrics_enciphered.csv'); K = [k for k in next(iter(enc.values())) if k != 'text']; v = lambda r: np.array([float(r[k]) for k in K]); sd = np.array([v(r) for r in enc.values()]).std(0, ddof=1)
new = {**rd(B + 'work/t84_42/r0/metrics.csv'), **rd(B + 'work/t84_42/r1/metrics.csv')}; g = collections.defaultdict(list); [g[t.split(' - ')[0]].append(v(r) / sd) for t, r in new.items()]
rows = ['42', 'different vords in all', 'types seen once', 'commonest vord', '70 commonest vords', 'different per 1,000', 'conditional entropy', 'place in line, first glyph', 'last glyph to next first', 'paragraph opens with tall sign', 'same vord twice running', 'long-range slope', 'page drift', 'read back', 'cells']
w = csv.writer(open(B + 'T84_results_table.csv', 'w')); w.writerow(['pages', 'items fixed'] + [x for r in rows for x in (r if r != '42' else '42 measures same pages', 'SD')])
for pg in 'BA':
    ms = pickle.load(open(B + f'work/t84_ms{pg}.pkl', 'rb')); M = g[f'manuscript{pg}'][0]; R = {k: pickle.load(open(B + f'work/t84_{pg}_{k}.pkl', 'rb')) for k in '013'}; D = {k: [float(np.sqrt(((x - M) ** 2).sum())) for x in g[f'{pg}_fix{k}']] for k in '013'}
    f = lambda k, r: (np.mean(D[k]), np.std(D[k], ddof=1)) if r == '42' else (np.mean([x[r] for x in R[k]]), np.std([x[r] for x in R[k]], ddof=1)); print('\n' + {'B': 'LANGUAGE B', 'A': 'HERBAL A'}[pg]); w.writerow([pg, 'manuscript'] + [x for r in rows for x in (0 if r == '42' else round(float(ms[r]), 4) if r in ms else '', '')])
    for k in '013': w.writerow([pg, k] + [round(float(x), 4) for r in rows for x in f(k, r)])
    for r in rows[:-2]:
        a, b = f('0', r), f('1', r); s = (a[1] ** 2 + b[1] ** 2) ** .5; m = 0 if r == '42' else ms[r]; print(f"{r:32s} ms {m:.4g} | none {a[0]:.4g} ({a[1]:.2g}) | one {b[0]:.4g} ({b[1]:.2g}) ratio {abs(b[0]-a[0])/s:.1f} gap to ms {abs(a[0]-m):.4g} -> {abs(b[0]-m):.4g} | three {f('3', r)[0]:.4g} ({f('3', r)[1]:.2g})")
    print('kept', round(f('1', rows[7])[0] / f('0', rows[7])[0], 2), round(f('1', rows[8])[0] / f('0', rows[8])[0], 2), 'read back', f('1', 'read back')[0], 'cells', f('1', 'cells')[0])
