"""T82: distance to the same herbal A pages on the 42 measures, then the registered comparisons, then which measures carry the distance."""
import csv, collections, pickle, numpy as np
B = '/home/claude/fresh_20261223/'; G = B + 'ext_naibbe/repo/figure_utils/gaskell_bowern_2022/'
rd = lambda p: {r['text']: r for r in csv.DictReader(open(p, encoding='utf-8', errors='replace'))}
enc = rd(G + 'results/metrics_enciphered.csv'); K = [k for k in next(iter(enc.values())) if k != 'text']; v = lambda r: np.array([float(r[k]) for k in K]); sd = np.array([v(r) for r in enc.values()]).std(0, ddof=1)
new = {**rd(B + 'work/t82_42/r0/metrics.csv'), **rd(B + 'work/t82_42/r1/metrics.csv')}; g = collections.defaultdict(list)
for t, r in new.items(): g[t.split(' - ')[0]].append(v(r) / sd)
ms = g.pop('manuscript')[0]; D = {k: [float(np.sqrt(((x - ms) ** 2).sum())) for x in X] for k, X in g.items()}
A = ['plain', 'best', 'candidate', 'naibbe_refitted']; R = {k: pickle.load(open(B + f'work/t82_{k}.pkl', 'rb')) for k in A[:3]}; R['naibbe_refitted'] = pickle.load(open(B + 'work/t82n_scores.pkl', 'rb'))['naibbe refitted']; MS = pickle.load(open(B + 'work/t82_manuscript.pkl', 'rb'))[0]
rows = ['42', 'different vords in all', 'types seen once', 'commonest vord', '70 commonest vords', 'different per 1,000', 'character entropy', 'conditional entropy', 'place in line, first glyph', 'last glyph to next first', 'paragraph opens with tall sign', 'long-range slope', 'page drift', 'same vord twice running']
f = lambda k, r: (np.mean(D[k]), np.std(D[k], ddof=1)) if r == '42' else (np.mean([x[r] for x in R[k]]), np.std([x[r] for x in R[k]], ddof=1)); rt = lambda a, b: (b[0] - a[0], (a[1] ** 2 + b[1] ** 2) ** .5)
w = csv.writer(open(B + 'T82_results_table.csv', 'w')); w.writerow(['version'] + [x for r in rows for x in (r if r != '42' else '42 measures same pages', 'SD')]); w.writerow(['manuscript, herbal A'] + [x for r in rows for x in (0 if r == '42' else round(float(MS[r]), 4), '')])
for k in A: w.writerow([k] + [round(float(x), 4) for r in rows for x in f(k, r)])
for r in rows:
    p = lambda a, b: f"{b[:4]}-{a[:5]} {rt(f(a, r), f(b, r))[0]:+.3g} ratio {abs(rt(f(a, r), f(b, r))[0]) / rt(f(a, r), f(b, r))[1]:.1f}"
    print(f"{r:32s} ms {0 if r == '42' else MS[r]:.4g} | " + ' | '.join(f"{k[:9]} {f(k, r)[0]:.4g} ({f(k, r)[1]:.2g})" for k in A) + ' || ' + ' ; '.join([p('plain', 'best'), p('best', 'candidate'), p('best', 'naibbe_refitted'), p('candidate', 'naibbe_refitted')]))
print('\nkept, share of plain: best', {r[:14]: round(f('best', r)[0] / f('plain', r)[0], 2) for r in rows[8:10]}, 'candidate', {r[:14]: round(f('candidate', r)[0] / f('plain', r)[0], 2) for r in rows[8:10]})
for k in A: q = ((np.array(g[k]) - ms) ** 2).mean(0); o = np.argsort(-q)[:6]; print(k, 'mean squared distance', round(q.sum(), 1), [(K[i], round(q[i], 2), f"ms {ms[i]:+.1f} build {np.mean([x[i] for x in g[k]]):+.1f}") for i in o])
