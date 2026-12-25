"""T76b, post hoc: which measures move for German, and which feature of the source moves them"""
import csv, collections, numpy as np
B = '/home/claude/fresh_20261223/'; G = B + 'ext_naibbe/repo/figure_utils/gaskell_bowern_2022/'
rd = lambda p: {r['text']: r for r in csv.DictReader(open(p, encoding='utf-8', errors='replace'))}
enc = rd(G + 'results/metrics_enciphered.csv'); K = [k for k in next(iter(enc.values())) if k != 'text']; v = lambda r: np.array([float(r[k]) for k in K]); sd = np.array([v(r) for r in enc.values()]).std(0, ddof=1)
t70 = {**rd(B + 'work/t70_42/r0/metrics.csv'), **rd(B + 'work/t70_42/r1/metrics.csv')}; ms = v([r for t, r in t70.items() if t.startswith('manuscript')][0]) / sd
new = {**rd(B + 'work/t76_42/r0/metrics.csv'), **rd(B + 'work/t76_42/r1/metrics.csv')}; g = collections.defaultdict(list)
for t, r in new.items(): g[t.split(' - ')[0]].append(v(r) / sd)
A = {k: np.array(x) for k, x in g.items()}; m = {k: x.mean(0) for k, x in A.items()}
q = lambda k: (m[k] - ms) ** 2; d = q('german') - q('latin_match')
print('squared distance to the pages: german', q('german').sum().round(2), 'latin_match', q('latin_match').sum().round(2))
for i in np.argsort(-abs(d))[:9]: print(f"{K[i]:34s} share {d[i]:+6.2f} | pages {ms[i]:+.2f} latin {m['latin_match'][i]:+.2f} (SD {A['latin_match'][:,i].std(ddof=1):.2f}) silvatico {m['silvatico'][i]:+.2f} verse {m['verse'][i]:+.2f} german {m['german'][i]:+.2f} (SD {A['german'][:,i].std(ddof=1):.2f}) strict {m['german_strict'][i]:+.2f}")
