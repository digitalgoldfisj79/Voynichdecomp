import csv, numpy as np, sys, collections
B = '/home/claude/fresh_20261223/'; G = B + 'ext_naibbe/repo/figure_utils/gaskell_bowern_2022/'
def rd(p): return {r['text']: r for r in csv.DictReader(open(p, encoding='utf-8', errors='replace'))}
enc = rd(G + 'results/metrics_enciphered.csv'); K = [k for k in next(iter(enc.values())) if k != 'text']; v = lambda r: np.array([float(r[k]) for k in K]); sd = np.array([v(r) for r in enc.values()]).std(0, ddof=1); D = lambda a, b: float(np.sqrt((((v(a) - v(b)) / sd) ** 2).sum()))
t70 = {**rd(B + 'work/t70_42/r0/metrics.csv'), **rd(B + 'work/t70_42/r1/metrics.csv')}; ms = [r for t, r in t70.items() if t.startswith('manuscript')][0]
new = {**rd(B + f'work/{sys.argv[1]}/r0/metrics.csv'), **rd(B + f'work/{sys.argv[1]}/r1/metrics.csv')}; g = collections.defaultdict(list)
for t, r in new.items(): g[t.split(' - ')[0]].append(D(r, ms))
for k in sorted(g, key=lambda k: np.mean(g[k])): print(f"{k:16s} {np.mean(g[k]):.2f} (SD {np.std(g[k], ddof=1):.2f}, n {len(g[k])})")
