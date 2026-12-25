"""T82b, post hoc: Naibbe with his own published tables on herbal A, and on language B (T70 texts), against the same pages."""
import csv, collections, numpy as np, pickle
B = '/home/claude/fresh_20261223/'; G = B + 'ext_naibbe/repo/figure_utils/gaskell_bowern_2022/'; rd = lambda p: {r['text']: r for r in csv.DictReader(open(p, encoding='utf-8', errors='replace'))}
enc = rd(G + 'results/metrics_enciphered.csv'); K = [k for k in next(iter(enc.values())) if k != 'text']; v = lambda r: np.array([float(r[k]) for k in K]); sd = np.array([v(r) for r in enc.values()]).std(0, ddof=1)
two = lambda d: {**rd(B + f'work/{d}/r0/metrics.csv'), **rd(B + f'work/{d}/r1/metrics.csv')}
def dist(new, ms):
    g = collections.defaultdict(list)
    for t, r in new.items():
        if not t.startswith('manuscript'): g[t.split(' - ')[0]].append(float(np.sqrt((((v(r) - ms) / sd) ** 2).sum())))
    return {k: (round(np.mean(x), 2), round(np.std(x, ddof=1), 2), len(x)) for k, x in g.items()}
a = two('t82_42'); msA = v([r for t, r in a.items() if t.startswith('manuscript')][0]); b = two('t70_42'); msB = v([r for t, r in b.items() if t.startswith('manuscript')][0])
print('HERBAL A', dist({**a, **two('t82h_42'), **two('t83_42')}, msA)); print('LANGUAGE B', dist(b, msB)); R = pickle.load(open(B + 'work/t82n_scores.pkl', 'rb'))
for r in ('different vords in all', 'types seen once', 'commonest vord', '70 commonest vords', 'different per 1,000', 'token lengths misplaced', 'type lengths misplaced', 'tokens found in manuscript', 'conditional entropy'): print(r, 'ms', round(float(R['manuscript'][0][r]), 3), {k: (round(float(np.mean([x[r] for x in R[k]])), 3), round(float(np.std([x[r] for x in R[k]], ddof=1)), 3)) for k in ('naibbe his tables', 'naibbe refitted')})
