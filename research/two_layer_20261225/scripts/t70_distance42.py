import csv, numpy as np, math
B = '/home/claude/fresh_20261223/'; G = B + 'ext_naibbe/repo/figure_utils/gaskell_bowern_2022/'
def rd(p): return {r['text']: r for r in csv.DictReader(open(p, encoding='utf-8', errors='replace'))}
enc = rd(G + 'results/metrics_enciphered.csv'); vn = rd(G + 'newresults/metrics_voynichnaibbe.csv'); pub = rd(G + 'newresults/metrics_naibbe.csv'); K = [k for k in next(iter(enc.values())) if k != 'text']
v = lambda r: np.array([float(r[k]) for k in K]); sd = np.array([v(r) for r in enc.values()]).std(0, ddof=1); D = lambda a, b: float(np.sqrt((((v(a) - v(b)) / sd) ** 2).sum()))
new = {**rd(B + 'work/t70_42/r0/metrics.csv'), **rd(B + 'work/t70_42/r1/metrics.csv')}; P = {k: [r for t, r in new.items() if t.startswith(k + ' - ')] for k in ('manuscript', 'ours_sections', 'naibbe_refitted', 'naibbe_his_tables')}; P['naibbe published'] = list(pub.values()); print({k: len(x) for k, x in P.items()})
out = {}
for nm, tgt in (("his target (whole manuscript, EVA Basic)", vn['Voynichese - EVA Basic']), ("his Currier B file", vn['Voynichese - Currier B - EVA Basic']), ("ZL3b language B, same pages", P['manuscript'][0])):
    out[nm] = {k: (np.mean(d), np.std(d, ddof=1) if len(d) > 1 else 0.0) for k in P for d in [[D(r, tgt) for r in P[k]]]}
    print(nm, ' | '.join(f"{k} {m:.2f} ({s:.2f})" for k, (m, s) in out[nm].items()))
    a, n = out[nm]['ours_sections'], out[nm]['naibbe_refitted']; gap = n[0] - a[0]; s = math.hypot(a[1], n[1]); print(f"   ours minus refitted Naibbe: {-gap:+.2f}, combined SD {s:.2f}, ratio {abs(gap) / s:.1f} -> {'ours lower' if gap > 2 * s else 'refit lower' if -gap > 2 * s else 'within 2 SD'}")
