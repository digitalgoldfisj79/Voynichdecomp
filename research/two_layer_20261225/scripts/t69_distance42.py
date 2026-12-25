"""42-measure distance as in Greshko 2025 Fig 6: Z-score every measure over the reference corpus, Euclidean distance from the manuscript."""
import csv, glob, collections, numpy as np, re
B = '/home/claude/fresh_20261223/'; G = B + 'ext_naibbe/repo/figure_utils/gaskell_bowern_2022/'
def rd(p): return {r['text']: r for r in csv.DictReader(open(p, encoding='utf-8', errors='replace'))}
enc = rd(G + 'results/metrics_enciphered.csv'); vn = rd(G + 'newresults/metrics_voynichnaibbe.csv'); nb = rd(G + 'newresults/metrics_naibbe.csv'); gb = rd(G + 'newresults/metrics_gibberish.csv'); K = [k for k in next(iter(enc.values())) if k != 'text']
v = lambda r: np.array([float(r[k]) for k in K]); corp = {**enc}; C = np.array([v(r) for r in corp.values()]); mu, sd = C.mean(0), C.std(0, ddof=1); print('reference corpus', len(corp), 'texts; measures', len(K), '; zero-SD measures', int((sd == 0).sum()))
new = {}; [new.update(rd(p)) for p in (B + 'work/t69_42/r0/metrics.csv', B + 'work/t69_42/r1/metrics.csv')]
D = lambda a, b, use=slice(None): float(np.sqrt((((v(a) - v(b)) / sd)[use] ** 2).sum()))
vm = vn['Voynichese - EVA Basic']; grp = collections.defaultdict(list)
for t, r in corp.items(): grp[' - '.join(t.split(' - ')[:2])].append(D(r, vm))
allc = np.array([D(r, vm) for t, r in corp.items() if not t.startswith('Voynichese')]); dn = [D(r, vm) for r in nb.values()]
print('CHECK his claim, target his EVA Basic: his 20 texts mean %.2f, each nearer than %.0f%% to %.0f%% of the corpus (paper: more than 86%%)' % (np.mean(dn), 100 * min((allc > d).mean() for d in dn), 100 * max((allc > d).mean() for d in dn)))
print('nearest groups:', sorted(((round(float(np.mean(x)), 2), g, len(x)) for g, x in grp.items() if not g.startswith('Voynichese')))[:6])
P = {k: [r for t, r in new.items() if t.startswith(k + ' - ')] for k in ('manuscript', 'ours', 'naibbe', 'naibbe_later_script')}; print({k: len(x) for k, x in P.items()})
msB = P['manuscript'][0]
for nm, tgt in (('his EVA Basic (whole manuscript)', vm), ('his Currier B file', vn['Voynichese - Currier B - EVA Basic']), ('language B, ZL3b, same pages', msB)):
    al = np.array([D(r, tgt) for t, r in corp.items() if not t.startswith('Voynichese')])
    print(f"target {nm}: " + ' | '.join(f"{k} {np.mean(d):.2f} (SD {np.std(d, ddof=1) if len(d) > 1 else 0:.2f}), nearer than {100*np.mean([(al > x).mean() for x in d]):.0f}% of corpus" for k in ('ours', 'naibbe', 'naibbe_later_script', 'manuscript') for d in [[D(r, tgt) for r in P[k]]]))
a, b, m = np.mean([v(r) for r in P['ours']], 0), np.mean([v(r) for r in P['naibbe']], 0), v(msB); za, zb = np.abs((a - m) / sd), np.abs((b - m) / sd); sA = np.std([v(r) for r in P['ours']], 0, ddof=1) / sd; sB = np.std([v(r) for r in P['naibbe']], 0, ddof=1) / sd; lim = 2 * np.hypot(sA, sB)
print('measure by measure against language B: nearer', int((zb - za > lim).sum()), '| level', int((np.abs(za - zb) <= lim).sum()), '| further', int((za - zb > lim).sum()))
o = np.argsort(za - zb); print('we are nearer on:', [(K[i], round(za[i], 2), round(zb[i], 2)) for i in o[:9]]); print('he is nearer on:', [(K[i], round(za[i], 2), round(zb[i], 2)) for i in o[::-1][:11]])
line = [i for i, k in enumerate(K) if k.startswith('charbias_') and 'words' not in k]; rest = [i for i in range(len(K)) if i not in line]; print('without the three glyph-in-line measures:', {k: round(float(np.mean([D(r, msB, rest) for r in P[k]])), 2) for k in ('ours', 'naibbe')})
