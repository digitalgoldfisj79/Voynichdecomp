"""T36 step 2: how big should the difference be, and can 46 pairs show it?  From T34's reading of all 185 matched pairs (no single pair is looked at), and from how my own labels fall for a given reading."""
import json, pickle, numpy as np
S = pickle.load(open('work/T36/pairs.pkl', 'rb')); CH = pickle.load(open('work/T35/chance.pkl', 'rb')); rg = np.random.default_rng(3601); lab = {}; [lab.update({int(k): v / 2 for k, v in json.load(open(f)).items()}) for f in ('work/T34/labels_dev.json', 'work/T34/labels_heldout.json', 'work/T35/labels_third.json')]
for nm in ('T34', 'new', 'away'):
    p = CH[nm]; a = np.array([[p.get(q, np.nan), p.get(o, np.nan)] for q, o in S['pairs']]); a = a[np.isfinite(a).all(1)]; d = a[:, 0] - a[:, 1]; i = [k for k in lab if k in p]; x, y = np.array([p[k] for k in i]), np.array([lab[k] for k in i]); r = np.corrcoef(x, y)[0, 1]; m1, m0 = np.average(x, weights=y), np.average(x, weights=1 - y); big = d.mean() / (m1 - m0); print(f'{nm:5s} {len(a)} pairs: mean chance qo- {a[:, 0].mean():.2f}, o- {a[:, 1].mean():.2f}, difference {d.mean():+.3f} (SE {d.std() / len(d) ** .5:.3f}); a certain dip reads {m1:.2f}, none {m0:.2f}, so real dips differ by {big:+.2f}')
base = .22
for diff in (.10, .15, .20, .25, .30, .35):
    po = base - diff * 229 / 965; pq = po + diff; out = {}
    for n in (46, 90):
        z = []
        for _ in range(4000):                                        # a marker who sees 80% of dips as yes, 15% as maybe; calls 6% of the others yes, 12% maybe
            t = np.stack([rg.random(n) < pq, rg.random(n) < po], 1); u = rg.random((n, 2)); s = np.where(t, np.where(u < .8, 1, np.where(u < .95, .5, 0)), np.where(u < .06, 1, np.where(u < .18, .5, 0))); d = s[:, 0] - s[:, 1]; z.append((d.mean(), d.mean() / (d.std(ddof=1) / n ** .5 + 1e-9)))
        z = np.array(z); out[n] = (z[:, 0].mean(), z[:, 0].std(), (z[:, 1] >= 2).mean(), (z[:, 1] >= 3).mean())
    print(f'real difference {diff:.2f}: ' + ' | '.join(f'{n} pairs: marks differ by {v[0]:+.2f} (SD {v[1]:.2f}), 2 SE or more in {v[2]:.0%}, 3 SE in {v[3]:.0%}' for n, v in out.items()))
print('\nthe rule on 46 pairs: HOLDS if the marks differ by 0.15 or more and 3 SE or more; else FAILS if the whole 95% range is below 0.25; else undecided')
for tag, (s1, s2, f1, f2) in {'a sharp marker': (.80, .15, .06, .12), 'a middling marker': (.60, .20, .12, .20)}.items():
    for diff in (0, .2, .35, .5, .6):
        po = max(.03, .22 - diff * 229 / 965); pq = min(.97, po + diff); r = [0, 0, 0]
        for _ in range(4000):
            t = np.stack([rg.random(46) < pq, rg.random(46) < po], 1); u = rg.random((46, 2)); s = np.where(t, np.where(u < s1, 1, np.where(u < s1 + s2, .5, 0)), np.where(u < f1, 1, np.where(u < f1 + f2, .5, 0))); d = s[:, 0] - s[:, 1]; m, e = d.mean(), d.std(ddof=1) / 46 ** .5; r[0 if m >= .15 and m >= 3 * e else (1 if m + 1.96 * e < .25 else 2)] += 1
        print(f'   {tag}, dips before qo- and o- differ by {diff:.2f}: holds {r[0] / 4000:.0%}, fails {r[1] / 4000:.0%}, undecided {r[2] / 4000:.0%}')
