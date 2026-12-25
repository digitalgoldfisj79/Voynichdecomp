"""T47 fifth count: can runs of the same group in the content make the length pairing, with the opening for each group dealt blind?  Usage: python3 -I s384_group_runs.py"""
import os, json, pickle, random, collections, numpy as np
os.chdir('/home/claude'); rnd = random.Random(20261223); lag1 = lambda x: float(np.corrcoef(np.asarray(x[:-1], float), np.asarray(x[1:], float))[0, 1]); out = {}; allv = []; ctl = []; runs = []
for i, seed in enumerate((20261222, 1, 2, 3, 4)):
    seq = []; KEY = {}
    for d, t in (('AB', 'kab'), ('BA', 'kba')):
        B = pickle.load(open(f'work/T41/build_{t}_{i}.pkl', 'rb')); KEY[d] = B['KEY']; OPEN = B['OPEN']
        for pg in pickle.load(open(f'work/T45/content_{d}_{seed}.pkl', 'rb'))['PAGES']: seq += [(e[0].split('/')[0], len(KEY[d][e[0]])) for e in pg['entries']]
    g = [a for a, _ in seq]; e = [b for _, b in seq]; groups = sorted(set(g)); same = float(np.mean([a == b for a, b in zip(g[:-1], g[1:])])); sh = []
    for _ in range(200): h = g[:]; rnd.shuffle(h); sh.append(np.mean([a == b for a, b in zip(h[:-1], h[1:])]))
    runs.append(dict(seed=seed, items=len(seq), groups={k: g.count(k) for k in groups}, next_item_same_group=same, if_shuffled=float(np.mean(sh)), shuffled_sd=float(np.std(sh, ddof=1)), ending_only_lag1=lag1(e)))
    for _ in range(100):
        deal = {k: len(rnd.choice(OPEN)) for k in groups}; allv.append(lag1([deal[a] + b for a, b in seq])); o = [deal[a] for a in g]; rnd.shuffle(o); ctl.append(lag1([x + b for x, b in zip(o, e)]))
a = np.array(allv); c = np.array(ctl); out = dict(content=runs, dealings=len(a), blind_dealing=dict(median=float(np.median(a)), mean=float(a.mean()), p05=float(np.percentile(a, 5)), p95=float(np.percentile(a, 95)), max=float(a.max()), share_at_0_09_or_more=float((a >= 0.09).mean()), share_at_0_181_or_more=float((a >= 0.181).mean())), control_openings_dealt_to_vords_at_random=dict(median=float(np.median(c)), p95=float(np.percentile(c, 95))), manuscript=0.181, desk=0.014)
json.dump(out, open('work/T47/group_runs.json', 'w'), indent=1)
for r in runs: print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
print({k: round(v, 3) for k, v in out['blind_dealing'].items()}, '| control', {k: round(v, 3) for k, v in out['control_openings_dealt_to_vords_at_random'].items()})
