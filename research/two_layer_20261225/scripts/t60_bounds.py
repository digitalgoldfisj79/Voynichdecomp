"""T60 reading: differences between designs against the A/A null; reads work/t60_held.pkl, no new builds."""
import pickle, itertools, csv, numpy as np
R = pickle.load(open('/home/claude/fresh_20261223/work/t60_held.pkl', 'rb')); ROWS = ['join', 'line', 'types', 'one-offs', 'length', 'pairing']
aa = lambda v: float(np.std([a - b for a, b in itertools.permutations(v, 2)]))
O = '/home/claude/fresh_20261223/'; w = csv.writer(open(O + 'T60_results_table.csv', 'w')); w.writerow(['section', 'list', 'columns', 'rows held', 'rows out', 'classifier 120', 'SD', 'permuted bar 120', 'split bar 120', 'classifier 60', 'SD', 'permuted bar 60', 'split bar 60', 'two-glyph D', 'D floor', '-y vords', '-y fronts', 'bare y/dy', 'cells', 'read-back'])
for s in [k for k in R if k != 'ycells']:
    d = R[s]; print('\n' + s)
    for k, v in d.items():
        if not isinstance(v, dict) or 'auc' not in v: continue
        l, c = k if isinstance(k, tuple) else (k, ''); f = lambda x: round(float(np.mean(x)), 4); sd = lambda x: round(float(np.std(x, ddof=1)), 4) if len(x) > 1 else ''; p = v.get('perm', {120: '', 60: ''})
        w.writerow([s, l, c, sum(v['held']), ' '.join(r for r, x in zip(ROWS, v['held']) if not x), f(v['auc'][120]), sd(v['auc'][120]), p[120], d['gate'][120][0] + 2 * d['gate'][120][1], f(v['auc'][60]), sd(v['auc'][60]), p[60], d['gate'][60][0] + 2 * d['gate'][60][1], f(v['D']), round(d['floor'], 4)] + ([round(x, 3) for x in v['y']] + [v['cells'], '/'.join(map(str, v['readback']))] if 'y' in v else [''] * 5))
    for l in ('S0', 'S1', 'CEIL'):
        for c in ('y', 'placebo'):
            if (l, c) not in d: continue
            for n in (120, 60):
                a, b = d[(l, 'old')]['auc'][n], d[(l, c)]['auc'][n]; fall = np.mean(a) - np.mean(b); print(f"  {l:4s} old -> {c:7s} at {n}: classifier falls {fall:+.3f} | A/A null SD old {aa(a):.3f} (ratio {fall / aa(a):+.1f}), new {aa(b):.3f} (ratio {fall / aa(b):+.1f}) | paired draws lower {sum(x > y for x, y in zip(a, b))}/20 | rows {sum(d[(l, 'old')]['held'])} -> {sum(d[(l, c)]['held'])} | D {np.mean(d[(l, 'old')]['D']):.3f} -> {np.mean(d[(l, c)]['D']):.3f}")
