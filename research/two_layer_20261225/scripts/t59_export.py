import sys, csv, pickle, numpy as np
sys.argv = ['x', 'none']; exec(open('/home/claude/fresh_20261223/scripts/t59_run.py').read().split("\nSEC = {'B herbal'")[0])
O = '/home/claude/fresh_20261223/'; R = pickle.load(open(O + 'work/t59_held.pkl', 'rb'))
with open(O + 'T59_results_table.csv', 'w') as fh:
    w = csv.writer(fh); w.writerow(['section', 'arm', 'rows held (of 6)', 'rows out', 'classifier AUC mean', 'SD', 'two-glyph AUC mean', 'SD', 'D mean', 'SD', 'D floor', 'head 3', 'head 10', 'manuscript head 3', 'manuscript head 10', 'desk cells', 'read-back'] + [f'half {h}: {r}' for h in (1, 2) for r in ROWS])
    for s, d in R.items():
        for a, v in d.items():
            if not isinstance(v, dict) or 'auc' not in v: continue
            sd = lambda x: round(float(np.std(x, ddof=1)), 4) if len(x) > 1 else ''; c = list(v['card'].values()); c = c + [['']*6] * (2 - len(c))
            w.writerow([s, a, sum(v['held']), ' '.join(r for r, x in zip(ROWS, v['held']) if not x), round(np.mean(v['auc']), 4), sd(v['auc']), round(np.mean(v['auc2']), 4), sd(v['auc2']), round(np.mean(v['D']), 4), sd(v['D']), round(d['floor'], 4)] + [round(x, 4) for x in v['head']] + [round(x, 4) for x in d['head']] + [v.get('cells', ''), '/'.join(map(str, v['readback'])) if 'readback' in v else ''] + [round(float(x), 3) if x != '' else '' for h in c for x in h])
for a in ('S0', 'S1'):
    l1, l2 = leaves2(S['A'], LISTS[a], 'K2', 'S11'); w = csv.writer(open(O + f'T59_leaf1_{a}.csv', 'w')); w.writerow(['entry (+ = structural word)', 'sign']); w.writerows(l1.items())
    open(O + f'T59_sample_{a}.txt', 'w').write('\n\n'.join('\n'.join(' '.join(l) for l in pg) for pg in R['B herbal']['sample'][a]['B'][:3]) + '\n')
w = csv.writer(open(O + 'T59_structural_words.csv', 'w')); w.writerow(['entry', 'spellings merged', 'share of the 188 entries', 'on the list']); w.writerows([[k, ' '.join(v), round(sum(any(W2S.get(x) == k and t is None for x, t in e) for *_, e in ENT) / len(ENT), 3), k in RULE] for k, v in STRUCT.items()])
for s in R: f = R[s]['floor']; a, b, c = (np.mean(R[s][x]['D']) for x in ('S0', 'S1', 'CEIL')); print(s, f'gap closed S1 {(a - b) / (a - f):.1%} CEIL {(a - c) / (a - f):.1%}, fall in draw SDs {(a - b) / np.std(R[s]["S0"]["D"], ddof=1):.1f}')
