import sys, random, pickle, numpy as np
sys.path.insert(0, '/home/claude/fresh_20261223/scripts')
from t58_split import *
from t55_card import card
from t53_auc_real import chunks
lo = np.array([0.5, 0.5, 0.75, 0.75, 0.9, 0.5]); hi = np.array([1.5, 1.5, 1.25, 1.25, 1.1, 1.5]); FE = ['len', 'lenSD', 'pair', 'types', 'once', 'H1', 'H2', 'maxc']
pages = parse(); A, B = halves_B(); LA, LB = layout(pages, A), layout(pages, B); plain = lambda L: [[l for _, l in ls] for _, ls in L]; words = lambda P: [w for pg in P for l in pg for w in l]
src = {i: said_pages(f'T41__build_jab_{i}.said.txt') for i in (0, 1)}; props = props_of([said_pages(f'T41__build_j{h}_{i}.said.txt') for h in ('ab', 'ba') for i in range(5)])
ref = card(plain(LB)); X = chunks(words(plain(LB))); mu, sd = X.mean(0), X.std(0, ddof=1); print('half B chunks', len(X), dict(zip(FE, mu.round(2).tolist()))); R = {}
for k in ('K1', 'K2', 'K3', 'K4'):
    for g in ('S11', 'H18', 'P36'):
        l1, l2 = leaves2(LA, props, k, g); n = ncells(l1, l2); rows, gap = [], []
        for i in (0, 1):
            for s in range(10):
                P, sa = write2(LB, content_for(LB, src[i]), l1, l2, k, g, 3, random.Random(8500 + 100 * i + s)); a, b = readback(P, sa, l1); assert a == b
                rows.append(card(P) / ref); gap.append((chunks(words(P)).mean(0) - mu) / sd)
        m = np.mean(rows, 0); G = np.mean(gap, 0); ok = (m >= lo) & (m <= hi); R[(k, g)] = dict(cells=n, m=m, held=int(ok.sum()), gap=G)
        print(f"{k} {g} cells {n}{' (over 414)' if n >= 414 else ''}: rows {m.round(2).tolist()} held {int(ok.sum())} | gaps {dict(zip(FE, G.round(1).tolist()))} mean {np.abs(G).mean():.2f}", flush=True)
pickle.dump(R, open('/home/claude/fresh_20261223/work/t58_dev.pkl', 'wb'))
best = min((v['gap'].__abs__().mean(), key) for key, v in R.items() if v['cells'] < 414 and v['held'] >= 5); print('CHOSEN by the rule:', best)
