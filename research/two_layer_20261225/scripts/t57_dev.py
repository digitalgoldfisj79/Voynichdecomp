import sys, random, pickle, numpy as np
sys.path.insert(0, '/home/claude/fresh_20261223/scripts')
from t57_two_leaves import *
from t55_card import card
ROWS = ['join', 'line', 'types', 'one-offs', 'length', 'pairing']
lo = np.array([0.5, 0.5, 0.75, 0.75, 0.9, 0.5]); hi = np.array([1.5, 1.5, 1.25, 1.25, 1.1, 1.5])
pages = parse(); A, B = halves_B(); LA, LB = layout(pages, A), layout(pages, B)
cov = [split(w)[1] is not None for L in (LA,) for _, ls in L for _, l in ls for w in l]; print('half A: vords the one rule can read', f'{np.mean(cov):.1%}', 'of', len(cov))
src = {i: said_pages(f'T41__build_jab_{i}.said.txt') for i in (0, 1)}; props = props_of([said_pages(f'T41__build_j{h}_{i}.said.txt') for h in ('ab', 'ba') for i in range(5)])
print('properties in the list', len(props), '| content pages', len(src[0]), 'items', sum(map(len, src[0])))
ref = card([[l for _, l in ls] for _, ls in LB]); print('manuscript, half B', dict(zip(ROWS, ref.round(3).tolist()))); R = {}
for kind in ('S6', 'S11', 'P36'):
    for dbl in (0, 1):
        l1, l2 = leaves(LA, props, kind); rows, rb = [], []
        for i in (0, 1):
            for s in range(3):
                P, sd = write(LB, content_for(LB, src[i]), l1, l2, kind, dbl, random.Random(7000 + 10 * i + s)); rows.append(card(P) / ref); rb.append(readback(P, sd, l1))
        m, sdv = np.mean(rows, 0), np.std(rows, 0, ddof=1); ok = (m >= lo) & (m <= hi); R[(kind, dbl)] = (np.array(rows), cost(l1, l2))
        print(f"{kind} double={dbl}: {m.round(2).tolist()} SD {sdv.round(2).tolist()} held {int(ok.sum())} {[r for r, k in zip(ROWS, ok) if k]} | read-back {sum(a for a, _ in rb)}/{sum(b for _, b in rb)} | {cost(l1, l2)}", flush=True)
pickle.dump(R, open('/home/claude/fresh_20261223/work/t57_dev.pkl', 'wb'))
