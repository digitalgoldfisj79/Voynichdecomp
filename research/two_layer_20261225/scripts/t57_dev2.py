import sys, random, pickle, numpy as np
sys.path.insert(0, '/home/claude/fresh_20261223/scripts')
from t57_two_leaves import *
from t55_card import card
ROWS = ['join', 'line', 'types', 'one-offs', 'length', 'pairing']
lo = np.array([0.5, 0.5, 0.75, 0.75, 0.9, 0.5]); hi = np.array([1.5, 1.5, 1.25, 1.25, 1.1, 1.5])
pages = parse(); A, B = halves_B(); LA, LB = layout(pages, A), layout(pages, B)
src = {i: said_pages(f'T41__build_jab_{i}.said.txt') for i in (0, 1)}; props = props_of([said_pages(f'T41__build_j{h}_{i}.said.txt') for h in ('ab', 'ba') for i in range(5)])
ref = card([[l for _, l in ls] for _, ls in LB]); R = {}
for kind in ('S11', 'P36'):
    for dbl in (0, 3, 6):
        l1, l2 = leaves(LA, props, kind); rows = []
        for i in (0, 1):
            for s in range(10):
                P, sd = write(LB, content_for(LB, src[i]), l1, l2, kind, dbl, random.Random(8000 + 100 * i + s)); a, b = readback(P, sd, l1); assert a == b; rows.append(card(P) / ref)
        m, sdv = np.mean(rows, 0), np.std(rows, 0, ddof=1); mar = np.minimum(m - lo, hi - m) / sdv; R[(kind, dbl)] = (np.array(rows), mar)
        print(f"{kind} doubles<= {dbl}: {m.round(2).tolist()} SD {sdv.round(2).tolist()} | margin in SDs {mar.round(1).tolist()} worst {mar.min():.1f} ({ROWS[int(mar.argmin())]})", flush=True)
pickle.dump(R, open('/home/claude/fresh_20261223/work/t57_dev2.pkl', 'wb'))
