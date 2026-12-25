import sys, pickle, numpy as np
sys.path.insert(0, '/home/claude/fresh_20261223/scripts')
from t51_data import load, HB
from t51_pairing import lag1, flat, gids, S2
rng = np.random.default_rng(5606); P0 = load('ZLZB', HB); R = {}
def deal(P):
    out = []
    for pg in P:
        v = rng.permutation([x for l in pg for x in l]); i = 0; q = []
        for l in pg: q.append([int(x) for x in v[i:i + len(l)]]); i += len(l)
        out.append(q)
    return out
for tag, P in (('all vords, all lines (check)', P0), ('b1 interior vords, lines of 4+', [[l[1:-1] for l in pg if len(l) >= 4] for pg in P0]), ('b2 lines of 7+ vords', [[l for l in pg if len(l) >= 7] for pg in P0]), ('b3 lines of 6 or fewer vords', [[l for l in pg if len(l) <= 6] for pg in P0])):
    P = [pg for pg in P if pg]; s2 = S2(P, rng, 200); D = np.array([S2(deal(P), rng, 10) for _ in range(300)])
    R[tag] = dict(n=int(len(flat(P))), S2=s2, null=float(D.mean()), sd=float(D.std(ddof=1)), excess=float(s2 - D.mean()), ratio=float((s2 - D.mean()) / D.std(ddof=1)))
    print(tag, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in R[tag].items()})
pickle.dump(R, open('/home/claude/fresh_20261223/work/t51_bound2.pkl', 'wb'))
