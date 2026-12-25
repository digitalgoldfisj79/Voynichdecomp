import sys, pickle, numpy as np
sys.path.insert(0, '/home/claude/fresh_20261223/scripts')
from t51_data import load, HB
from t51_pairing import lag1, flat, gids, S2
rng = np.random.default_rng(5505); P0 = load('ZLZB', HB); R = {}
for tag, P in (('b1 interior vords, lines of 4+', [[l[1:-1] for l in pg if len(l) >= 4] for pg in P0]), ('b2 lines of 7+ vords, all vords', [[l for l in pg if len(l) >= 7] for pg in P0])):
    P = [pg for pg in P if pg]; L = flat(P); pgid = np.array([i for i, pg in enumerate(P) for l in pg for _ in l])
    s2 = S2(P, rng, 200); D = np.array([lag1(L[np.lexsort((rng.random(len(L)), pgid))]) for _ in range(300)])
    R[tag] = dict(n=int(len(L)), lines=sum(len(pg) for pg in P), S1=lag1(L), S2=s2, page_null=float(D.mean()), sd=float(D.std(ddof=1)), ratio=float((s2 - D.mean()) / D.std(ddof=1)))
    print(tag, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in R[tag].items()})
pickle.dump(R, open('/home/claude/fresh_20261223/work/t51_bound.pkl', 'wb'))
