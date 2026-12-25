"""T31 PLANT, version 2: as s180, with one pooled correction for page habits, and planted restarts that carry the line-end effect.
Usage: python3 s182_plant2.py dev | heldout | power"""
import sys; MODE3 = sys.argv[1]; sys.argv = ['x', 'none']; exec(compile(open('/home/claude/scripts/s181_plant_real.py').read().rsplit("if __name__ ==", 1)[0], 's181', 'exec'), globals())
def pooled(M, need, skip=None, firsts=None):
    """seen over forecast on the pages concerned (weights = vords to be scored there), from lines whose places are not in question"""
    A = np.zeros(K); B = np.zeros(K)
    for p, w in need.items():
        ob = np.zeros(K); ex = np.zeros(K)
        for j, ws in enumerate(M.whole[p]):
            if (skip and j in skip.get(p, ())) or len(ws) < 5: continue
            for i in range(2, len(ws)): ob[kind(ws[i - 1])] += 1; ex += M.vec(p, i, i == len(ws) - 1)
        for ws in (firsts or {}).get(p, ()):
            for i in range(2, len(ws)): ob[kind(ws[i - 1])] += 1; ex += M.vec(p, i, False)
        if ob.sum(): A += w * ob / ob.sum(); B += w * ex / ex.sum()
    return (A + .02 * A.sum() * M.q) / (B + .02 * B.sum() * M.q)
scored = lambda S: sum(max(0, len(s) - 2) for s in S[1:])
def score2(M):
    need = collections.Counter(); f = collections.defaultdict(list)
    for p, S in M.cut: need[p] += scored(S); f[p].append(S[0])
    F = pooled(M, {p: w for p, w in need.items() if w}, firsts=f); by = collections.defaultdict(list)
    for p, S in M.cut: by[p] += M.rows(p, S, F)
    return {p: r for p, r in by.items() if r}, F
def planted2(M, sizes, lam, rg):
    pool = [(p, j) for p in s_pages(M) for j, ws in enumerate(M.whole[p]) if len(ws) >= 5]; ordr = rg.permutation(len(pool)); t = 0; Q = []; skip = collections.defaultdict(set); need = collections.Counter(); f = collections.defaultdict(list)
    for sz in sizes:
        nd = sum(sz[1:]) + 1; tries = 0
        while tries < 400:
            p, j = pool[ordr[t % len(pool)]]; t += 1; tries += 1
            if len(M.whole[p][j]) >= nd: break
        ws = M.whole[p][j]; a = len(ws) - sum(sz[1:]); S = [ws[:a]]; pos = a; skip[p].add(j)
        for m, b in enumerate(sz[1:]):
            piece = ws[pos:pos + b]; pos += b
            if rg.random() < lam:
                don = [d for d, w in enumerate(M.whole[p]) if d != j and len(w) >= max(5, b + 2)]; E = M.E[p] / M.E[p].max()
                for _ in range(60 if don else 0):
                    d = don[int(rg.integers(len(don)))]; w = M.whole[p][d]
                    if b < 3 or m < len(sz) - 2 or rg.random() < E[kind(w[b - 2])]: piece = w[:b]; skip[p].add(d); break
            S.append(piece)
        Q.append((p, S)); need[p] += scored(S); f[p].append(S[0])
    F = pooled(M, {p: w for p, w in need.items() if w}, skip, f); return [x for p, S in Q for x in M.rows(p, S, F)]
def pw2(a):
    what, l, n = a
    if what in ('ZL', 'IT'): R = load(what); M = Place([(r['page'], r['S']) for r in R]); SZ = [tuple(len(s) for s in r['S']) for r in R if len(r['S']) > 1]
    else: M = Place(built(f'work/T25_build_{what}.pkl')); SZ = sizes()
    return what, l, [weight(planted2(M, SZ, l, np.random.default_rng([312, int(l * 100), k]))) for k in range(n)]
if __name__ == '__main__':
    W = dict(dev=['n4lean4_0', 'n4lean_0'], heldout=['n4lean4_2', 'n4lean_3', 'n4lean_2', 'n4many_1'], power=['ZL', 'IT'])[MODE3]
    with ProcessPoolExecutor(2) as ex: X = list(ex.map(pw2, [(w, l, 200 if MODE3 == 'power' else 40) for w in W for l in (0, .25, .5, .75, 1)]))
    OUT = {}; [OUT.setdefault(w, {}).__setitem__(str(l), v) for w, l, v in X]; json.dump(OUT, open(f'work/T31v2_{MODE3}.json', 'w'))
    for w in OUT: m = {l: (np.mean(v), np.std(v)) for l, v in OUT[w].items()}; print(f'{w}: planted -> found: ' + ' | '.join(f'{l}: {a:+.2f} (SD {b:.2f})' for l, (a, b) in m.items()) + f' | 0 and 1 stand {(m["1"][0] - m["0"][0]) / max(m["1"][1], m["0"][1]):.1f} SD apart')
