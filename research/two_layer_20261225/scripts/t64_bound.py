import sys, io, contextlib
src = open('/home/claude/fresh_20261223/scripts/t64_page_tie.py').read().split("\nSEC = {'B herbal'")[0]; exec(src)
rng = random.Random(6465); nr = np.random.default_rng(6465); out = {}
for sec, parts in (('B herbal', [('A', 'B'), ('B', 'A')]), ('herbal A', [('X', 'Y'), ('Y', 'X')])):
    print('\n==', sec, 'half by half'); mk = lambda W, on: [(f, [w for l in W[on][i] for w in l if re.fullmatch(r'[a-wyz]+', w)]) for i, (f, _) in enumerate(S[on])]
    ents = [rng.sample(ENT, len(ENT)) for _ in range(10)]; arms = {'manuscript': [{on: plain(S[on]) for on, _ in parts}]}
    for col in ('old', 'placebo'): arms['plain list, ' + col] = draws3('S0', col, 'S11', parts, ents)[0]
    for p in 'nc':
        W, j = {}, 0
        for on, _ in parts: W[on] = pour(S[on], NS[p], j); j += sum(len(l) for _, ls in S[on] for _, l in ls)
        arms['Naibbe ' + p] = [W]
    for nm, Ws in arms.items():
        R = []
        for W in Ws:
            row, n = np.zeros(10), 0
            for on, _ in parts: pg = mk(W, on); m = sum(len(w) for _, w in pg); r = rep(pg); a, b = tie(pg, 1), tie(pg, 0); row += m * np.array([a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3], r[0], r[1]]); n += m
            R.append(row / n)
        R = np.array(R); out[(sec, nm)] = R; m = R.mean(0); s = R.std(0, ddof=1) if len(R) > 1 else np.full(10, np.nan)
        print(f"{nm:20s} sign: page {m[0]:+.3f} (draws {s[0]:.3f}; null SD {m[1]:.3f}) beyond leaf {m[2]:+.3f} ({m[3]:.3f}) | front: page {m[4]:+.3f} (draws {s[4]:.3f}; null SD {m[5]:.3f}) beyond leaf {m[6]:+.3f} ({m[7]:.3f}) | already on page {m[8]:.1%}, over shuffle {m[9]:+.1%}", flush=True)
pickle.dump(out, open('/home/claude/fresh_20261223/work/t64_bound.pkl', 'wb'))
