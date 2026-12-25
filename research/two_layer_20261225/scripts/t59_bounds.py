import sys, random, pickle, collections, io, contextlib, numpy as np
sys.argv = ['t59_run.py', 'none']
src = open('/home/claude/fresh_20261223/scripts/t59_run.py').read().split("\nSEC = {'B herbal'")[0]; exec(src)
from t55_card import mi
rng = random.Random(5960); B_ = [('A', 'B'), ('B', 'A')]; H_ = [('X', 'Y'), ('Y', 'X')]; out = {}
def draws(arm, parts, n):
    Ws = []
    for _ in range(n):
        e = rng.sample(ENT, len(ENT)); W = {}
        for j, (on, frm) in enumerate(parts): k = len(e) // 2 if j else 0; W[on] = make(arm, on, frm, e[k:] + e[:k])[0]
        Ws.append(W)
    return Ws
def joiner(parts): allf = sorted([(f, on, i) for on, _ in parts for i, (f, _) in enumerate(S[on])], key=lambda x: fkey(x[0])); return lambda W: words([W[on][i] for f, on, i in allf])
for sec, parts, sizes in (('B herbal', B_, (120, 60)), ('herbal A', H_, (120,))):
    real = {on: plain(S[on]) for on, _ in parts}; J = joiner(parts); WW = {a: draws(a, parts, 20) for a in ('S0', 'S1')}
    for n in sizes:
        X = chunks(J(real), n); gm, gs = gate(X, 500)
        for a in ('S0', 'S1'):
            Y = [chunks(J(W), n) for W in WW[a]]; au = [auc(X, y) for y in Y]; null = []
            for r in range(200): Z = np.vstack([X, Y[r % 20]]); ix = np.array(rng.sample(range(len(Z)), len(Z))); null.append(auc(Z[ix[:len(X)]], Z[ix[len(X):]]))
            bar2 = float(np.percentile(null, 95)); out[(sec, n, a)] = dict(auc=au, gate=(gm, gs), perm=(float(np.mean(null)), float(np.std(null, ddof=1)), bar2))
            print(f"b1 {sec}, {n} a chunk ({len(X)}): {a} {np.mean(au):.3f} (SD {np.std(au, ddof=1):.3f}) | split bar {gm + 2 * gs:.3f} (gate {gm:.3f}, SD {gs:.3f}) | label-permuted 95% bar {bar2:.3f} (SD {np.std(null, ddof=1):.3f}) | draws under both {sum(x < min(gm + 2 * gs, bar2) for x in au)}/20 | {'PASSES' if np.mean(au) < min(gm + 2 * gs, bar2) else 'does not pass'}", flush=True)
rc = {on: card(plain(S[on])) for on in 'ABXY'}
for a in ('S0', 'S1'):
    for sec, parts in (('B herbal', B_), ('herbal A', H_)):
        cnt = []
        for _ in range(5 if sec == 'B herbal' else 3):
            Ws = draws(a, parts, 10); m = {on: np.mean([card(W[on]) / rc[on] for W in Ws], 0) for on, _ in parts}; ok = np.all([(v >= lo) & (v <= hi) for v in m.values()], 0); cnt.append((int(ok.sum()), [r for r, x in zip(ROWS, ok) if not x]))
        out[('b2', a, sec)] = cnt; print('b2', a, sec, cnt, flush=True)
def link(P, L):
    by_ = collections.defaultdict(list)
    for pg, (_, ls) in zip(P, L):
        for l, (para, _) in zip(pg, ls):
            for i, w in enumerate(l):
                f, s = split(w)
                if s: by_[row_of(l[i - 1] if i else None, i == 0, para)].append((f, s))
    n = sum(map(len, by_.values())); v = sum(len(x) / n * mi(x) for x in by_.values()); sh = []
    for _ in range(20): sh.append(sum(len(x) / n * mi(list(zip([a for a, _ in x], rng.sample([b for _, b in x], len(x))))) for x in by_.values()))
    return v - np.mean(sh), np.std(sh, ddof=1)
for on, frm in B_ + H_:
    r = link(plain(S[on]), S[on]); print(f"b3 half {on}: manuscript {r[0]:.3f} bits (null SD {r[1]:.3f})", {a: round(float(np.mean([link(make(a, on, frm, rng.sample(ENT, len(ENT)))[0], S[on])[0] for _ in range(5)])), 3) for a in ('S0', 'S1', 'CEIL')}, flush=True); out[('b3', on)] = r
def fr(P): d = collections.defaultdict(collections.Counter); [d[split(w)[1]].update([split(w)[0]]) for w in words(P) if split(w)[1]]; return d
R_ = plain(S['A']) + plain(S['B']); m = fr(R_); W = draws('CEIL', B_, 1)[0]; b = fr(W['A'] + W['B'])
for s in sorted(m, key=lambda s: -sum(m[s].values()))[:8]:
    f = lambda c: f"n {sum(c.values()):4d} fronts {len(c):3d}, top five " + ', '.join(f"{(k or '(none)')} {v / sum(c.values()):.0%}" for k, v in c.most_common(5)); print(f"   -{s:5s} manuscript {f(m[s])}\n          CEIL build {f(b[s])}")
pickle.dump(out, open('/home/claude/fresh_20261223/work/t59_bounds.pkl', 'wb'))
