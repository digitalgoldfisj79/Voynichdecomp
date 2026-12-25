"""T34: is it the whole link or the q-?  (a) qo- and o- counted as one opening; (b) only the choice between qo- and o-; (c) the same two questions for the width of the space.   Usage: python3 s230_q_or_all.py"""
import sys; exec(compile(open('/home/claude/scripts/s224_dip_bounds.py').read().rsplit("if __name__ ==", 1)[0], 's224', 'exec'), globals())
def runf(X, pd, f, width='e'):
    pg = np.array([x['pg'] for x in X], dtype=object); l = np.array([x['L'][-1] for x in X], dtype=object); e = np.array([x[width] for x in X]); cell = thirds(e); T = J2(list(zip(pg, l, f)), set(pg)); return slopes(T, pg, l, f, np.c_[np.ones(len(e)), pd - pd.mean(), np.clip(e, -1, 1.5)], cell)
if __name__ == '__main__':
    X = load4(); rg = np.random.default_rng(3430); OUT = {}; J = np.array([x['J'] for x in X]); Y = labels(); fj = farjump()[0]; F = np.array([fj.get(x['id'], np.nan) for x in X]); both = J / J.std() + np.where(np.isfinite(F), F / np.nanstd(F), np.nan); D = dict(zip([x['id'] for x in X], both)); y2 = np.array(list(Y.values()), float); lb = logit(np.array([D.get(i, np.nan) for i in Y]), y2 / 2); h = np.isfinite(both); pb = np.where(h, 1 / (1 + np.exp(-(lb[0] + lb[1] * np.nan_to_num(both)))), np.nan); pd, _ = dipodds(J); f = np.array([x['R'][0] for x in X], dtype=object); fo = np.where(f == 'q', 'o', f); oq = np.array([x['R'][0] == 'o' or (x['R'][:2] == ['q', 'o']) for x in X]); L1 = np.array([x['L'][-1] for x in X])
    def say(nm, r): b, se = r; OUT[f'{MEAS} | {nm}'] = [b.tolist(), se.tolist()]; print(f'   {nm:56s} strength {b[0]:.2f} | lost at a dip {b[1]:+.2f} (SE {se[1]:.2f}; 95% {b[1] - 1.96 * se[1]:+.2f} to {b[1] + 1.96 * se[1]:+.2f}) | per character of space {b[2]:+.2f} ({se[2]:.2f})', flush=True)
    for nm, p, m in (('frozen measure', pd, np.ones(len(X), bool)), ('near and far ink together', pb, h)):
        MEAS = nm; S = lambda k: [x for x, z in zip(X, k) if z]; print(nm); say('all openings as written', runf(S(m), p[m], f[m])); say('qo- and o- counted as one opening', runf(S(m), p[m], fo[m])); k = m & oq; say('only the choice between qo- and o-', runf(S(k), p[k], f[k])); k = m & (f != 'q') & (f != 'o'); say('openings other than o- and qo-', runf(S(k), p[k], f[k]))
    # planted: in the merged text, a full break at true dips must be visible
    pg = np.array([x['pg'] for x in X], dtype=object); e = np.array([x['e'] for x in X]); cell = thirds(e); by = collections.defaultdict(list); [by[(p, c)].append(i) for i, (p, c) in enumerate(zip(pg, cell))]; by = [np.array(v) for v in by.values()]; R = {}
    for drop in (0, .58, 1):
        B = []
        for _ in range(15):
            s = np.arange(len(X)); [s.__setitem__(v, v[rg.permutation(len(v))]) for v in by]; p0 = pd[s]; g = fo.copy(); hit = rg.random(len(X)) < p0 * drop
            for v in by: q = v[hit[v]]; g[q] = fo[v[rg.integers(0, len(v), len(q))]]
            B.append(runf(X, p0, g)[0][1])
        R[str(drop)] = [float(np.mean(B)), float(np.std(B))]; print(f'   planted in the merged text, link broken at {drop:.0%} of true dips: {np.mean(B):+.2f} (SD {np.std(B):.2f})', flush=True)
    OUT['planted merged'] = R; top = h & (both >= np.nanquantile(both, .9)); low = h & (both < np.nanquantile(both, .7)); q = f == 'q'; pgs = pg
    def share(m, y): u = sorted(set(pgs[m])); a = np.array([[(y & m & (pgs == p)).sum(), (m & (pgs == p)).sum()] for p in u]); s = a[rg.integers(0, len(u), (2000, len(u)))].sum(1); return float(a[:, 0].sum() / a[:, 1].sum()), float((s[:, 0] / s[:, 1]).std()), int(m.sum())
    print('qo- as a share of qo- and o- together, after ...'); g3 = np.digitize(e, np.quantile(e, [.2, .8]))
    for en in (('y',), ('n',), ('r', 's'), ('l',), ('o',)):
        m = oq & np.isin(L1, en); A, B, C, E = share(m & top, q), share(m & low, q), share(m & (g3 == 0), q), share(m & (g3 == 2), q); OUT[f'qo share after -{"/".join(en)}'] = [A, B, C, E]; print(f'   -{"/-".join(en):6s} at a dip {A[0]:4.0%} (SE {A[1]:.0%}, {A[2]}) | no dip {B[0]:4.0%} ({B[1]:.0%}, {B[2]}) || narrowest fifth of spaces {C[0]:4.0%} ({C[1]:.0%}, {C[2]}) | widest fifth {E[0]:4.0%} ({E[1]:.0%}, {E[2]})')
    json.dump(OUT, open('work/T34/q_or_all.json', 'w'), indent=1)
