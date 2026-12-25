"""T34: guards on the narrower finding (qo- or o-, found after the registered test).   Usage: python3 s231_qo_guard.py"""
import sys; exec(compile(open('/home/claude/scripts/s230_q_or_all.py').read().rsplit("if __name__ ==", 1)[0], 's230', 'exec'), globals())
if __name__ == '__main__':
    X = [x for x in load4() if x['R'][0] == 'o' or x['R'][:2] == ['q', 'o']]; rg = np.random.default_rng(3431); OUT = {}; J = np.array([x['J'] for x in X]); Y = labels(); fj = farjump()[0]; F = np.array([fj.get(x['id'], np.nan) for x in X]); y2 = np.array(list(Y.values()), float); lf = logit(np.array([fj.get(i, np.nan) for i in Y]), y2 / 2); has = np.isfinite(F); pf = 1 / (1 + np.exp(-(lf[0] + lf[1] * np.nan_to_num(F)))); pd, _ = dipodds(J); f = np.array([x['R'][0] for x in X], dtype=object)
    def say(nm, m, p, w='e'): XX = [x for x, z in zip(X, m) if z]; b, se = runf(XX, p[m], f[m], w); OUT[nm] = [float(b[1]), float(se[1]), int(m.sum())]; print(f'   {nm:50s} n {m.sum():5d} | lost at a dip {b[1]:+.2f} (SE {se[1]:.2f}; {b[1] / se[1]:.1f} SE)', flush=True)
    al = np.ones(len(X), bool); H = np.array([x['H'] for x in X]); bath = np.array([x['pg'][:3] in ('f75', 'f76', 'f77', 'f78', 'f79', 'f80', 'f81', 'f82', 'f83', 'f84') for x in X]); say('frozen measure', al, pd); say('FAR INK ONLY', has, pf); say('space by boxes', al, pd, 'eb'); say('hand 2', H == '2', pd); say('hand 2, bathing pages', (H == '2') & bath, pd); say('hand 3', H == '3', pd); say('hand 2, far ink', (H == '2') & has, pf); say('hand 3, far ink', (H == '3') & has, pf)
    e = np.array([x['e'] for x in X]); t3 = thirds(e); [say(f'{nm} third of spaces', t3 == k, pd) for k, nm in enumerate(('narrow', 'middle', 'wide'))]
    q = f == 'q'; L1 = np.array([x['L'][-1] for x in X]); pg = np.array([x['pg'] for x in X])
    def share(m): u = sorted(set(pg[m])); a = np.array([[(q & m & (pg == p)).sum(), (m & (pg == p)).sum()] for p in u]); s = a[rg.integers(0, len(u), (1000, len(u)))].sum(1); return [float(a[:, 0].sum() / a[:, 1].sum()), float((s[:, 0] / s[:, 1]).std()), int(m.sum())]
    for nm, v in (('near jump', J), ('far ink', F)):
        ok = np.isfinite(v); g = np.full(len(v), -1); g[ok] = np.digitize(v[ok], np.quantile(v[ok], [.2, .4, .6, .8])); print(f'share of qo- by fifths of the {nm}, much lighter to much darker')
        for en in (('y',), ('n', 'r', 's')): r = [share((g == k) & np.isin(L1, en)) for k in range(5)]; OUT[f'fifths {nm} -{"".join(en)}'] = r; print(f'   after -{"/-".join(en):8s} ' + '  '.join(f'{a:4.0%} ({b:.0%})' for a, b, _ in r))
    r = [share(np.ones(len(X), bool)), share(pd > .5), share(pd < .2)]; OUT['overall'] = r; print('all endings together: qo- share', f'{r[0][0]:.0%}; at likely dips {r[1][0]:.0%} (SE {r[1][1]:.0%}); elsewhere {r[2][0]:.0%} ({r[2][1]:.0%})')
    by = collections.defaultdict(list); [by[(p, c)].append(i) for i, (p, c) in enumerate(zip(pg, t3))]; by = [np.array(v) for v in by.values()]; R = []
    for _ in range(40): s = np.arange(len(X)); [s.__setitem__(v, v[rg.permutation(len(v))]) for v in by]; R.append(runf(X, pd[s], f)[0][1])
    OUT['dealt at random'] = [float(np.mean(R)), float(np.std(R)), float(np.min(R))]; print(f'jumps dealt at random inside page and space, 40 times: {np.mean(R):+.2f} (SD {np.std(R):.2f}), lowest {np.min(R):+.2f}')

    print('chance of a dip compared only inside the same page and third of the space (takes out: pages with more dips have a weaker link)')
    A = load4()
    for nm, keep in (('all openings', lambda x: True), ('only qo- or o-', lambda x: x['R'][0] == 'o' or x['R'][:2] == ['q', 'o']), ('other openings', lambda x: x['R'][0] not in 'qo')):
        for tag, src in (('near ink', 'n'), ('far ink', 'f')):
            Z = [x for x in A if keep(x) and (src == 'n' or np.isfinite(fj.get(x['id'], np.nan)))]; v = np.array([x['J'] if src == 'n' else fj[x['id']] for x in Z]); q0 = dipodds(v)[0] if src == 'n' else 1 / (1 + np.exp(-(lf[0] + lf[1] * v))); pz = np.array([x['pg'] for x in Z]); cz = thirds(np.array([x['e'] for x in Z])); c = q0.copy()
            for u in set(zip(pz, cz)): k = (pz == u[0]) & (cz == u[1]); c[k] -= q0[k].mean()
            b, se = runf(Z, c, np.array([x['R'][0] for x in Z], dtype=object)); OUT[f'inside page | {nm} | {tag}'] = [float(b[1]), float(se[1]), float(b[0]), len(Z)]; print(f'   {nm:16s} {tag:9s} n {len(Z):5d} | lost at a dip {b[1]:+.2f} (SE {se[1]:.2f}; {b[1] / se[1]:.1f} SE) of a strength of {b[0]:.2f}', flush=True)
    json.dump(OUT, open('work/T34/qo_guard.json', 'w'), indent=1)
