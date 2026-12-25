"""T26 follow-up, POST HOC and descriptive: where herbal A's interior place effect sits (by role), and whether the second and penultimate places differ only through their neighbours.
Usage: python3 -I s148_row_roles.py"""
import sys, json, collections, importlib.util, numpy as np
sys.argv = ['x', 'none']; spec = importlib.util.spec_from_file_location('R', 'scripts/s147_row_test.py')
src = open('scripts/s147_row_test.py').read().split("rg = np.random.default_rng(20262600")[0]; ns = {'__name__': 'R'}; sys.argv = ['x', 'real']; exec(compile(src, 's147', 'exec'), ns); herbalA, CODERS, roles5, mi, U = ns['herbalA'], ns['CODERS'], ns['roles5'], ns['mi'], ns['U']
rg = np.random.default_rng(20262650); A = herbalA(); NAMES = ['SECOND', 'EARLY', 'MIDDLE', 'LATE', 'PENULT']; OUT = {}
for cd in ('K', 'F'):
    code = CODERS[cd]; lab = {}; rows = []                                         # one row per interior vord: kind, role, line id, last glyph of the vord before, first glyph of the vord after
    L = [(pf, ws) for _, pf, ws in A if len(ws) >= 5]
    for li, (pf, ws) in enumerate(L):
        r = roles5(len(ws))
        for i in range(1, len(ws) - 1): rows.append((lab.setdefault(code(ws[i], False), len(lab)), r[i], li, U(ws[i - 1])[-1], U(ws[i + 1])[0]))
    K = len(lab); kind = np.array([x[0] for x in rows]); role = np.array([x[1] for x in rows]); line = np.array([x[2] for x in rows]); inv = {v: k for k, v in lab.items()}
    def strat(v): d = {}; return np.array([d.setdefault(x, len(d)) for x in v])
    prevg = strat([x[3] for x in rows]); nextg = strat([x[4] for x in rows]); order = np.argsort(line, kind='stable'); starts = np.flatnonzero(np.r_[True, line[order][1:] != line[order][:-1]]); ends = np.r_[starts[1:], len(order)]
    def shuffled_kind():
        k = kind.copy()
        for a, b in zip(starts, ends): ix = order[a:b]; k[ix] = rg.permutation(k[ix])
        return k
    print(f'\n== coding {cd}: interior vords {len(rows)}, kinds {K}'); res = {}
    for r_, nm in enumerate(NAMES):
        is_r = (role == r_).astype(int); obs = mi(kind, is_r, K, 2); nl = [mi(shuffled_kind(), is_r, K, 2) for _ in range(300)]; z = (obs - np.mean(nl)) / np.std(nl, ddof=1)
        sh = collections.Counter(kind[role == r_]); allc = collections.Counter(kind); n = int((role == r_).sum()); top = sorted(allc, key=lambda k: -allc[k])[:8]
        res[nm] = dict(n=n, effect=round(float(obs - np.mean(nl)), 5), null_sd=round(float(np.std(nl, ddof=1)), 5), z=round(float(z), 1), shares={inv[k]: (round(sh[k] / n, 3), round(allc[k] / len(rows), 3)) for k in top})
        print(f"  {nm:7s} n {n:4d} | against the other interior places {obs - np.mean(nl):+.4f} bits (null SD {np.std(nl, ddof=1):.4f}; {z:+.1f} SD) | share here / all interior: " + ', '.join(f"{inv[k]} {100 * sh[k] / n:.0f}/{100 * allc[k] / len(rows):.0f}" for k in top))
    def cmi(flag, stratum):                                                        # information between kind and a place flag inside strata of a neighbour's glyph, against the flag dealt again inside each stratum
        def val(f): return sum((stratum == s).mean() * mi(kind[stratum == s], f[stratum == s], K, 2) for s in np.unique(stratum))
        obs = val(flag); nl = []
        for _ in range(500):
            f = flag.copy()
            for s in np.unique(stratum): ix = np.flatnonzero(stratum == s); f[ix] = rg.permutation(f[ix])
            nl.append(val(f))
        return round(float(obs - np.mean(nl)), 5), round(float(np.std(nl, ddof=1)), 5), round(float((obs - np.mean(nl)) / np.std(nl, ddof=1)), 1)
    one = np.zeros(len(rows), dtype=int)
    for nm, r_, st, what in (('SECOND', 0, prevg, 'given the last glyph of the vord before'), ('PENULT', 4, nextg, 'given the first glyph of the vord after'), ('SECOND', 0, one, 'no neighbour held'), ('PENULT', 4, one, 'no neighbour held')):
        e = cmi((role == r_).astype(int), st); res[f'{nm} {what}'] = e; print(f'  {nm} against the rest, {what}: {e[0]:+.4f} bits (null SD {e[1]:.4f}; {e[2]:+.1f} SD)')
    OUT[cd] = res
json.dump(OUT, open('work/s148_roles.json', 'w'), indent=1)
