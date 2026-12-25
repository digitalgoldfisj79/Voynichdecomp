"""T29 on herbal A.  Usage: python3 s171_entry_fill_real.py guardcheck | power | real
GUARD: on each page the interior words, in order, are turned round by a random step and laid back into the same lines (first and last words stay): neighbours stay neighbours, place is lost."""
import sys, json, collections, numpy as np, pickle, os
os.chdir('/home/claude'); src = open('scripts/s170_entry_fill.py').read().split("if __name__ ==")[0]; exec(compile(src, 's170', 'exec'), globals()); MODE = sys.argv[1]
def turn(pages, rg):
    out = []
    for p in pages:
        I = [w for l in p if len(l) > 2 for w in l[1:-1]]; k = int(rg.integers(len(I))) if I else 0; I = I[k:] + I[:k]; j = 0; q = []
        for l in p:
            if len(l) > 2: q.append([l[0]] + I[j:j + len(l) - 2] + [l[-1]]); j += len(l) - 2
            else: q.append(list(l))
        out.append(q)
    return out
def guarded(pages, units, seed, n=400, lastline=None):
    R = measure(pages, units, lastline); rg = np.random.default_rng(seed); G = collections.defaultdict(list)
    for _ in range(n): r = measure(turn(pages, rg), units, lastline); [G[k].append(r[k][0]) for k in KEYS]
    for k in KEYS: m, s = float(np.mean(G[k])), float(np.std(G[k], ddof=1)); R[k] = R[k] + ((R[k][0] - m) / s, m, s)
    return R
def herbalA(layer):
    s = open('scripts/s147_row_test.py').read().split("rg = np.random.default_rng(20262600")[0]; ns = {'__name__': 'R'}; keep = sys.argv; sys.argv = ['x', 'real']; exec(compile(s, 's147', 'exec'), ns); sys.argv = keep; rows = ns['herbalA'](layer); P = collections.OrderedDict(); last = set()
    for i, (pg, pf, ws) in enumerate(rows):
        P.setdefault(pg, []).append(ws)
        if i + 1 == len(rows) or rows[i + 1][0] != pg or rows[i + 1][1]: last.add(i)
    return list(P.values()), last, ns['U'], list(P)
def smaller(t): a, b = t[2], t[3]; return a if abs(a) < abs(b) else b
if __name__ == '__main__':
    if MODE == 'guardcheck':
        T = pickle.load(open('work/T28_texts.pkl', 'rb'))['T']; rg = np.random.default_rng(5); z = []
        for k in ('GEO Macer, verse herbal', 'GEO Judocus prose 1425'):
            for _ in range(12): r = guarded(rewrap(T[k]['blocks'][:40], rg), list, int(rg.integers(1e9)), 60); z += [smaller(r[q]) for q in KEYS]
        print('guarded z on rewrapped text:', len(z), 'readings, SD', round(float(np.std(z)), 2), 'largest', round(max(map(abs, z)), 2), 'over 3:', sum(abs(x) >= 3 for x in z), 'over 2:', sum(abs(x) >= 2 for x in z))
    if MODE == 'power':
        P, last, U, _ = herbalA('ZLZB'); rg = np.random.default_rng(171); OUT = {}
        base = [measure(shuffle_inside(P, rg), U, last) for _ in range(100)]; OUT['nothing planted'] = {k: [r[k][2] for r in base] for k in KEYS}; print('nothing planted: SD of z', {k: round(float(np.std(OUT['nothing planted'][k])), 2) for k in KEYS if k.split()[1] in ('STOCK', 'COPY')})
        for kind in ('stock', 'copy'):
            for share in (.5, .3, .2, .1):
                r = [measure(fill(shuffle_inside(P, rg), rg, kind, share, 'late', U), U, last) for _ in range(200 if share == .5 else 60)]; OUT[f'{kind} {share}'] = {k: [q[k][2] for q in r] for k in KEYS}; o = OUT[f'{kind} {share}']; m = 'STOCK' if kind == 'stock' else 'COPY'
                print(f'{kind} fill in {share:.0%} of lines: PLACE {m} mean {np.mean(o["PLACE " + m]):+.1f} SD, found {np.mean(np.array(o["PLACE " + m]) >= 3):.0%} | ROOM {m} mean {np.mean(o["ROOM " + m]):+.1f}, found {np.mean(np.array(o["ROOM " + m]) >= 3):.0%} | PLACE ONEOFF {np.mean(o["PLACE ONEOFF"]):+.1f} | PLACE OWN {np.mean(o["PLACE OWN"]):+.1f} | effect sizes {np.mean([q["PLACE " + m][0] for q in r]):+.3f}, {np.mean([q["ROOM " + m][0] for q in r]):+.4f}')
        json.dump(OUT, open('work/T29_power.json', 'w'))
    if MODE == 'real':
        OUT = {}
        for layer in ('ZLZB', 'TTLI'):
            P, last, U, names = herbalA(layer); R = guarded(P, U, 2912, 400, last); OUT[layer] = R; print(f'\n{layer}: {len(P)} pages, {R["lines"]} lines, {R["interior words"]} interior vords')
            for k in KEYS: e, sd, z, zg, gm, gs = R[k]; print(f'  {k:14s} {e:+.4f} (shuffle SD {sd:.4f}; {z:+.1f} SD | guard {zg:+.1f} SD) used {smaller(R[k]):+.1f}')
            for n in NAMES: print(f'  level {n:7s} first half {R["level " + n][0]:+.3f}, second half {R["level " + n][1]:+.3f}')
            A = scores(P, U); nn, ix = A['n'], A['idx']; big = nn >= 5; prof = {}
            for nm, m in (('first', ix == 0), ('2nd', ix == 1), ('3rd', (ix == 2) & (ix < nn - 2)), ('4th', (ix == 3) & (ix < nn - 2)), ('5th', (ix == 4) & (ix < nn - 2)), ('6th on', (ix >= 5) & (ix < nn - 2)), ('last but one', (ix == nn - 2)), ('last', ix == nn - 1)): m = m & big; prof[nm] = [int(m.sum())] + [float(A['S'][j][m].mean()) for j in range(4)]; print(f'    {nm:13s} n {prof[nm][0]:5d}  OWN {prof[nm][1]:+.3f}  STOCK {prof[nm][2]:+.2f}  ONE-OFF {prof[nm][3]:.1%}  COPY {prof[nm][4]:.1%}')
            OUT[layer]['profile'] = prof
        json.dump(OUT, open('work/T29_real.json', 'w'), indent=1)
