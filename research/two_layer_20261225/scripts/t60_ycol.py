"""T60: a separate column for -y on the fronts leaf. mode dev = half B only (dial 11 or 18 cells); mode held ycells."""
import sys
JOB, ARG = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else 'S11'); sys.argv = ['x', 'none']
exec(open('/home/claude/fresh_20261223/scripts/t59_run.py').read().split("\nSEC = {'B herbal'")[0])
NS = {p: [w for h in ('ab', 'ba') for i in range(5) for pg in build(f'{p}{h}_{i}')[1] for l in pg for w in l] for p in 'nc'}
COLS = {'old': (lambda s: 'e' if s[0] == 'e' else 'rest', ['e', 'rest']), 'y': (lambda s: s[0] if s[0] in 'ey' else 'rest', ['e', 'y', 'rest']), 'placebo': (lambda s: s[0] if s[0] in 'ea' else 'rest', ['e', 'a', 'rest'])}
def leaves3(L, props, col, yg, least=12):
    kf, ks = COLS[col]; Fq = collections.defaultdict(collections.Counter); U = collections.defaultdict(collections.Counter); C = collections.Counter()
    for _, lines in L:
        for para, ln in lines:
            for i, w in enumerate(ln):
                if not re.fullmatch(r'[a-wyz]+', w): continue
                fr, sg = split(w)
                if sg is None: continue
                C[sg] += 1; r = row_of(ln[i - 1] if i else None, i == 0, para); Fq[(r, kf(sg))][fr] += 1; U[r][fr] += 1
    signs = [s for s, _ in sorted(C.items(), key=lambda x: (-x[1], x[0]))]; assert len(signs) >= len(props); g = {q: (yg if q in ('y', 'a') else 'S11') for q in ks}
    return dict(zip(props, signs)), {(r, q): fill(Fq[(r, q)] if sum(Fq[(r, q)].values()) >= least else U[r], g[q]) for r in ROWS7 for q in ks}, g
def write3(L, content, l1, l2, g, col):
    kf = COLS[col][0]; P, said = [], []
    for (f, lines), items in zip(L, content):
        pg, sg, it = [], [], iter(items)
        for para, ln in lines:
            out, so, prev, pf = [], [], None, None
            for i in range(len(ln)):
                prop = next(it); s = l1[prop]; q = kf(s); d = (rng.randint(1, 6), rng.randint(1, 6))
                fr = pf if d[0] == d[1] and d[0] <= 3 and pf is not None else l2[(row_of(prev, i == 0, para), q)][gread(g[q], d)]
                w = fr + s; out.append(w); so.append(prop); prev, pf = w, fr
            pg.append(out); sg.append(so)
        P.append(pg); said.append(sg)
    return P, said
def make3(lst, col, yg, on, frm, ent):
    L = S[on]
    if lst == 'CEIL':
        c = signs_of(S[frm]); ks = sorted(c, key=lambda k: (-c[k], k)); props = [f'#{i}' for i in range(len(ks))]; ns = [sum(len(l) for _, l in ls) for _, ls in L]; its = rng.choices(props, weights=[c[k] for k in ks], k=sum(ns)); cont, j = [], 0
        for n in ns: cont.append(its[j:j + n]); j += n
    else: props = LISTS[lst]; cont = pour_items(L, ent, set() if lst == 'S0' else RULE)
    l1, l2, g = leaves3(S[frm], props, col, yg); P, sd = write3(L, cont, l1, l2, g, col); ok, n = readback(P, sd, l1); return P, (ok, n), ncells(l1, l2)
NM = {'S0': 'plain', 'S1': 'small words', 'CEIL': "ms's own rates"}
def draws3(lst, col, yg, parts, ents):
    Ws, rb, cz = [], [0, 0], 0
    for e in ents:
        W = {}
        for j, (on, frm) in enumerate(parts): k = len(e) // 2 if j else 0; W[on], (o, n), cz = make3(lst, col, yg, on, frm, e[k:] + e[:k]); rb[0] += o; rb[1] += n
        Ws.append(W)
    return Ws, rb, cz
def joiner(parts): allf = sorted([(f, on, i) for on, _ in parts for i, (f, _) in enumerate(S[on])], key=lambda x: fkey(x[0])); return lambda W: words([W[on][i] for f, on, i in allf])
def yf(ws): c = collections.Counter(split(w)[0] for w in ws if split(w)[1] == 'y'); n = sum(c.values()); return n, len(c), (c[''] + c['d']) / n if n else 0
def rows_(Ws, rc): m = {on: np.mean([card(W[on]) / rc[on] for W in Ws], 0) for on in rc}; ok = np.all([(v >= lo) & (v <= hi) for v in m.values()], 0); return m, ok
sdv = lambda v: float(np.std(v, ddof=1)) if len(v) > 1 else float('nan')
if __name__ == '__main__' and JOB == 'dev':
    rng = random.Random(61); parts = [('B', 'A')]; J = joiner(parts); real = {'B': plain(S['B'])}; rc = {'B': card(real['B'])}; X = chunks(J(real), 60); ents = [rng.sample(ENT, len(ENT)) for _ in range(20)]
    print(f"half B only: {len(X)} chunks of 60 | manuscript -y: n {yf(J(real))[0]}, fronts {yf(J(real))[1]}, bare y or dy {yf(J(real))[2]:.0%}")
    for lst in ('S1', 'S0'):
        for col, yg in (('old', 'S11'), ('y', 'S11'), ('y', 'H18')):
            Ws, rb, cz = draws3(lst, col, yg, parts, ents); m, ok = rows_(Ws, rc); a = [auc(X, chunks(J(W), 60)) for W in Ws]; y = np.mean([yf(J(W)) for W in Ws], 0)
            print(f"{NM[lst]:12s} {col:4s} {yg}: rows {int(ok.sum())} out {[r for r, x in zip(ROWS, ok) if not x]} | classifier {np.mean(a):.3f} (SD {sdv(a):.3f}) | {m['B'].round(2).tolist()} | cells {cz} | read-back {rb[0]}/{rb[1]} | -y: n {y[0]:.0f}, fronts {y[1]:.0f}, bare {y[2]:.0%}", flush=True)
if __name__ == '__main__' and JOB == 'held':
    rng = random.Random(6060); R = {'ycells': ARG}; ND = 20
    for sec, parts in {'B herbal': [('A', 'B'), ('B', 'A')], 'herbal A': [('X', 'Y'), ('Y', 'X')], 'bathing (leaves from stars)': [('bath', 'stars')], 'stars (leaves from bathing)': [('stars', 'bath')]}.items():
        J = joiner(parts); real = {on: plain(S[on]) for on, _ in parts}; rc = {on: card(v) for on, v in real.items()}; rw = J(real); XX = {n: chunks(rw, n) for n in (120, 60)}; G = {n: gate(XX[n], 500) for n in XX}; ents = [rng.sample(ENT, len(ENT)) for _ in range(ND)]; R[sec] = {'gate': G, 'ms_y': yf(rw)}
        fl = float(np.mean([D(real_f, real[on]) for on, frm in parts for real_f in [plain(S[frm])]])); R[sec]['floor'] = fl
        print(f"\n== {sec}: {len(rw)} vords | split bars 120: {G[120][0] + 2 * G[120][1]:.3f} (SD {G[120][1]:.3f}), 60: {G[60][0] + 2 * G[60][1]:.3f} (SD {G[60][1]:.3f}) | D floor {fl:.3f} | manuscript -y: n {yf(rw)[0]}, fronts {yf(rw)[1]}, bare y or dy {yf(rw)[2]:.0%}", flush=True)
        for lst, col in (('S0', 'old'), ('S0', 'y'), ('S0', 'placebo'), ('S1', 'old'), ('S1', 'y'), ('S1', 'placebo'), ('CEIL', 'old'), ('CEIL', 'y')):
            Ws, rb, cz = draws3(lst, col, ARG, parts, ents); m, ok = rows_(Ws, rc); ok2 = [int(rows_(Ws[i::2], rc)[1].sum()) for i in (0, 1)]; Y = {n: [chunks(J(W), n) for W in Ws] for n in XX}; a = {n: [auc(XX[n], y) for y in Y[n]] for n in XX}; pb = {}
            for n in XX:
                nu = []
                for r in range(100): Z = np.vstack([XX[n], Y[n][r % ND]]); ix = np.array(rng.sample(range(len(Z)), len(Z))); nu.append(auc(Z[ix[:len(XX[n])]], Z[ix[len(XX[n]):]]))
                pb[n] = float(np.percentile(nu, 95))
            d = [float(np.mean([D(W[on], real[on]) for on in real])) for W in Ws]; y = np.mean([yf(J(W)) for W in Ws], 0).tolist()
            R[sec][(lst, col)] = dict(card=m, held=ok.tolist(), held_halves=ok2, auc=a, perm=pb, D=d, y=y, cells=cz, readback=rb, sample=Ws[0])
            print(f"{NM[lst]:14s} {col:8s} rows {int(ok.sum())} (split draws {ok2}) out {[r for r, x in zip(ROWS, ok) if not x]} | classifier 120: {np.mean(a[120]):.3f} (SD {sdv(a[120]):.3f}; permuted bar {pb[120]:.3f}) 60: {np.mean(a[60]):.3f} (SD {sdv(a[60]):.3f}; bar {pb[60]:.3f}) | D {np.mean(d):.3f} | -y n {y[0]:.0f}, fronts {y[1]:.0f}, bare {y[2]:.0%} | cells {cz} | read-back {rb[0]}/{rb[1]} | " + ' | '.join(f"{o} {v.round(2).tolist()}" for o, v in m.items()), flush=True)
        for p, nm in (('n', 'Naibbe Nat. Hist.'), ('c', 'Naibbe Caesar')):
            sz = len(rw); Ws = []
            for i in range(max(1, min(5, len(NS[p]) // sz))):
                W, j = {}, i * sz
                for on, _ in parts: W[on] = pour(S[on], NS[p], j); j += len(words(real[on]))
                Ws.append(W)
            m, ok = rows_(Ws, rc); a = {n: [auc(XX[n], chunks(J(W), n)) for W in Ws] for n in XX}; R[sec][nm] = dict(card=m, held=ok.tolist(), auc=a, D=[float(np.mean([D(W[on], real[on]) for on in real])) for W in Ws]); print(f"{nm:23s} rows {int(ok.sum())} | classifier 120: {np.mean(a[120]):.3f} 60: {np.mean(a[60]):.3f} | D {np.mean(R[sec][nm]['D']):.3f} | {len(Ws)} texts", flush=True)
    pickle.dump(R, open('/home/claude/fresh_20261223/work/t60_held.pkl', 'wb'))
