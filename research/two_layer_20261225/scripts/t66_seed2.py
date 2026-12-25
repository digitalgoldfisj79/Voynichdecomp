"""T66: front = opener + mark. usage: t66_two_pieces.py dev | held <variant> <section 0-3>"""
import sys
JB6, CH6, SX6 = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else ''), (int(sys.argv[3]) if len(sys.argv) > 3 else None)
_s = open('/home/claude/fresh_20261223/scripts/t65_leaf_reuse.py').read().split("\nif JB == 'dev':")[0]; sys.argv = ['x', 'none']; exec(_s)
BEN, TAL = {'ch', 'sh'}, MARK - {'ch', 'sh'}
def cut_mark(f):
    """opener, mark; mark None = a stop (dotted) opener"""
    g = glyphs(f); k = [i for i, x in enumerate(g) if x in MARK]
    return (''.join(g[:k[-1]]), ''.join(g[k[-1]:])) if k else (f, None)
def cut_naive(f): g = glyphs(f); return (g[0] if g else '', ''.join(g[1:]) or None)
def cls(strip, o, q):
    g = set(glyphs(o))
    if strip == 'A': return 'nothing' if not o else 'bench' if g & BEN else 'tall' if g & TAL else 'plain'
    if strip == 'B': return 'nothing ' + q if not o else 'marked' if g & MARK else 'plain'
R33 = [d for d in ALLR if not LOW(d)]
W1 = {k: c / 33 for k, c in collections.Counter(d[0] for d in R33).items()}; W2 = {k: c / 33 for k, c in collections.Counter(d[1] for d in R33).items()}; WT = {k: c / 36 for k, c in collections.Counter(sum(d) for d in ALLR).items()}
def leaves6(L, props, op, strip, naive=False, least=12):
    cut = cut_naive if naive else cut_mark; O, U, M, C = (collections.defaultdict(collections.Counter) for _ in range(4)); C = collections.Counter(); T = collections.Counter(); raw = []
    for _, lines in L:
        for para, ln in lines:
            for i, w in enumerate(ln):
                if not re.fullmatch(r'[a-wyz]+', w): continue
                fr, sg = split(w)
                if sg is None: continue
                C[sg] += 1; o, m = cut(fr); q = KIND['K2'](sg); r = row_of(ln[i - 1] if i else None, i == 0, para); c = (o, m is None); O[(r, q if op == 'O14' else '')][c] += 1; U[r][c] += 1; raw.append((o, m, q)); T[o] += 1
    top3 = [o for o, _ in T.most_common(3)]; cl = (lambda o, q: o if o in top3 else 'other') if naive else (lambda o, q: cls(strip, o, q))
    for o, m, q in raw:
        if m is not None: M[cl(o, q)][m] += 1
    qs = KINDS['K2'] if op == 'O14' else ['']; ways = WT if op == 'T7' else W1; signs = [s for s, _ in sorted(C.items(), key=lambda x: (-x[1], x[0]))]
    return dict(zip(props, signs)), {(r, q): fillw(O[(r, q)] if sum(O[(r, q)].values()) >= least else U[r], ways) for r in ROWS7 for q in qs}, {k: fillw(c, W2) for k, c in M.items()}, cl
def cells6(l1, lo, ls): return len(l1) + sum(len(r) for r in lo.values()) + sum(len(r) for r in ls.values())
def write6(L, content, lv, op, st):
    l1, lo, ls, cl = lv; P, said = [], []
    for (f, lines), items in zip(L, content):
        pg, sg, it = [], [], iter(items)
        for para, ln in lines:
            out, so, prev, pf = [], [], None, None
            for i in range(len(ln)):
                prop = next(it); s = l1[prop]; q = KIND['K2'](s); d = (rng.randint(1, 6), rng.randint(1, 6)); st['vords'] += 1; st['glances'] += 1
                if LOW(d) and pf is not None: fr = pf
                else:
                    o, stop = lo[(row_of(prev, i == 0, para), q if op == 'O14' else '')][sum(d) if op == 'T7' else d[0]]; st['glances'] += 1; k = cl(o, q)
                    if stop or k not in ls: fr = o
                    else: fr = o + ls[k][d[1]]; st['glances'] += 1
                w = fr + s; out.append(w); so.append(prop); prev, pf = w, fr
            pg.append(out); sg.append(so)
        P.append(pg); said.append(sg)
    return P, said
ALLF = {f for on in S for f, s in (split(w) for _, lines in S[on] for _, ln in lines for w in ln if re.fullmatch(r'[a-wyz]+', w)) if s}
def draws6(op, strip, naive, parts, ents):
    Ws, rb, st, cz = [], [0, 0], collections.Counter(), 0
    for e in ents:
        W = {}
        for j, (on, frm) in enumerate(parts):
            k = len(e) // 2 if j else 0; lv = leaves6(S[frm], PL, op, strip, naive); W[on], sd = write6(S[on], pour_items(S[on], e[k:] + e[:k], set()), lv, op, st); o, n = readback(W[on], sd, lv[0]); rb[0] += o; rb[1] += n; cz = cells6(*lv[:3])
        Ws.append(W)
    return Ws, rb, st['glances'] / st['vords'], cz
def fronts6(Ws, parts):
    a = [f for on, _ in parts for _, x in mkp(Ws[0], on) for f, s in map(split, x) if s]; return len(set(a)), np.mean([f not in ALLF for f in a])
if JB6 == 'dev':
    rng = random.Random(66); nr = np.random.default_rng(66); parts = [('B', 'A')]; J = joiner(parts); real = {'B': plain(S['B'])}; rc = {'B': card(real['B'])}; X = chunks(J(real), 60); ents = [rng.sample(ENT, len(ENT)) for _ in range(20)]
    def show(nm, Ws, rb, gl, cz):
        c, ok_ = rows_(Ws, rc); a = [auc(X, chunks(J(W), 60)) for W in Ws]; nf, un = fronts6(Ws, parts); v = c['B']
        print(f"{nm:12s} rows {int(ok_.sum())} {v.round(2).tolist()} | types+one-offs {(v[2]+v[3])/2:.3f} | classifier 60 {np.mean(a):.3f} ({sdv(a):.3f}) | cells {cz} | glances {gl:.2f} | read-back {rb[0]}/{rb[1]} | different fronts {nf}, never in ms {un:.1%}", flush=True)
    Ws, rb, _, cz = draws5('none', 'kind', 'same', parts, ents); print('rows:', ROWS); show('present', Ws, rb, 1.92, cz)
    for op in ('O7', 'O14', 'T7'):
        for strip in 'AB': show(op + strip, *draws6(op, strip, False, parts, ents))
    l1, lo, ls, cl = leaves6(S['A'], PL, 'O7', 'A'); p = lambda c: (c[0] or '-') + ('.' if c[1] else '')
    print('\nO7 openers'); [print('  ', r, [p(x) for _, x in sorted(v.items())]) for (r, _), v in lo.items()]; print('strip A'); [print('  ', k, [x for _, x in sorted(v.items())]) for k, v in ls.items()]
if JB6 == 'held':
    op, strip = CH6[:-1], CH6[-1]; rng = random.Random(4242); nr = np.random.default_rng(4242)
    SECS = {'B herbal': [('A', 'B'), ('B', 'A')], 'herbal A': [('X', 'Y'), ('Y', 'X')], 'bathing (leaves from stars)': [('bath', 'stars')], 'stars (leaves from bathing)': [('stars', 'bath')]}; sec, parts = list(SECS.items())[SX6]
    J = joiner(parts); real = {on: plain(S[on]) for on, _ in parts}; rc = {on: card(v) for on, v in real.items()}; XX = {n: chunks(J(real), n) for n in (120, 60)}; ents = [rng.sample(ENT, len(ENT)) for _ in range(20)]; m = ties(real, parts); R = {'sec': sec, 'ms': m, 'chosen': CH6}
    print(f"== {sec} | rows {ROWS} | front tie manuscript {m[1]:.3f} ({m[2]:.3f})", flush=True)
    for nm, fn in (('present', lambda: draws5('none', 'kind', 'same', parts, ents)), ('chosen ' + CH6, lambda: draws6(op, strip, False, parts, ents)), ('naive cut', lambda: draws6(op, strip, True, parts, ents))):
        Ws, rb, gl, cz = fn(); gl = 1.92 if nm == 'present' else gl; c, ok_ = rows_(Ws, rc); o2 = [int(rows_(Ws[i::2], rc)[1].sum()) for i in (0, 1)]; a = {n: [auc(XX[n], chunks(J(W), n)) for W in Ws] for n in XX}; t = np.array([ties(W, parts) for W in Ws[:10]]); nf, un = fronts6(Ws, parts); one = [rows_([W], rc)[0] for W in Ws]; sd = {o: np.std([x[o] for x in one], 0, ddof=1) for o in c}
        R[nm] = dict(card=c, card_sd=sd, held=ok_.tolist(), auc=a, ties=t, cells=cz, glances=gl, readback=rb, fronts=nf, unseen=un, sample=Ws[0])
        print(f"{nm:12s} rows {int(ok_.sum())} {o2} out {[r for r, x in zip(ROWS, ok_) if not x]} | " + ' | '.join(f"{o} {x.round(2).tolist()} SD {sd[o].round(2).tolist()}" for o, x in c.items()) + f" | classifier 120 {np.mean(a[120]):.3f} ({sdv(a[120]):.3f}) 60 {np.mean(a[60]):.3f} | front tie {t[:,1].mean():.3f} | cells {cz} | glances {gl:.2f} | read-back {rb[0]}/{rb[1]} | different fronts {nf}, never in ms {un:.1%}", flush=True)
    pickle.dump(R, open('/home/claude/fresh_20261223/work/t66_seed2_%d.pkl' % SX6, 'wb'))
