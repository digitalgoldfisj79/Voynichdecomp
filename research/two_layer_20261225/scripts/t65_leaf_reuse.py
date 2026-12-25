import sys, io, contextlib, pickle
JB, CH = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else 'S6:both'); SX = int(sys.argv[3]) if len(sys.argv) > 3 else None
src = open('/home/claude/fresh_20261223/scripts/t64_page_tie.py').read().split("\nSEC = {'B herbal'")[0]; exec(src)
ALLR = [(a, b) for a in range(1, 7) for b in range(1, 7)]
TRIG = {'none': lambda d: False, 'D3': lambda d: d[0] == d[1] and d[0] >= 4, 'T6': lambda d: d[0] == 6, 'S6': lambda d: 6 in d, 'H': lambda d: d[0] >= 4}
LOW = lambda d: d[0] == d[1] and d[0] <= 3
leaf_of = lambda f: re.match(r'f\d+|fRos', f).group(0)
def fillw(cnt, ways):
    n = sum(cnt.values()); left = {f: c / n for f, c in cnt.items()}; row = {}
    for c, p in sorted(ways.items(), key=lambda x: (-x[1], x[0])): f = max(sorted(left), key=lambda f: left[f]); row[c] = f; left[f] -= p
    return row
def leaves5(L, props, dose, least=12):
    if dose in ('none', 'D3'): return leaves2(L, props, 'K2', 'S11')
    use = [sum(d) for d in ALLR if not TRIG[dose](d) and not LOW(d)]; ways = {(t,): c / len(use) for t, c in collections.Counter(use).items()}
    Fq, U, C = collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter), collections.Counter()
    for _, lines in L:
        for para, ln in lines:
            for i, w in enumerate(ln):
                if not re.fullmatch(r'[a-wyz]+', w): continue
                fr, sg = split(w)
                if sg is None: continue
                C[sg] += 1; r = row_of(ln[i - 1] if i else None, i == 0, para); Fq[(r, KIND['K2'](sg))][fr] += 1; U[r][fr] += 1
    signs = [s for s, _ in sorted(C.items(), key=lambda x: (-x[1], x[0]))]
    return dict(zip(props, signs)), {(r, q): fillw(Fq[(r, q)] if sum(Fq[(r, q)].values()) >= least else U[r], ways) for r in ROWS7 for q in KINDS['K2']}
def write5(L, content, l1, l2, dose, match, where, stat):
    """mem: fronts already written, by leaf and key; where 'same' leaf or 'other' (control)"""
    P, said, mem = [], [], collections.defaultdict(lambda: collections.defaultdict(list))
    for (f, lines), items in zip(L, content):
        pg, sg, it, lf = [], [], iter(items), leaf_of(f)
        for para, ln in lines:
            out, so, prev, pf = [], [], None, None
            for i in range(len(ln)):
                prop = next(it); s = l1[prop]; q = KIND['K2'](s); r = row_of(prev, i == 0, para); key = (q, r) if match == 'both' else q
                while True:
                    d = (rng.randint(1, 6), rng.randint(1, 6))
                    if LOW(d) and pf is not None: fr = pf; break
                    if TRIG[dose](d):
                        if where == 'same': pool = mem[lf][key]
                        else: ks = [k for k in mem if k != lf and mem[k][key]]; pool = mem[rng.choice(ks)][key] if ks else []
                        if pool: fr = rng.choice(pool); stat[0] += 1; break
                        continue
                    t = (sum(d),)
                    if t in l2[(r, q)]: fr = l2[(r, q)][t]; break
                stat[1] += 1; w = fr + s; out.append(w); so.append(prop); mem[lf][key].append(fr); prev, pf = w, fr
            pg.append(out); sg.append(so)
        P.append(pg); said.append(sg)
    return P, said
PL = LISTS['S0']
def draws5(dose, match, where, parts, ents):
    Ws, rb, st, cz = [], [0, 0], [0, 0], 0
    for e in ents:
        W = {}
        for j, (on, frm) in enumerate(parts):
            k = len(e) // 2 if j else 0; l1, l2 = leaves5(S[frm], PL, dose); W[on], sd = write5(S[on], pour_items(S[on], e[k:] + e[:k], set()), l1, l2, dose, match, where, st); o, n = readback(W[on], sd, l1); rb[0] += o; rb[1] += n; cz = ncells(l1, l2)
        Ws.append(W)
    return Ws, rb, st[0] / st[1], cz
mkp = lambda W, on: [(f, [w for l in W[on][i] for w in l if re.fullmatch(r'[a-wyz]+', w)]) for i, (f, _) in enumerate(S[on])]
def ties(W, parts):
    row, n = np.zeros(6), 0
    for on, _ in parts: pg = mkp(W, on); m = sum(len(w) for _, w in pg); a, b, r = tie(pg, 1), tie(pg, 0), rep(pg); row += m * np.array([a[0], b[0], b[1], r[0], r[1], r[2]]); n += m
    return row / n
if JB == 'dev':
    rng = random.Random(65); nr = np.random.default_rng(65); parts = [('B', 'A')]; J = joiner(parts); real = {'B': plain(S['B'])}; rc = {'B': card(real['B'])}; X = chunks(J(real), 60); ents = [rng.sample(ENT, len(ENT)) for _ in range(20)]; m = ties(real, parts)
    print('half B pages', [f for f, _ in S['B']], f"\nmanuscript: sign tie {m[0]:.3f} | front tie {m[1]:.3f} (null SD {m[2]:.3f}), half of it {m[1]/2:.3f} | already on page {m[3]:.1%}, over shuffle {m[4]:+.1%} (SD {m[5]:.1%})", flush=True)
    for dose, match in [('none', 'kind')] + [(d, k) for d in ('D3', 'T6', 'S6', 'H') for k in ('kind', 'both')]:
        Ws, rb, sh, cz = draws5(dose, match, 'same', parts, ents); c, ok_ = rows_(Ws, rc); a = [auc(X, chunks(J(W), 60)) for W in Ws]; t = np.array([ties(W, parts) for W in Ws[:10]]); v = t.mean(0)
        print(f"{dose:4s} {match:4s} reused {sh:4.0%} | front tie {v[1]:.3f} (draws {t[:,1].std(ddof=1):.3f}) | sign tie {v[0]:.3f} | repeats {v[3]:.1%}, over shuffle {v[4]:+.1%} | rows {int(ok_.sum())} out {[r for r, x in zip(ROWS, ok_) if not x]} {c['B'].round(2).tolist()} | classifier 60 {np.mean(a):.3f} ({sdv(a):.3f}) | cells {cz} | read-back {rb[0]}/{rb[1]}", flush=True)
if JB == 'held':
    dose, match = CH.split(':'); rng = random.Random(6565); nr = np.random.default_rng(6565); R = {'chosen': CH}
    SECS = {'B herbal': [('A', 'B'), ('B', 'A')], 'herbal A': [('X', 'Y'), ('Y', 'X')], 'bathing (leaves from stars)': [('bath', 'stars')], 'stars (leaves from bathing)': [('stars', 'bath')]}
    for sec, parts in [list(SECS.items())[SX]]:
        J = joiner(parts); real = {on: plain(S[on]) for on, _ in parts}; rc = {on: card(v) for on, v in real.items()}; XX = {n: chunks(J(real), n) for n in (120, 60)}; ents = [rng.sample(ENT, len(ENT)) for _ in range(20)]; m = ties(real, parts); R[sec] = {'ms': m}
        print(f"\n== {sec}: manuscript sign tie {m[0]:.3f}, front tie {m[1]:.3f} (null SD {m[2]:.3f}), already on page {m[3]:.1%}, over shuffle {m[4]:+.2%} (SD {m[5]:.2%}), limit {m[4]+2*m[5]:+.2%}", flush=True)
        for nm, a_ in (('as it was', ('none', 'kind', 'same')), ('D3 as approved', ('D3', 'kind', 'same')), ('chosen ' + CH, (dose, match, 'same')), ('CONTROL other leaf', (dose, match, 'other')), ('extra T6:both', ('T6', 'both', 'same'))):
            Ws, rb, sh, cz = draws5(*a_, parts, ents); c, ok_ = rows_(Ws, rc); o2 = [int(rows_(Ws[i::2], rc)[1].sum()) for i in (0, 1)]; a = {n: [auc(XX[n], chunks(J(W), n)) for W in Ws] for n in XX}; t = np.array([ties(W, parts) for W in Ws]); v = t.mean(0); R[sec][nm] = dict(card=c, held=ok_.tolist(), auc=a, ties=t, reused=sh, cells=cz, readback=rb, sample=Ws[0])
            print(f"{nm:20s} reused {sh:4.0%} | front tie {v[1]:.3f} (draws {t[:,1].std(ddof=1):.3f}) = {v[1]/m[1]:.0%} of ms | sign tie {v[0]:.3f} | repeats {v[3]:.1%}, over shuffle {v[4]:+.2%} | rows {int(ok_.sum())} {o2} out {[r for r, x in zip(ROWS, ok_) if not x]} | classifier 120 {np.mean(a[120]):.3f} ({sdv(a[120]):.3f}) 60 {np.mean(a[60]):.3f} ({sdv(a[60]):.3f}) | cells {cz} | read-back {rb[0]}/{rb[1]} | " + ' | '.join(f"{o} {x.round(2).tolist()}" for o, x in c.items()), flush=True)
    pickle.dump(R, open('/home/claude/fresh_20261223/work/t65_held_%d.pkl' % SX, 'wb'))
