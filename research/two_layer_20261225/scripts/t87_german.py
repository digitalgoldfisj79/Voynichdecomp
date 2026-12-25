"""T87: T85 rules on herbal A with German or Latin sources. arg: arm name"""
import sys
ARM87 = sys.argv[1]; PG84 = 'A'; ARMS = 'latin_full_leaf latin_cut_leaf gart_take gart_none h1511_take h1511_drink'.split(); BOOK, FIXN = ARM87.rsplit('_', 1); K84 = '0' if FIXN == 'none' else '1'
exec(open('/home/claude/fresh_20261223/scripts/' + ('t74_two_cols.py' if PG84 == 'B' else 't82_a74.py')).read().split("os.makedirs(BASE + 'work/t74_txt'")[0])
import importlib.util
_sp = importlib.util.spec_from_file_location('gtags', BASE + 'scripts/t79_lists.py'); GT = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(GT)
NAME = {'latin_full': 'latin', 'latin_cut': 'latin', 'gart': 'gart', 'h1511': 'herbal1511'}[BOOK]; FIX = {'leaf': 'part/leaf', 'take': 'admin/take', 'drink': 'admin/drink', 'none': None}[FIXN]
def source():
    """Latin on the 104; German books on their own 104. All but latin_full cut to 2,380 tags in random units (as T79)"""
    E = GT.FULL[NAME]; L = sorted(P104) if NAME == 'latin' else GT.own(E); pool = [x for x in GT.cut(E, L) if x[2]]; e, k = pool, 0
    if BOOK != 'latin_full':
        e = []
        for x in rng.sample(pool, len(pool)):
            if k >= 2380: break
            e.append((x[0], x[1], x[2][:2380 - k])); k += len(e[-1][2])
    c = collections.Counter(x for *_, z in e for x in z); return e, sorted(L, key=lambda q: (q != FIX, -c[q], q)), c      # the fixed item heads table 1
def laps(L):
    need = sum(len(l) for _, ls in L for _, l in ls); its, out, j = [], [], 0
    while len(its) < need:
        for *_, e in rng.sample(SRC, len(SRC)):
            for x in e:
                if K84 != '0' and x == PL[0] and its and its[-1] == x: continue      # the fixed item is not written twice running
                its.append(x)
    for _, ls in L: n = sum(len(l) for _, l in ls); out.append(its[j:j + n]); j += n
    return out
def fixed(L, k):
    """the k commonest vords of the counted half that have different signs and read back"""
    c = collections.Counter(w for _, ls in L for _, l in ls for w in l if re.fullmatch(r'[a-wyz]+', w)); out = []
    for w, _ in sorted(c.items(), key=lambda x: (-x[1], x[0])):
        s = split(w)[1]
        if s and s not in [split(x)[1] for x in out]: out.append(w)
        if len(out) == k: break
    return out
def leaves12(L, k):
    l1, l2, u2, nu = leaves10(L, PL, 5, 6, 2); fx = {}
    for it, w in zip(PL[:k], fixed(L, k)):                       # the item takes the fixed vord's sign; whoever had that sign takes the item's old one
        s = split(w)[1]; other = next((q for q, g in l1.items() if g == s), None)
        if other: l1[other] = l1[it]
        l1[it] = s; fx[it] = w
    return l1, l2, u2, nu, fx
def write12(L, content, l1, l2, u2, fx, st):
    P, said = [], []
    for (f, lines), items in zip(L, content):
        pg, sg, it = [], [], iter(items)
        for para, ln in lines:
            out, so, prev, pf = [], [], None, None
            for i in range(len(ln)):
                prop = next(it); s = l1[prop]; q = KIND['K2'](s); r = row_of(prev, i == 0, para); st['vords'] += 1
                if prop in fx: w = fx[prop]; fr = split(w)[0]; st['fixed'] += 1
                else:
                    d = (rng.randint(1, 6), rng.randint(1, 6)); c = kind(d, 5, 6)
                    if c == 'repeat' and pf is not None: fr = pf
                    elif c == 'head' and i > 0 and (s, r == 'y') in u2: fr = u2[(s, r == 'y')]
                    else:
                        fr = l2[(r, q)][(sum(d),)]
                        if c == 'tail' and pf and split(fr + pf + s) == (fr + pf, s): fr = fr + pf
                    w = fr + s
                out.append(w); so.append(prop); prev, pf = w, fr
            pg.append(out); sg.append(so)
        P.append(pg); said.append(sg)
    return P, said
os.makedirs(BASE + 'work/t87_txt', exist_ok=True); k_ = int(K84); out = []; txt = lambda W: '\n'.join(' '.join(w for w in l if OK.fullmatch(w)) for pg in W for l in pg) + '\n'
if ARM87 == ARMS[0]: open(BASE + f'work/t87_txt/manuscript{PG84} - 00.txt', 'w').write(txt(MSB)); pickle.dump(score(MSB), open(BASE + f'work/t87_ms{PG84}.pkl', 'wb'))
for i in range(10):
    sd_ = 190000 + 1000 * ARMS.index(ARM87) + i; rng = random.Random(sd_); nr = np.random.default_rng(sd_); SRC, PL, CN = source(); W, st, ok, cells = {}, collections.Counter(), 0, []
    for k in SK:
        for h in (0, 1):
            l1, l2, u2, nu, fx = leaves12(HK[k][1 - h], k_); cells.append(len(l1) + sum(len(x) for x in l2.values()) + nu + len(fx)); P, said = write12(HK[k][h], laps(HK[k][h]), l1, l2, u2, fx, st); o, n = readback(P, said, l1); ok += o
            for (f, _), pg in zip(HK[k][h], P): W[f] = pg
    W = [W[f] for f, _ in ALLP]; sc = score(W); sc.update({'read back': ok / st['vords'], 'cells': max(cells), 'fixed share': st['fixed'] / st['vords'], 'item share': CN[PL[0]] / sum(CN.values())}); out.append(sc); open(BASE + f'work/t87_txt/{ARM87} - {i:02d}.txt', 'w').write(txt(W))
pickle.dump(out, open(BASE + f'work/t87_{ARM87}.pkl', 'wb')); m = lambda q: np.mean([x[q] for x in out])
print(f"{ARM87}: read back {m('read back'):.1%} cells {m('cells'):.0f} fixed share {m('fixed share'):.1%} | types {m('different vords in all'):.0f} once {m('types seen once'):.1%} top {m('commonest vord'):.2%} top70 {m('70 commonest vords'):.1%} per1000 {m('different per 1,000'):.3f} | place {m('place in line, first glyph'):.3f} join {m('last glyph to next first'):.3f} para {m('paragraph opens with tall sign'):.2f} twice {m('same vord twice running'):.2%}", flush=True)
