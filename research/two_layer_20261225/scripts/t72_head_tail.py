"""T72: usual-front column (head) and double front (tail), one throw a vord. Usage: t72_head_tail.py grid HV  |  rerun HV TV"""
import sys, os, pickle, math
ARGS72 = list(sys.argv[1:])
SRC69 = open('/home/claude/fresh_20261223/scripts/t69_naibbe_ruler.py').read(); exec(SRC69.split("\nnb = {os.path.basename")[0])
exec("from t52_zl3b import F as ZLF" + SRC69.split("from t52_zl3b import F as ZLF")[1].split("\nR = {k: [score(W)")[0])
SK = list(SEC); HK = {k: [[p for p in H[h] if secof[p[0]] == k] for h in (0, 1)] for k in SK}
def kind(d, hv, tv):
    if d[0] == d[1] and d[0] <= 3: return 'repeat'
    if d[0] >= hv: return 'head'
    if d[0] <= 3 and d[1] >= tv: return 'tail'
    return 'table'
def leaves8(L, props, hv, tv, least=12):
    use = [sum(d) for d in ALLR if kind(d, hv, tv) in ('table', 'tail')]; ways = {(t,): c / len(use) for t, c in collections.Counter(use).items()}
    Fq, U, C, US = collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter), collections.Counter(), collections.defaultdict(collections.Counter)
    for _, lines in L:
        for para, ln in lines:
            for i, w in enumerate(ln):
                if not re.fullmatch(r'[a-wyz]+', w): continue
                fr, sg = split(w)
                if sg is None: continue
                C[sg] += 1; r = row_of(ln[i - 1] if i else None, i == 0, para); Fq[(r, KIND['K2'](sg))][fr] += 1; U[r][fr] += 1; US[sg][fr] += 1
    signs = [s for s, _ in sorted(C.items(), key=lambda x: (-x[1], x[0]))]; l1 = dict(zip(props, signs))
    l2 = {(r, q): fillw(Fq[(r, q)] if sum(Fq[(r, q)].values()) >= least else U[r], ways) for r in ROWS7 for q in KINDS['K2']}
    usual = {}
    for s in l1.values():
        if US[s]:
            f, n = sorted(US[s].items(), key=lambda x: (-x[1], x[0]))[0]
            if n >= 5 and split(f + s) == (f, s): usual[s] = f
    return l1, l2, usual
def write8(L, content, l1, l2, usual, hv, tv, st):
    P, said = [], []
    for (f, lines), items in zip(L, content):
        pg, sg, it = [], [], iter(items)
        for para, ln in lines:
            out, so, prev, pf = [], [], None, None
            for i in range(len(ln)):
                prop = next(it); s = l1[prop]; q = KIND['K2'](s); r = row_of(prev, i == 0, para); st['vords'] += 1; first = True
                while True:
                    d = (rng.randint(1, 6), rng.randint(1, 6)); c = kind(d, hv, tv); st['rethrows'] += not first; first = False
                    if c == 'repeat' and pf is not None: fr = pf; break
                    if c == 'head' and s in usual: fr = usual[s]; st['head'] += 1; break
                    if (sum(d),) in l2[(r, q)]:
                        fr = l2[(r, q)][(sum(d),)]
                        if c == 'tail' and pf is not None:
                            if split(pf + fr + s) == (pf + fr, s): fr = pf + fr; st['tail'] += 1
                            else: st['tail skipped'] += 1
                        break
                w = fr + s; out.append(w); so.append(prop); prev, pf = w, fr
            pg.append(out); sg.append(so)
        P.append(pg); said.append(sg)
    return P, said
def build(hv, tv):
    W, st, ok, cells = {}, collections.Counter(), 0, []
    for k in SK:
        for h in (0, 1):
            l1, l2, usual = leaves8(HK[k][1 - h], PL, hv, tv); cells.append(len(l1) + sum(len(x) for x in l2.values()) + (len(usual) if hv < 7 else 0))
            P, said = write8(HK[k][h], laps(HK[k][h]), l1, l2, usual, hv, tv, st); o, n = readback(P, said, l1); ok += o
            for (f, _), pg in zip(HK[k][h], P): W[f] = pg
    return [W[f] for f, _ in ALLP], ok / st['vords'], st, max(cells)
def cell(hv, tv, seeds, tag):
    out = []
    for i, sd_ in enumerate(seeds):
        global rng, nr
        rng = random.Random(sd_); nr = np.random.default_rng(sd_)
        W, rb, st, cz = build(hv, tv); sc = score(W); sc['read back'] = rb; sc['head share'] = st['head'] / st['vords']; sc['tail share'] = st['tail'] / st['vords']; sc['tail skipped'] = st['tail skipped'] / st['vords']; sc['rethrows'] = st['rethrows'] / st['vords']; sc['cells'] = cz
        sc['mean type length'] = np.mean([len(glyphs(w)) for w in {w for pg in W for l in pg for w in l if OK.fullmatch(w)}]); out.append(sc)
        if i < (5 if tag == 'rerun' else 3): open(BASE + f"work/t72_txt/{tag}_h{hv}_t{tv} - {i:02d}.txt", 'w').write('\n'.join(' '.join(w for w in l if OK.fullmatch(w)) for pg in W for l in pg) + '\n')
    m = lambda k: np.mean([x[k] for x in out])
    print(f"{tag} h{hv} t{tv} | head {m('head share'):5.1%} tail {m('tail share'):5.1%} (skipped {m('tail skipped'):.1%}) rethrow {m('rethrows'):.1%} cells {m('cells'):.0f} read back {m('read back'):.1%} | types {m('different vords in all'):5.0f} once {m('types seen once'):5.1%} top {m('commonest vord'):5.2%} top70 {m('70 commonest vords'):5.1%} per1000 {m('different per 1,000'):.3f} | H1 {m('character entropy'):.3f} H2 {m('conditional entropy'):.3f} typelen {m('mean type length'):.2f} | place {m('place in line, first glyph'):.3f} join {m('last glyph to next first'):.3f} para {m('paragraph opens with tall sign'):.2f} drift {m('page drift'):.3f} long {m('long-range slope'):.3f}", flush=True)
    return out
os.makedirs(BASE + 'work/t72_txt', exist_ok=True); R = {}
if ARGS72[0] == 'grid':
    hv = int(ARGS72[1])
    for tv in (7, 6, 5, 4): R[(hv, tv)] = cell(hv, tv, [7200 + 100 * hv + 10 * tv + d for d in range(5)], 'grid')
    pickle.dump(R, open(BASE + f'work/t72_grid_h{hv}.pkl', 'wb'))
else:
    hv, tv = int(ARGS72[1]), int(ARGS72[2])
    for c in sorted({(hv, tv), (hv, 7), (7, tv), (7, 7)}): R[c] = cell(*c, [92000 + 100 * c[0] + 10 * c[1] + d for d in range(5)], 'rerun')
    pickle.dump(R, open(BASE + f'work/t72_rerun.pkl', 'wb'))
