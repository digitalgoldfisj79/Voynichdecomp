"""T74: usual front in two columns, by whether the last vord ended in y."""
import sys
exec(open('/home/claude/fresh_20261223/scripts/t73_fixes.py').read().split("os.makedirs(BASE + 'work/t73_txt'")[0])
def leaves10(L, props, hv, tv, cols):
    l1, l2, usual = leaves9(L, props, hv, tv)
    if cols == 1: return l1, l2, {(s, c): f for s, f in usual.items() for c in (True, False)}, len(usual)
    US = collections.defaultdict(collections.Counter)
    for _, lines in L:
        for para, ln in lines:
            for i, w in enumerate(ln):
                if i == 0 or not re.fullmatch(r'[a-wyz]+', w): continue
                fr, sg = split(w)
                if sg is None: continue
                US[(sg, row_of(ln[i - 1], False, para) == 'y')][fr] += 1
    u2 = {}
    for s in l1.values():
        for c in (True, False):
            if US[(s, c)]:
                f, n = sorted(US[(s, c)].items(), key=lambda x: (-x[1], x[0]))[0]
                if n >= 5 and split(f + s) == (f, s): u2[(s, c)] = f
    return l1, l2, u2, len(u2)
def write10(L, content, l1, l2, u2, hv, tv, st):
    P, said = [], []
    for (f, lines), items in zip(L, content):
        pg, sg, it = [], [], iter(items)
        for para, ln in lines:
            out, so, prev, pf = [], [], None, None
            for i in range(len(ln)):
                prop = next(it); s = l1[prop]; q = KIND['K2'](s); r = row_of(prev, i == 0, para); st['vords'] += 1
                d = (rng.randint(1, 6), rng.randint(1, 6)); c = kind(d, hv, tv)
                if c == 'repeat' and pf is not None: fr = pf
                elif c == 'head' and i > 0 and (s, r == 'y') in u2: fr = u2[(s, r == 'y')]; st['head'] += 1
                else:
                    fr = l2[(r, q)][(sum(d),)]
                    if c == 'tail' and pf:
                        if split(fr + pf + s) == (fr + pf, s): fr = fr + pf; st['tail'] += 1
                        else: st['tail skipped'] += 1
                w = fr + s; out.append(w); so.append(prop); prev, pf = w, fr
            pg.append(out); sg.append(so)
        P.append(pg); said.append(sg)
    return P, said
def build10(hv, tv, cols):
    W, st, ok, cells = {}, collections.Counter(), 0, []
    for k in SK:
        for h in (0, 1):
            l1, l2, u2, nu = leaves10(HK[k][1 - h], PL, hv, tv, cols); cells.append(len(l1) + sum(len(x) for x in l2.values()) + (nu if hv < 7 else 0))
            P, said = write10(HK[k][h], laps(HK[k][h]), l1, l2, u2, hv, tv, st); o, n = readback(P, said, l1); ok += o
            for (f, _), pg in zip(HK[k][h], P): W[f] = pg
    return [W[f] for f, _ in ALLP], ok / st['vords'], st, max(cells)
os.makedirs(BASE + 'work/t74_txt', exist_ok=True); R = {}
for tag, hv, tv, cols in (('two_both', 5, 6, 2), ('two_head', 5, 7, 2), ('base', 7, 7, 1), ('t73_both', 5, 6, 1)):
    out = []
    for i in range(5):
        sd_ = 94000 + 1000 * ['two_both', 'two_head', 'base', 't73_both'].index(tag) + i; rng = random.Random(sd_); nr = np.random.default_rng(sd_)
        W, rb, st, cz = build10(hv, tv, cols); sc = score(W); sc.update({'read back': rb, 'head share': st['head'] / st['vords'], 'tail share': st['tail'] / st['vords'], 'cells': cz, 'mean type length': np.mean([len(glyphs(w)) for w in {w for pg in W for l in pg for w in l if OK.fullmatch(w)}])}); out.append(sc)
        open(BASE + f"work/t74_txt/{tag} - {i:02d}.txt", 'w').write('\n'.join(' '.join(w for w in l if OK.fullmatch(w)) for pg in W for l in pg) + '\n')
    R[tag] = out; m = lambda k: np.mean([x[k] for x in out])
    print(f"{tag:9s} | head {m('head share'):5.1%} tail {m('tail share'):5.1%} cells {m('cells'):.0f} read back {m('read back'):.1%} | types {m('different vords in all'):5.0f} once {m('types seen once'):5.1%} top {m('commonest vord'):5.2%} top70 {m('70 commonest vords'):5.1%} per1000 {m('different per 1,000'):.3f} | H2 {m('conditional entropy'):.3f} typelen {m('mean type length'):.2f} | place {m('place in line, first glyph'):.3f} join {m('last glyph to next first'):.3f} para {m('paragraph opens with tall sign'):.2f} long {m('long-range slope'):.3f}", flush=True)
pickle.dump(R, open(BASE + 'work/t74.pkl', 'wb'))
