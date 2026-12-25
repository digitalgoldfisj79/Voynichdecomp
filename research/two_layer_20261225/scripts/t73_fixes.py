"""T73: T72's head and tail with three fixes. Usage: t73_fixes.py"""
import sys
exec(open('/home/claude/fresh_20261223/scripts/t72_head_tail.py').read().split("os.makedirs(BASE + 'work/t72_txt'")[0].replace("ARGS72 = list(sys.argv[1:])", "ARGS72 = ['none']"))
def leaves9(L, props, hv, tv):
    l1, l2, usual = leaves8(L, props, hv, tv)
    for key, row in l2.items():
        mode = collections.Counter(row.values()).most_common(1)[0][0]
        for t in range(2, 13): row.setdefault((t,), mode)
    return l1, l2, usual
def write9(L, content, l1, l2, usual, hv, tv, st):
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
                    if c == 'head' and i > 0 and s in usual: fr = usual[s]; st['head'] += 1; break
                    if (sum(d),) in l2[(r, q)]:
                        fr = l2[(r, q)][(sum(d),)]
                        if c == 'tail' and pf:
                            if split(fr + pf + s) == (fr + pf, s): fr = fr + pf; st['tail'] += 1
                            else: st['tail skipped'] += 1
                        break
                w = fr + s; out.append(w); so.append(prop); prev, pf = w, fr
            pg.append(out); sg.append(so)
        P.append(pg); said.append(sg)
    return P, said
def build_v(hv, tv, new):
    W, st, ok, cells = {}, collections.Counter(), 0, []
    for k in SK:
        for h in (0, 1):
            l1, l2, usual = (leaves9 if new else leaves8)(HK[k][1 - h], PL, hv, tv); cells.append(len(l1) + sum(len(x) for x in l2.values()) + (len(usual) if hv < 7 else 0))
            P, said = (write9 if new else write8)(HK[k][h], laps(HK[k][h]), l1, l2, usual, hv, tv, st); o, n = readback(P, said, l1); ok += o
            for (f, _), pg in zip(HK[k][h], P): W[f] = pg
    return [W[f] for f, _ in ALLP], ok / st['vords'], st, max(cells)
os.makedirs(BASE + 'work/t73_txt', exist_ok=True); R = {}
for tag, hv, tv, new in (('new_both', 5, 6, True), ('new_head', 5, 7, True), ('new_tail', 7, 6, True), ('base', 7, 7, True), ('old_both', 5, 6, False)):
    out = []
    for i in range(5):
        sd_ = 93000 + 1000 * ['new_both', 'new_head', 'new_tail', 'base', 'old_both'].index(tag) + i; rng = random.Random(sd_); nr = np.random.default_rng(sd_)
        W, rb, st, cz = build_v(hv, tv, new); sc = score(W); sc.update({'read back': rb, 'head share': st['head'] / st['vords'], 'tail share': st['tail'] / st['vords'], 'tail skipped': st['tail skipped'] / st['vords'], 'rethrows': st['rethrows'] / st['vords'], 'cells': cz, 'mean type length': np.mean([len(glyphs(w)) for w in {w for pg in W for l in pg for w in l if OK.fullmatch(w)}])}); out.append(sc)
        open(BASE + f"work/t73_txt/{tag} - {i:02d}.txt", 'w').write('\n'.join(' '.join(w for w in l if OK.fullmatch(w)) for pg in W for l in pg) + '\n')
    R[tag] = out; m = lambda k: np.mean([x[k] for x in out])
    print(f"{tag:9s} | head {m('head share'):5.1%} tail {m('tail share'):5.1%} (skipped {m('tail skipped'):.1%}) rethrow {m('rethrows'):.2%} cells {m('cells'):.0f} read back {m('read back'):.1%} | types {m('different vords in all'):5.0f} once {m('types seen once'):5.1%} top {m('commonest vord'):5.2%} top70 {m('70 commonest vords'):5.1%} per1000 {m('different per 1,000'):.3f} | H1 {m('character entropy'):.3f} H2 {m('conditional entropy'):.3f} typelen {m('mean type length'):.2f} | place {m('place in line, first glyph'):.3f} join {m('last glyph to next first'):.3f} para {m('paragraph opens with tall sign'):.2f} drift {m('page drift'):.3f} long {m('long-range slope'):.3f}", flush=True)
pickle.dump(R, open(BASE + 'work/t73.pkl', 'wb'))
