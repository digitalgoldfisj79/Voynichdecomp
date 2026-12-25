"""T71 POST HOC bound: each planted vord gets EITHER a rare front OR a rare sign (FoS); also arms rerun for mean type length."""
"""T71 dose test. Usage: t71_dose.py ARM (F, S, FS or W)."""
import sys, os, pickle, math
ARM = sys.argv[1]
SRC69 = open('/home/claude/fresh_20261223/scripts/t69_naibbe_ruler.py').read(); exec(SRC69.split("\nnb = {os.path.basename")[0])
exec("from t52_zl3b import F as ZLF" + SRC69.split("from t52_zl3b import F as ZLF")[1].split("\nR = {k: [score(W)")[0])
SK = list(SEC); HK = {k: [[p for p in H[h] if secof[p[0]] == k] for h in (0, 1)] for k in SK}
def wl(c): return (list(c), list(c.values())) if c else None
def pools(L, l1, l2):
    cells = {key: set(v.values()) for key, v in l2.items()}; allc = set().union(*cells.values()); signs = set(l1.values())
    FP, FA, SP, WP, WA = (collections.defaultdict(collections.Counter) for _ in range(5))
    for _, lines in L:
        for para, ln in lines:
            for i, w in enumerate(ln):
                if not OK.fullmatch(w): continue
                fr, sg = split(w)
                if sg is None: continue
                r = row_of(ln[i - 1] if i else None, i == 0, para); q = KIND['K2'](sg)
                if fr not in cells[(r, q)]: FP[(r, q)][fr] += 1; FA[q][fr] += 1
                if sg not in signs: SP[q][sg] += 1
                if fr not in allc or sg not in signs: WP[r][w] += 1; WA[0][w] += 1
    return {k: {kk: wl(v) for kk, v in d.items()} for k, d in (('FP', FP), ('FA', FA), ('SP', SP), ('WP', WP), ('WA', WA))}
def pick(*opts):
    for o in opts:
        if o: return rng.choices(o[0], o[1])[0]
def write7(L, content, l1, l2, PO, dose, arm):
    P, said, pl = [], [], 0
    for (f, lines), items in zip(L, content):
        pg, sg, it = [], [], iter(items)
        for para, ln in lines:
            out, so, prev, pf = [], [], None, None
            for i in range(len(ln)):
                prop = next(it); s = l1[prop]; q = KIND['K2'](s); r = row_of(prev, i == 0, para); plant = dose > 0 and rng.random() < dose
                while True:
                    d = (rng.randint(1, 6), rng.randint(1, 6))
                    if LOW(d) and pf is not None: fr = pf; break
                    if (sum(d),) in l2[(r, q)]: fr = l2[(r, q)][(sum(d),)]; break
                keep = prop
                if plant and arm == 'W':
                    w = pick(PO['WP'].get(r), PO['WA'].get(0)); fr = split(w)[0]; keep = None; pl += 1
                else:
                    if plant:
                        for _ in range(20):
                            a_ = rng.choice('FS') if arm == 'FoS' else arm
                            f2 = pick(PO['FP'].get((r, q)), PO['FA'].get(q)) if a_ in ('F', 'FS') else fr; s2 = pick(PO['SP'].get(q)) if a_ in ('S', 'FS') else s
                            if f2 is not None and s2 is not None and split(f2 + s2) == (f2, s2): fr, s = f2, s2; pl += 1; keep = prop if a_ == 'F' else None; break
                    w = fr + s
                out.append(w); so.append(keep); prev, pf = w, fr
            pg.append(out); sg.append(so)
        P.append(pg); said.append(sg)
    return P, said, pl
def build(dose, arm):
    W, ok, n, planted = {}, 0, 0, 0
    for k in SK:
        for h in (0, 1):
            l1, l2 = leaves2(HK[k][1 - h], PL, 'K2', 'S11'); P, said, pl = write7(HK[k][h], laps(HK[k][h]), l1, l2, pools(HK[k][1 - h], l1, l2), dose, arm); inv = {v: p for p, v in l1.items()}; planted += pl
            for pg, sp in zip(P, said):
                for l, sl in zip(pg, sp):
                    for w, p in zip(l, sl): n += 1; ok += p is not None and inv.get(split(w)[1]) == p
            for (f, _), pg in zip(HK[k][h], P): W[f] = pg
    return [W[f] for f, _ in ALLP], ok / n, planted / n
DOSES = [0.10, 0.15, 0.20]; R = {}; os.makedirs(BASE + 'work/t71_txt', exist_ok=True)
for dz in DOSES:
    R[dz] = []
    for d in range(5):
        rng = random.Random(7100 + 1000 * DOSES.index(dz) + d + 97 * 'F S FS W FoS'.split().index(ARM)); nr = np.random.default_rng(rng.randint(0, 10 ** 9))
        W, rb, pl = build(dz, ARM); sc = score(W); sc['read back'] = rb; sc['planted'] = pl; tl = [len(glyphs(w)) for w in {w for pg in W for l in pg for w in l if OK.fullmatch(w)}]; sc['mean type length'] = np.mean(tl); R[dz].append(sc)
        if False: open(BASE + f"work/t71_txt/{ARM}_{int(dz * 1000):03d} - {d:02d}.txt", 'w').write('\n'.join(' '.join(w for w in l if OK.fullmatch(w)) for pg in W for l in pg) + '\n')
    m = lambda k: np.mean([x[k] for x in R[dz]])
    print(f"{ARM:2s} {dz:5.3f} | planted {m('planted'):5.1%} read back {m('read back'):6.1%} | types {m('different vords in all'):6.0f} once {m('types seen once'):5.1%} top {m('commonest vord'):5.2%} top70 {m('70 commonest vords'):5.1%} per1000 {m('different per 1,000'):.3f} | H1 {m('character entropy'):.3f} H2 {m('conditional entropy'):.3f} typelen {m('type lengths misplaced'):.3f} | place {m('place in line, first glyph'):.3f} join {m('last glyph to next first'):.3f} para {m('paragraph opens with tall sign'):.2f} drift {m('page drift'):.3f} long {m('long-range slope'):.3f} | mean type length {m('mean type length'):.2f}", flush=True)
pickle.dump(R, open(BASE + f'work/t71b_{ARM}.pkl', 'wb'))
