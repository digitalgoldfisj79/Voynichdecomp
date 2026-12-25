"""T100 (own or shared tables) from T96: slot build, turns or down the page. args: section key=value ...  map n hv tv stack fill whole reps rule"""
import sys, os
os.environ['SECN'] = sys.argv[1]
ARM87 = sys.argv[1]; CF = dict(map='medium', n=78, hv=5, tv=6, stack=0, fill=1, whole=2, reps=5, seed=0, rec=0, rule='tall1', t1='own', t2='own'); CF.update({k: (v if k in ('map', 'rule', 't1', 't2') else int(v)) for k, v in (x.split('=') for x in sys.argv[2:])}); TAG = f"t1{CF['t1']}_t2{CF['t2']}" + ('_final' if CF['reps'] > 5 else ''); LA = ARM87 in ('herbalA', 'pharma'); WH = LA and CF['whole'] > 0; PG84 = ARM87; ARMS = ['herbalA', 'herbalB', 'bathing', 'stars', 'textB', 'pharma', 'sky']; K84 = '1' if WH else '0'
exec(open('/home/claude/fresh_20261223/scripts/' + ('t74_two_cols.py' if PG84 == 'B' else 't90_a74.py')).read().split("os.makedirs(BASE + 'work/t74_txt'")[0])
import importlib.util; T92 = pickle.load(open(BASE + 'work/t92_counts.pkl', 'rb')); CONT = ('noun', 'verb', 'adj'); _s2 = importlib.util.spec_from_file_location('slots', BASE + 'scripts/t95_slots.py'); SL = importlib.util.module_from_spec(_s2); _s2.loader.exec_module(SL); MP = SL.MAPS[CF['map']]
_g, _h = ([MP[l] for l, p, _ in T92[k] if p in CONT and l in MP] for k in ('GART 1487 full', 'Herbal 1511'))
BK = [('GART 1487 full', _g), ('Herbal 1511', _h)] if not CF['rec'] else [(k, [MP[l] for l, p, _ in T92[k] if p in CONT and l in MP]) for k in ('Ortolf', 'Admont', 'Breslau')]
_P = collections.Counter(); [_P.update({w: 500 * n / len(T92[k]) for w, n in collections.Counter(b).items()}) for k, b in BK]
TOPN = [w for w, _ in _P.most_common(CF['n'])]; FIX = TOPN[0]; FILL = '#filler'; FT = {0: (), 1: (7,), 2: (6, 7, 8), 3: (7,), 4: (10,), 5: (10,)}[CF['fill']]; NOUSUAL = CF['fill'] in (3, 5)      # 3 and 5: a filler never takes the usual front
def source():
    """runs of 150 kept words from each herbal, cut to the list, drawn turn about so that each book weighs the same"""
    S_ = set(TOPN); return [[(0, 0, [w for w in b[i:i + 150] if w in S_]) for i in range(0, len(b), 150)] for _, b in BK], list(TOPN), collections.Counter(_P)
WHOLE = ['daiin', 's'][:CF['whole']] if WH else []
def leaves13(L):
    """whole vords by nearest frequency; the other items take signs counted without the whole vords"""
    ws = [w for _, ls in L for _, l in ls for w in l if re.fullmatch(r'[a-wyz]+', w)]; c = collections.Counter(ws); T = sum(CN[q] for q in PL); fx = {FIX: 'daiin'} if WH else {}
    for w in sorted(WHOLE[1:], key=lambda w: -c[w]): fx[min((q for q in PL if q not in fx), key=lambda q: abs(CN[q] / T - c[w] / len(ws)))] = w
    M = [(f, [(p, ['x' + w if w in WHOLE else w for w in l]) for p, l in ls]) for f, ls in L]      # x hides the vord from the counts but keeps its last glyph
    l1, l2, u2, nu = leaves10(M, ([FILL] if FT else []) + [q for q in PL if q not in fx], CF['hv'], CF['tv'], 2)
    miss = [q for q in ([FILL] if FT else []) + PL if q not in fx and q not in l1]      # half the section has fewer endings than the list has lines: the rarest items borrow endings common elsewhere in the manuscript
    if miss:
        here = {f for f, _ in ALLP}; G_ = collections.Counter(split(x)[1] for f, p in _PG.items() if f not in here for lo in p['loci'] if lo['type'] == 'P' for s in lo['segs'] for w in s for x in w.split(',') if re.fullmatch(r'[a-wyz]+', x) and split(x)[1]); free = [s for s, _ in sorted(G_.items(), key=lambda z: (-z[1], z[0])) if s not in l1.values()]
        l1.update(zip(miss, free)); print('borrowed endings', len(miss))
    return l1, l2, u2, nu, fx
def shift(j, prev):
    """how many lines down the strip, from what is on the page: place in line, tall letter in the vord to the left"""
    R = CF['rule']; tall = int(bool(prev and re.search('[ktpf]', prev)))
    return {'strip3': j % 3, 'tall1': tall, 'both': j % 3 + 3 * tall}.get(R, 0)
def path(lines):
    """the order in which places are filled: across, or down the paragraph, or down the page"""
    if not CF['rule'].startswith('down'): return [(i, j) for i, (_, ln) in enumerate(lines) for j in range(len(ln))]
    B_ = []
    for i, (para, ln) in enumerate(lines):
        if not B_ or (para and CF['rule'] == 'downpar'): B_.append([])
        B_[-1].append(i)
    return [(i, j) for b in B_ for j in range(max(len(lines[i][1]) for i in b)) for i in b if j < len(lines[i][1])]
def write13(L, content, l1, l2, u2, fx, st):
    P, said = [], []; WS = set(fx.values()); RK = {q: i for i, q in enumerate(PL)}
    for (f, lines), items in zip(L, content):
        it = iter([x for l in items for x in l]) if items and isinstance(items[0], list) else iter(items); pg = [[None] * len(ln) for _, ln in lines]; sg = [[None] * len(ln) for _, ln in lines]; F_ = {}
        for i_, i in path(lines):
            para = lines[i_][0]; prev = pg[i_][i - 1] if i else None; pf, pb = F_.get((i_, i - 1), (None, None))
            prop = FILL if st['owe'] else next(it); st['owe'] = 0; r = row_of(prev, i == 0, para); st['vords'] += 1; st['filler'] += prop == FILL; said_ = prop
            if prop != FILL: prop = PL[(RK[prop] + shift(i, prev)) % len(PL)]
            if prop in fx: w = fx[prop]; x = split(w); fr = x[0] if x[1] else None; bs = fr; st['fixed'] += 1
            else:
                s = l1[prop]; q = KIND['K2'](s)
                for go in range(60):
                    d = (rng.randint(1, 6), rng.randint(1, 6)); k = kind(d, CF['hv'], CF['tv']); st['look'] += k == 'table' or k == 'tail'
                    if k == 'repeat' and pf is not None: fr = pf; bs = pb
                    elif k == 'head' and i > 0 and (s, r == 'y') in u2 and not (NOUSUAL and prop == FILL): fr = bs = u2[(s, r == 'y')]
                    else:
                        fr = bs = l2[(r, q)][(sum(d),)]; pre = pf if CF['stack'] else pb
                        if k == 'tail' and pre and split(fr + pre + s) == (fr + pre, s): fr = fr + pre
                    w = fr + s
                    if w not in WS: break
                    st['again'] += 1
                if FT and sum(d) in FT and prop != FILL: st['owe'] = 1
            pg[i_][i] = w; sg[i_][i] = said_; F_[(i_, i)] = (fr, bs)
        st['owe'] = 0; P.append(pg); said.append(sg)
    return P, said
def read13(P, said, l1, fx):
    """the reader: whole vord, else ending; then up the strip by what the page shows"""
    bk = {v: k for k, v in l1.items()}; bw = {v: k for k, v in fx.items()}; RK = {q: i for i, q in enumerate(PL)}; ok = n = 0
    for pg, sg in zip(P, said):
        for ln, sl in zip(pg, sg):
            for j, (w, s) in enumerate(zip(ln, sl)):
                q = bw.get(w) or bk.get(split(w)[1]); q = q if q in (None, FILL) else PL[(RK[q] - shift(j, ln[j - 1] if j else None)) % len(PL)]; ok += q == s; n += 1
    return ok, n
def laps(L):
    need = sum(len(l) for _, ls in L for _, l in ls); its, out, j = [], [], 0
    while len(its) < need:
        n_ = min(map(len, SRC)); AB_ = [rng.sample(b, n_) for b in SRC]
        for *_, e in [x for p in zip(*AB_) for x in p]:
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
ALLDEF = {'herbalA': ('H', 'A', 'P'), 'herbalB': ('H', 'B', 'P'), 'bathing': ('B', 'B', 'P'), 'stars': ('S', 'B', 'P'), 'textB': ('T', 'B', 'P'), 'pharma': ('P', 'A', 'P')}
OTH = {'lang': [p for s, d in ALLDEF.items() if s != ARM87 and d[1] == ALLDEF[ARM87][1] for p in _lay(d)], 'book': [p for s, d in ALLDEF.items() if s != ARM87 for p in _lay(d)]}
def tables(own):
    """table 1 (endings, whole vords) from one set of pages, table 2 (fronts, usual fronts) from another"""
    La, Lb = (own if CF[k] == 'own' else OTH[CF[k]] for k in ('t1', 't2')); l1, l2, u2, nu, fx = leaves13(La)
    if CF['t1'] == CF['t2']: return l1, l2, u2, nu, fx
    _, l2, _, _, _ = leaves13(Lb); US = collections.defaultdict(collections.Counter); u2 = {}
    for _, lines in Lb:
        for para, ln in lines:
            for i, w in enumerate(ln):
                if i == 0 or not re.fullmatch(r'[a-wyz]+', w) or w in WHOLE: continue
                fr, sg = split(w)
                if sg is not None: US[(sg, row_of(ln[i - 1], False, para) == 'y')][fr] += 1
    for s in l1.values():
        for c in (True, False):
            if US[(s, c)]:
                f, n = sorted(US[(s, c)].items(), key=lambda x: (-x[1], x[0]))[0]
                if n >= 5 and split(f + s) == (f, s): u2[(s, c)] = f
    return l1, l2, u2, len(u2), fx
os.makedirs(BASE + 'work/t100_txt', exist_ok=True); os.makedirs(BASE + 'work/t100_pk', exist_ok=True); k_ = int(K84); out = []; txt = lambda W: '\n'.join(' '.join(w for w in l if OK.fullmatch(w)) for pg in W for l in pg) + '\n'
if True: open(BASE + f'work/t100_txt/manuscript{PG84} - 00.txt', 'w').write(txt(MSB)); pickle.dump(score(MSB), open(BASE + f'work/t100_ms{PG84}.pkl', 'wb'))
import zlib
for i in range(CF['reps']):
    sd_ = zlib.crc32((TAG + ARM87).encode()) % 10**8 + 1000 * CF['seed'] + i; rng = random.Random(sd_); nr = np.random.default_rng(sd_); SRC, PL, CN = source(); W, st, ok, cells = {}, collections.Counter(), 0, []
    for k in SK:
        for h in (0, 1):
            l1, l2, u2, nu, fx = tables(HK[k][1 - h]); assert len(l1) + len(fx) == len(PL) + bool(FT), ('too few endings', len(l1) + len(fx), len(PL)); cells.append(len(l1) + sum(len(x) for x in l2.values()) + nu + len(fx)); st['owe'] = 0; P, said = write13(HK[k][h], laps(HK[k][h]), l1, l2, u2, fx, st); o, n = read13(P, said, l1, fx); ok += o
            if i == 0 and h == 0: pickle.dump((l1, l2, u2, fx, PL, dict(CN)), open(BASE + f'work/t100_pk/tables_{ARM87}@{TAG}.pkl', 'wb'))
            if i == 0: print(ARM87, k, h, {a: (b, round(CN[a] / sum(CN[q] for q in PL), 3)) for a, b in fx.items()})
            for (f, _), pg in zip(HK[k][h], P): W[f] = pg
    W = [W[f] for f, _ in ALLP]; sc = score(W); sc.update({'read back': ok / st['vords'], 'cells': max(cells), 'fixed share': st['fixed'] / st['vords'], 'thrown again': st['again'] / st['vords'], 'item share': CN[PL[0]] / sum(CN[q] for q in PL), 'lines': len(PL), 'filler share': st['filler'] / st['vords'], 'table look-ups a vord': st['look'] / st['vords']}); out.append(sc); open(BASE + f'work/t100_txt/{ARM87}@{TAG} - {i:02d}.txt', 'w').write(txt(W))
pickle.dump(out, open(BASE + f'work/t100_pk/{ARM87}@{TAG}.pkl', 'wb')); m = lambda q: np.mean([x[q] for x in out])
print(f"{ARM87} {TAG}: read back {m('read back'):.1%} cells {m('cells'):.0f} fixed share {m('fixed share'):.1%} again {m('thrown again'):.1%} | types {m('different vords in all'):.0f} once {m('types seen once'):.1%} top {m('commonest vord'):.2%} top70 {m('70 commonest vords'):.1%} per1000 {m('different per 1,000'):.3f} | place {m('place in line, first glyph'):.3f} join {m('last glyph to next first'):.3f} para {m('paragraph opens with tall sign'):.2f} twice {m('same vord twice running'):.2%}", flush=True)
