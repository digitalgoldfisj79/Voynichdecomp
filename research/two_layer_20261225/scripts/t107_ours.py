"""T101 (one B table, topics change) from T96: slot build, turns or down the page. args: section key=value ...  map n hv tv stack fill whole reps rule"""
import sys, os
os.environ['SECN'] = sys.argv[1]
ARM87 = sys.argv[1]; CF = dict(map='raw', n=78, hv=5, tv=6, stack=0, fill=1, whole=2, reps=5, seed=0, rec=0, rule='across', arm='list_own', deal='0', any=1, two=1, anch=1, perm='bwl'); CF.update({k: (v if k in ('map', 'rule', 'arm', 'deal', 'perm') else int(v)) for k, v in (x.split('=') for x in sys.argv[2:])}); TAG = f"{'' if CF['rule'] == 'across' else CF['rule'] + '_'}three_{'shared' if CF['anch'] else 'own'}_{CF['perm']}"; LA = ARM87 in ('herbalA', 'pharma'); WH = LA and CF['whole'] > 0; PG84 = ARM87; ARMS = ['herbalA', 'herbalB', 'bathing', 'stars', 'textB', 'pharma', 'sky']; K84 = '1' if WH else '0'
exec(open('/home/claude/fresh_20261223/scripts/' + ('t74_two_cols.py' if PG84 == 'B' else 't90_a74.py')).read().split("os.makedirs(BASE + 'work/t74_txt'")[0])
import importlib.util; T92 = pickle.load(open(BASE + 'work/t105_counts.pkl', 'rb')); CONT = ('noun', 'verb', 'adj'); _s2 = importlib.util.spec_from_file_location('slots', BASE + 'scripts/t95_slots.py'); SL = importlib.util.module_from_spec(_s2); _s2.loader.exec_module(SL); MP = SL.MAPS[CF['map']] if CF['map'] != 'raw' else {l: l for k in T92 for l, p, _ in T92[k]}
HERB = ('GART 1487 full', 'Herbal 1511'); STAR = ('Health 1443', 'Practica 1496', 'Mainau c1400'); TOPIC = [('bath Health 1443', 'bath Breslau', 'bath Ortolf')]; THREE = [ARM87]
SEQ = {k: [MP[l] for l, p, _ in T92[k] if p in CONT and l in MP] for tp in TOPIC for k in tp}
def share(tp):
    c = collections.Counter(); [c.update({w: n / len(SEQ[k]) / len(tp) for w, n in collections.Counter(SEQ[k]).items()}) for k in tp]; return c
TS = [share(tp) for tp in TOPIC]; _P = collections.Counter(); [_P.update({w: v for w, v in c.items()}) for c in TS]
BK = [(k, SEQ[k]) for k in TOPIC[int(CF['deal'][THREE.index(ARM87)])]]
_P = TS[int(CF['deal'][THREE.index(ARM87)])] if CF['arm'].startswith('list') else _P; TOPN = [w for w, _ in _P.most_common(CF['n'])]; FIX = TOPN[0]; FILL = '#filler'; FT = (7,); NOUSUAL = False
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
BATH = ['bath Health 1443', 'bath Breslau', 'bath Ortolf']; WATER = ['water Six Names c1400', 'water Prayer book 1400-50', 'water Gospel book 1402', 'water Sermons 14c']
SHR = {}
def shares(books):
    c = collections.Counter(); q = {b: [w for w, _, _ in T92[b]] for b in books}
    for b in books: c.update({w: n / len(q[b]) / len(books) for w, n in collections.Counter(q[b]).items()})
    return q, c
T92['women Bruges'] = [(w, 'noun', '') for w in pickle.load(open(BASE + 'work/t107_women.pkl', 'rb'))]
SUB = {'b': shares(BATH), 'w': shares(['women Bruges']), 'l': shares(WATER)}; TOP3 = {k: [w for w, _ in c.most_common(78)] for k, (q, c) in SUB.items()}
LINE = {'b': {w: i for i, w in enumerate(TOP3['b'])}}
for k in ('w', 'l'):
    if not CF['anch']: LINE[k] = {w: i for i, w in enumerate(TOP3[k])}; continue
    known = {}; [known.setdefault(w, i) for j in LINE for w, i in LINE[j].items()]; got = {}; taken = set()
    for w in TOP3[k]:
        if w in known and known[w] not in taken: got[w] = known[w]; taken.add(known[w])
    free = [i for i in range(78) if i not in taken]; got.update(zip([w for w in TOP3[k] if w not in got], free)); LINE[k] = got
GRP = lambda f: {75: 0, 84: 0, 78: 0, 81: 0, 76: 1, 83: 1, 77: 1, 82: 1, 79: 2, 80: 2}[int(re.match(r'f(\d+)', f).group(1))]
SEQ3 = {k: [[f'#{LINE[k][w]:02d}' for w in q if w in LINE[k]] for q in SUB[k][0].values()] for k in SUB}
NW = [sum(len(l) for f, ls in ALLP_ for l in ls) for ALLP_ in [[(f, pg) for (f, _), pg in zip(ALLP, MSB) if GRP(f) == g] for g in range(3)]]
CN3 = collections.Counter()
for g, k in enumerate(CF['perm']):
    t = sum(SUB[k][1][w] for w in LINE[k])
    for w, i in LINE[k].items(): CN3[f'#{i:02d}'] += SUB[k][1][w] / t * NW[g] / sum(NW)
PL3 = sorted((f'#{i:02d}' for i in range(78)), key=lambda q: (-CN3[q], q))
if CF['perm'] == 'bwl': pickle.dump((LINE, TOP3), open(BASE + f"work/t107_lists_{CF['anch']}.pkl", 'wb')); print('shared b/w, b/l, w/l, all', *(len(set(TOP3[a]) & set(TOP3[b])) for a, b in ('bw', 'bl', 'wl')), len(set(TOP3['b']) & set(TOP3['w']) & set(TOP3['l'])), 'group sizes', NW)
def laps(L):
    out = []
    for f, ls in L:
        n = sum(len(l) for _, l in ls); src = SEQ3[CF['perm'][GRP(f)]]; its = []
        while len(its) < n:
            for b in rng.sample(src, len(src)): s_ = rng.randrange(max(1, len(b) - 60)); its += b[s_:s_ + 60]
        its = its[:n]; rng.shuffle(its); out.append(its)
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
from scipy.optimize import linear_sum_assignment
ALLDEF = {'herbalB': ('H', 'B', 'P'), 'bathing': ('B', 'B', 'P'), 'stars': ('S', 'B', 'P')}; HV = {}
for s_, d_ in ALLDEF.items():      # same split by folio as the scored section
    L_ = _lay(d_); hf = {x: i % 2 for i, x in enumerate(sorted({fol(f) for f, _ in L_}, key=lambda x: int(x[1:])))}; HV[s_] = [[p for p in L_ if hf[fol(p[0])] == h] for h in (0, 1)]
def usual(l1, Lb):
    US = collections.defaultdict(collections.Counter); u2 = {}
    for _, lines in Lb:
        for para, ln in lines:
            for i, w in enumerate(ln):
                if i == 0 or not re.fullmatch(r'[a-wyz]+', w): continue
                fr, sg = split(w)
                if sg is not None: US[(sg, row_of(ln[i - 1], False, para) == 'y')][fr] += 1
    for s in l1.values():
        for c in (True, False):
            if US[(s, c)]:
                f, n = sorted(US[(s, c)].items(), key=lambda x: (-x[1], x[0]))[0]
                if n >= 5 and split(f + s) == (f, s): u2[(s, c)] = f
    return u2
def tables(own, h):
    """h = the half the table is made on"""
    if CF['arm'] == 'list_own': return leaves13(own)
    if CF['arm'] == 'own':
        # own table by the section's own topic: its commonest property gets the commonest ending
        global PL; PL = sorted(PL, key=lambda q: -TS[int(CF['deal'][THREE.index(ARM87)])][q]); return leaves13(own)
    Lp = [p for s in THREE for p in HV[s][h]]; l1, l2, u2, nu, fx = leaves13(Lp)
    if CF['arm'].startswith('match'):
        E = []; ends = [l1[q] for q in PL]
        for s in THREE:
            c = collections.Counter(split(w)[1] for _, ls in HV[s][h] for _, l in ls for w in l if re.fullmatch('[a-wyz]+', w) and split(w)[1] in set(ends)); n = sum(c.values()); E.append([math.sqrt(c[e] / n) for e in ends])
        Q = []
        for s in range(3): c = TS[int(CF['deal'][s])]; n = sum(c[q] for q in PL); Q.append([math.sqrt(c[q] / n) for q in PL])
        E, Q = np.array(E), np.array(Q); C_ = ((Q[:, :, None] - E[:, None, :]) ** 2).sum(0); r, c = linear_sum_assignment(C_); l1 = {FILL: l1[FILL], **{PL[a]: ends[b] for a, b in zip(r, c)}}; FITC.append(float(C_[r, c].sum()))
    if CF['arm'] == 'list_reorder':
        c = collections.Counter(split(w)[1] for _, ls in own for _, l in ls for w in l if re.fullmatch('[a-wyz]+', w)); e_ = [l1[q] for q in PL]; l1 = {FILL: l1[FILL], **dict(zip(PL, sorted(e_, key=lambda e: (-c[e], e_.index(e)))))}
    if CF['arm'] in ('match_ownfronts', 'list_ownfronts'): _, l2, _, _, _ = leaves13(own); u2 = usual(l1, own)
    else: u2 = usual(l1, Lp)
    return l1, l2, u2, len(u2), fx
FITC = []
os.makedirs(BASE + 'work/t107_txt', exist_ok=True); os.makedirs(BASE + 'work/t107_pk', exist_ok=True); k_ = int(K84); out = []; txt = lambda W: '\n'.join(' '.join(w for w in l if OK.fullmatch(w)) for pg in W for l in pg) + '\n'
if True: open(BASE + f'work/t107_txt/manuscript{PG84} - 00.txt', 'w').write(txt(MSB)); pickle.dump(score(MSB), open(BASE + f'work/t107_ms{PG84}.pkl', 'wb'))
import zlib
for i in range(CF['reps']):
    sd_ = zlib.crc32((TAG + ARM87).encode()) % 10**8 + 1000 * CF['seed'] + i; rng = random.Random(sd_); nr = np.random.default_rng(sd_); SRC, PL, CN = [], list(PL3), collections.Counter(CN3); W, st, ok, cells = {}, collections.Counter(), 0, []
    for k in SK:
        for h in (0, 1):
            l1, l2, u2, nu, fx = tables(HK[k][1 - h], 1 - h); assert len(l1) + len(fx) == len(PL) + bool(FT), ('too few endings', len(l1) + len(fx), len(PL)); cells.append(len(l1) + sum(len(x) for x in l2.values()) + nu + len(fx)); st['owe'] = 0; P, said = write13(HK[k][h], laps(HK[k][h]), l1, l2, u2, fx, st); o, n = read13(P, said, l1, fx); ok += o
            if i == 0 and h == 0: pickle.dump((l1, l2, u2, fx, PL, dict(CN)), open(BASE + f'work/t107_pk/tables_{ARM87}@{TAG}.pkl', 'wb'))
            if i == 0: print(ARM87, k, h, {a: (b, round(CN[a] / sum(CN[q] for q in PL), 3)) for a, b in fx.items()})
            for (f, _), pg in zip(HK[k][h], P): W[f] = pg
    W = [W[f] for f, _ in ALLP]; sc = score(W); sc.update({'read back': ok / st['vords'], 'cells': max(cells), 'fixed share': st['fixed'] / st['vords'], 'thrown again': st['again'] / st['vords'], 'item share': CN[PL[0]] / sum(CN[q] for q in PL), 'fit cost': (np.mean(FITC) if FITC else 0), 'lines': len(PL), 'filler share': st['filler'] / st['vords'], 'table look-ups a vord': st['look'] / st['vords']}); out.append(sc); open(BASE + f'work/t107_txt/{ARM87}@{TAG} - {i:02d}.txt', 'w').write(txt(W))
pickle.dump(out, open(BASE + f'work/t107_pk/{ARM87}@{TAG}.pkl', 'wb')); m = lambda q: np.mean([x[q] for x in out])
print(f"{ARM87} {TAG}: read back {m('read back'):.1%} cells {m('cells'):.0f} fixed share {m('fixed share'):.1%} again {m('thrown again'):.1%} | types {m('different vords in all'):.0f} once {m('types seen once'):.1%} top {m('commonest vord'):.2%} top70 {m('70 commonest vords'):.1%} per1000 {m('different per 1,000'):.3f} | place {m('place in line, first glyph'):.3f} join {m('last glyph to next first'):.3f} para {m('paragraph opens with tall sign'):.2f} twice {m('same vord twice running'):.2%}", flush=True)
