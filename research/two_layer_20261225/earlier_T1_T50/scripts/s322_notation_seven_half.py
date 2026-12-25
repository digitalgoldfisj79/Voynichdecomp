"""T40 NOTATION SEVEN (s311; made by s310 from s304, see there for what changed).  Below: the Notation Six text.
T39 NOTATION SIX (s304; made by s303 from s282, see there for what changed).  Below: the Notation Five text.
T37 NOTATION FIVE (s282; made by s284 from s142, see there for what changed).  Below: the Notation Four text.
T25 NOTATION FOUR (s142): the plant register written with SEVERAL TICKETS PER PROPERTY.
A ticket = marks + number sign.  Marks: [front bench [o]] [tall] [back bench]; ten drawers.  Every ticket belongs to one property (unique reading); a property that is
written often holds several tickets (homophones, as in ciphers of the period), and the scribe takes the ticket that suits where he is: place in the line, the glyph he has
just written, and the taste of the sheet.  Two entries may share a vord: under one mark (mark + sign + sign = two tickets of one drawer) or each with its own mark.
READING RULE, from the right:
    sign   = the longest ending that is a number sign;  leader = a seventh-list sign directly before it
    back bench = ch or sh before that (cth/ckh/cph/cfh = tall + bench);  tall = k or t (p reads as t, f as k)
    front bench = ch or sh directly before the tall sign, or before it with an o between (ch-o-k = ch-k)
    if marks are left in front: with no mark on the last part, the front part (marks + sign) is a first ticket and the last sign is a second ticket OF THE SAME DRAWER;
        with marks on the last part, the front part is a ticket of its own
    everything else in front is the start and is ignored; a leading tall letter on the first vord of a paragraph is a capital.
FITTED TO HERBAL A (and so not evidence): ticket frequencies (the key is laid out so common properties get common tickets), ticket choice by place and by the glyph before,
    start habits, letter forms, the sheet taste, the two sharing rates.
Usage: python3 -I s142_notation_four.py SEED OUTPKL [homo=1|0] [ctx=1|0] [fuse=RATE] [fuse2=RATE] [sheet=TAU] [ticket=TAU]"""
import sys, re, json, math, pickle, random, collections, importlib.util
A = list(sys.argv); SEED = int(A[1]) if len(A) > 1 else 20261222; OUT = A[2] if len(A) > 2 else 'work/T37/build.pkl'; OPT = dict(a.split('=') for a in A[3:])
ROLES = OPT.get('roles', '0') == '1'; LEAN = float(OPT.get('lean', 0)); DEAL = OPT.get('deal', 'freq'); LOOK = int(OPT.get('look', 1)); LATE = 3; HOMO = OPT.get('homo', '1') == '1'; CTX = OPT.get('ctx', '1') == '1'; FUSE = float(OPT.get('fuse', 0)); FUSE2 = float(OPT.get('fuse2', 0)); STAU = float(OPT.get('sheet', 0.75)); ATAU = float(OPT.get('ticket', 0.75)); MINC = 8; NSIGN = int(OPT.get('nsign', 34)); TK = OPT.get('tk', 'ctx'); DR = OPT.get('dr', 'four'); BLIND = float(OPT.get('blind', 0)); LEANP = OPT.get('leanp', '0') == '1'; GUARD = OPT.get('guard', '0') == '1'; ONCE = OPT.get('once', '0') == '1'; LESS = float(OPT.get('less', 0)); LEANS = OPT.get('leans', '0') == '1'; OPENF = OPT.get('open') == 'first'; GAM = float(OPT.get('gam', 0)); PMIX = float(OPT.get('pmix', 0))
sys.argv = ['x', '1', '/dev/null', '4', '1', '8', 'mod', '3']; spec = importlib.util.spec_from_file_location('N', 'scripts/s321_three_half.py'); N = importlib.util.module_from_spec(spec); spec.loader.exec_module(N); sys.argv = A
U, GAL, FUSED, BENCH, TALL, ok = N.U, N.GAL, N.FUSED, N.BENCH, N.TALL, N.ok; LEADERS, LEADER_OF, MOD_OF = N.LEADERS, N.LEADER_OF, N.MOD_OF; MARK = lambda x: x in GAL or x in FUSED or x in BENCH; rng = random.Random(SEED); SIGNS = [x for x in OPT.get('xs', '').split(',') if x] + [x for x in N.ATOM[:NSIGN] if x not in OPT.get('ds', '').split(',')]
if OPT.get('signs') == 'own':                                                  # the type case taken from the section itself: what stands after the last mark of a vord (or the whole vord less a start, if it has no mark), commonest first
    _c = collections.Counter()
    for _f, _pg in N.REAL:
        for _ln in _pg:
            for _w in _ln['words']:
                if not N.ok(_w): continue
                _u = U(_w); _k = max([i for i, x in enumerate(_u) if x in GAL or x in FUSED or x in BENCH], default=-1); _v = ''.join(_u[_k + 1:])
                if _k < 0: _v = next((_v[len(d):] for d in ('qo', 'ol', 'o', 'd', 'y', 'l', 's') if _v.startswith(d) and len(_v) > len(d) + 1), _v)
                if _v: _c[_v] += 1
    SIGNS = [v for v, _ in _c.most_common(NSIGN)]
REAL, TMPL, SHEET, PAGES = N.REAL, N.TMPL, N.SHEET, N.PAGES
if OPT.get('bysheet', '0') == '1':                                               # each physical sheet copied from ONE source book (a sitting), instead of plants dealt to pages by size alone
    room = [sum(n for _, n in t) for t in TMPL]; top = N.CANDS[:len(TMPL)]; quota = collections.Counter(t for t, _, _ in top); sheets = sorted(set(SHEET)); random.Random(20262500).shuffle(sheets); src_of = {}; left = dict(quota)
    for sh in sheets:
        k = sum(1 for x in SHEET if x == sh); t = max(left, key=lambda t: left[t]); src_of[sh] = t; left[t] -= k
    PAGES = [None] * len(TMPL); spare_c = []
    for t in quota:
        pgs = sorted((i for i in range(len(TMPL)) if src_of[SHEET[i]] == t), key=lambda i: -room[i]); cs = [c for c in N.CANDS if c[0] == t]
        for i, (t_, p_, e) in zip(pgs, cs):
            ent = list(e)
            for k, t2 in enumerate(('dictionary', 'short', 'simon')):
                if len(ent) < room[i]: ent += [(c, 1000 * (1 + k) + r, m) for c, r, m in N.plant_entries(t2, p_)]
            PAGES[i] = dict(source=t_, plant=p_, entries=ent[:room[i]], available=len(ent), room=room[i])
    assert all(PAGES), 'a page was left without a plant'

def make_parser(signs, leaders):
    S_ = set(signs); mx = max(len(U(v)) for v in signs); LD = sorted((U(l) for l in leaders), key=len, reverse=True)
    def body(u):
        u = list(u)
        for k in range(min(len(u), mx), 0, -1):
            if ''.join(u[-k:]) in S_: break
        else: return None
        e = ''.join(u[-k:]); rest = u[:-k]; ld = b2 = g = b1 = ''; fz = link = False
        for l in LD:
            if len(rest) >= len(l) and rest[-len(l):] == l: ld = ''.join(l); rest = rest[:-len(l)]; break
        if rest and rest[-1] in BENCH: b2 = rest.pop()
        if rest and rest[-1] in GAL: g = rest.pop()
        elif not b2 and rest and rest[-1] in FUSED: g = FUSED[rest.pop()]; b2 = 'ch'; fz = True
        if g:
            if rest and rest[-1] in BENCH: b1 = rest.pop()
            elif len(rest) >= 2 and rest[-1] == 'o' and rest[-2] in BENCH: rest.pop(); b1 = rest.pop(); link = True
        return dict(G=g, B1=b1, B2=b2, L=ld, E=e, fused=fz, link=link), rest
    def parse(w, pf=False):
        u = U(w); cap = ''
        if pf and len(u) > 1 and u[0] in GAL: cap = u[0]; u = u[1:]
        r = body(u)
        if r is None: return None
        back, rest = r; front = None; kind = 'one'
        if any(MARK(x) for x in rest):
            r2 = body(rest)
            if r2 is None or not (r2[0]['G'] or r2[0]['B2']): return None
            front, rest = r2; kind = 'own marks' if (back['G'] or back['B2']) else 'shared mark'
            if any(MARK(x) for x in rest): return None
        return dict(cap=cap, D=''.join(rest), front=front, back=back, kind=kind)
    return parse
DR_ = lambda b: ('b' if b['B1'] else '', TALL.get(b['G'], b['G']), 'b' if b['B2'] else ''); marked = lambda d: any(d)
def tickets(p):
    if p['front'] is None: return [(DR_(p['back']), p['back']['E'], p['back']['L'])]
    f, b = p['front'], p['back']; return [(DR_(f), f['E'], f['L']), ((DR_(f) if p['kind'] == 'shared mark' else DR_(b)), b['E'], b['L'])]
def placeof(j, n, pf, last):
    if pf: return 'pf'
    if j == 0: return 'lf'
    if last: return 'll'
    if not ROLES or n < 5: return 'in'
    if j == 1: return 's2'
    if j == n - 2: return 'pn'
    return ('e', 'm', 'l')[min(2, int(3 * (j - 2) / (n - 4)))]
def klass(d, ls): return 'B' if d[0] else ('T' + d[1]) if d[1] else 'B' if d[2] else 'E' + U(ls)[0]
P4 = make_parser(SIGNS, LEADERS)

# ------------------------------------------------------------------ herbal A read by the rule: ticket counts and habits
AC = collections.Counter(); AP = collections.defaultdict(collections.Counter); stat = collections.Counter(); C3, C2, C1 = (collections.defaultdict(collections.Counter) for _ in range(3)); X3, X2, X1 = (collections.defaultdict(collections.Counter) for _ in range(3)); X0 = collections.Counter()
SP = collections.defaultdict(collections.Counter); CB2 = collections.defaultdict(collections.Counter); CB1 = collections.Counter(); CLK = collections.defaultdict(collections.Counter); CF = collections.defaultdict(collections.Counter); CD = collections.defaultdict(collections.Counter); CC = collections.defaultdict(collections.Counter); DRc = collections.Counter(); DRW = collections.Counter(); rp = []; CPX = collections.defaultdict(collections.Counter); CPV = collections.defaultdict(collections.Counter); CP0 = collections.Counter()
for f, pg in REAL:
    for ln in pg:
        ws = ln['words']; n = len(ws); prev = '^'
        for j, w in enumerate(ws):
            if not ok(w): prev = '^'; continue
            pf = ln['pf'] and j == 0; pos = placeof(j, n, pf, j == n - 1 and j > 0); p = P4(w, pf); stat['vords'] += 1
            if p is None: stat['not read'] += 1; prev = U(w)[-1]; continue
            stat['read'] += 1; stat[p['kind']] += 1; rp.append((pos, prev, p, ln['pf'])); DRc[p['D']] += 1; prev = U(w)[-1]
DRESS = {d for d, c in DRc.items() if c >= 5}
for pos, prev, p, pfl in rp:
    tk = tickets(p); hb = p['front'] or p['back']; x = klass(DR_(hb), hb['L'] + hb['E'])
    for d, s, l in tk: AC[(d, s)] += 1; DRW[d] += 1; AP['first' if pos in ('pf', 'lf') else 'end' if pos == 'll' else 'in'][(d, s)] += 1
    X3[(pos, prev)][x] += 1; X2[prev][x] += 1; X1[pos][x] += 1; X0[x] += 1; SP['first' if pos in ('pf', 'lf') else 'end' if pos == 'll' else 'in'][p['back']['E']] += 1; SP['all'][p['back']['E']] += 1
    if p['D'] in DRESS: C3[(pos, prev, x)][p['D']] += 1; C2[(pos, x)][p['D']] += 1; C1[x][p['D']] += 1; CPX[(prev, x)][p['D']] += 1; CPV[prev][p['D']] += 1; CP0[p['D']] += 1
    if pos == 'pf': CC[x[0] == 'T'][p['cap']] += 1
    for b in ([p['front']] if p['front'] else []) + [p['back']]:
        if b['B1']: CB1[b['B1']] += 1; CLK[(b['G'], b['fused'])][b['link']] += 1; CLK['all'][b['link']] += 1
        if b['B2'] and not b['fused']: CB2[(bool(b['G']), U(b['L'] + b['E'])[0])][b['B2']] += 1; CB2['all'][b['B2']] += 1
        if b['G']: CD[(TALL.get(b['G'], b['G']), pfl)][b['G']] += 1
        if b['G'] and b['B2']: CF[(bool(b['B1']), b['G'])][b['fused']] += 1
clip = lambda v: max(0.1, min(10.0, v)); FS = collections.Counter(); BS = collections.Counter()
for pos, prev, p, pfl in rp:
    if p['kind'] == 'shared mark': FS[p['front']['E']] += 1; BS[p['back']['E']] += 1
ALLS = collections.Counter(); [ALLS.update({a[1]: n}) for a, n in AC.items()]
def rfuse(s1, s2):
    f = lambda c, s: ((c[s] + 0.5) / (sum(c.values()) + 0.5 * NSIGN)) / ((ALLS[s] + 0.5) / (sum(ALLS.values()) + 0.5 * NSIGN)); return clip(f(FS, s1)) * clip(f(BS, s2))
NX = len(X0); NSP = {k: sum(v.values()) for k, v in SP.items()}
def draw(c): ks = list(c); return rng.choices(ks, [c[k] for k in ks])[0]
_TZ = {}
def tz(kind, k, pi):
    key = (kind, SHEET[pi], k)
    if key not in _TZ: _TZ[key] = random.Random(f'{SEED}|{key}').gauss(0, 1)
    return _TZ[key]
def tzp(x, pi):                                                                  # the page's own leaning toward a kind of body (bench, each tall sign, neither)
    key = ('p', pi, x if x[0] != 'E' else 'E')
    if key not in _TZ: _TZ[key] = random.Random(f'{SEED}|{key}').gauss(0, 1)
    return _TZ[key]
def prat1(x, pos):
    c = X1[pos]; n = sum(c.values()); return ((c[x] + 0.5) / (n + 0.5 * NX)) / p0(x) if n >= 30 else 1.0
def dress(pos, prev, x, pi, blind=False):
    if DR == 'four':
        for c in (C3[(pos, prev, x)], C2[(pos, x)], C1[x]):
            if sum(c.values()) >= MINC: ks = list(c); return rng.choices(ks, [c[k] * math.exp(STAU * tz('s', k, pi)) for k in ks])[0]
        return ''
    base = C2[(pos, x)] if sum(C2[(pos, x)].values()) >= MINC else C1[x]                # the start by place in the row and the kind of body: fixed before the pen looks back
    if sum(base.values()) < MINC: return ''
    ks = list(base); w = [base[k] * math.exp(STAU * tz('s', k, pi)) for k in ks]
    if DR == 'five' and not blind and prev != '^':                                      # THE WRITING RULE: lean the start to the glyph just written
        c, m = CPX[(prev, x)], C1[x]
        if sum(c.values()) < 30: c, m = CPV[prev], CP0
        nc, nm = sum(c.values()), sum(m.values())
        if nc >= 30:
            for i, k in enumerate(ks): r = ((c[k] + 0.5) / (nc + 0.5 * len(DRESS))) / ((m[k] + 0.5) / (nm + 0.5 * len(DRESS))); w[i] *= max(0.02, (r - BLIND) / (1 - BLIND))
    return rng.choices(ks, w)[0]
def px(x, pos, prev):
    for c in (X3[(pos, prev)], X2[prev], X1[pos], X0):
        n = sum(c.values())
        if n >= 30 or c is X0: return (c[x] + 0.5) / (n + 0.5 * NX)
p0 = lambda x: (X0[x] + 0.5) / (sum(X0.values()) + 0.5 * NX)
def pratio(x, pos, prev):                                                        # how much likelier this opening kind is here than anywhere: by place and glyph before together, else the two taken separately
    c3 = X3[(pos, prev)]
    if sum(c3.values()) >= 30: return ((c3[x] + 0.5) / (sum(c3.values()) + 0.5 * NX)) / p0(x)
    r = 1.0
    for c in (X1[pos], X2[prev]):
        if sum(c.values()) >= 30: r *= ((c[x] + 0.5) / (sum(c.values()) + 0.5 * NX)) / p0(x)
    return r
def psign(s, pos3): return clip(((SP[pos3][s] + 0.5) / (NSP[pos3] + 0.5 * NSIGN)) / ((SP['all'][s] + 0.5) / (NSP['all'] + 0.5 * NSIGN)))

# ------------------------------------------------------------------ the key: tickets dealt to properties so that a property written often holds tickets seen often
if ONCE:                                                                         # each property once on a page; then the rest of the list, each once; then a second round
    _u0 = collections.Counter(e[0] for pg in PAGES for e in pg['entries']); _stock = sorted(c for c in N.P104 if _u0[c]); _r = random.Random(f'{SEED}|once'); _P = []
    for pg in PAGES:
        room = len(pg['entries']); seen = set(); ents = []; rnd = 0
        for e in pg['entries']:
            if e[0] not in seen: seen.add(e[0]); ents.append(e)
        own = len(ents)
        while len(ents) < room:
            pool = [c for c in _stock if c not in seen]
            if not pool: seen = set(); rnd += 1; continue
            for c in sorted(pool, key=lambda c: -math.log(1 - _r.random()) / _u0[c]):
                if len(ents) >= room: break
                seen.add(c); ents.append((c, 9000 + rnd, None))
        _P.append(dict(pg, entries=ents, own=own, rounds=rnd))
    PAGES = _P
if LESS:                                                                         # T40: the page repeats itself less: a share LESS of the repeats of a property on a page is replaced, in place, by a property not yet said there
    _u0 = collections.Counter(e[0] for pg in PAGES for e in pg['entries']); _stock = sorted(c for c in N.P104 if _u0[c]); _r = random.Random(f'{SEED}|less'); _P = []; _nrep = _nsub = 0
    for pg in PAGES:
        seen = {e[0] for e in pg['entries']}; said = set(); ents = []
        for e in pg['entries']:
            if e[0] in said:
                _nrep += 1; pool = [c for c in _stock if c not in seen]
                if pool and _r.random() < LESS: c = _r.choices(pool, [_u0[c] for c in pool])[0]; seen.add(c); said.add(c); ents.append((c, 9000, None)); _nsub += 1; continue
            said.add(e[0]); ents.append(e)
        _P.append(dict(pg, entries=ents))
    PAGES = _P; print('less: repeats %d, replaced %d' % (_nrep, _nsub))
use = collections.Counter(e[0] for pg in PAGES for e in pg['entries']); CONC = sorted(N.P104, key=lambda c: (-use[c], c)); mass = sum(AC.values()); target = {c: use[c] / sum(use.values()) * mass for c in CONC}; got = collections.Counter(); ADDR = collections.defaultdict(list); INV = {}
PL = ('first', 'in', 'end'); NPL = {p: sum(AP[p].values()) for p in PL}; ash = lambda a: [AP[p][a] / NPL[p] for p in PL]
if DEAL == 'sign':                                                               # T38 known answer: the SIGN alone says the property (one sign, one property); every kind of body the sign is seen with is open to the scribe
    _sg = sorted({a[1] for a in AC}, key=lambda g: (-sum(n for a, n in AC.items() if a[1] == g), g)); _pc = [c for c in CONC if use[c]] + [c for c in CONC if not use[c]]
    for i, g in enumerate(_sg):
        c = _pc[i % len(_pc)] if i >= len(_pc) else _pc[i]
        for a in sorted((a for a in AC if a[1] == g), key=lambda a: (-AC[a], a)): ADDR[c].append(a); INV[a] = c
elif DEAL == 'fam':                                                                # T40: the ending says the property; a property may hold several endings that differ in their first glyph
    _sm = collections.Counter(); [_sm.update({a[1]: n}) for a, n in AC.items()]; _fg = collections.defaultdict(set); _used = [c for c in CONC if use[c]]
    for g, n in sorted(_sm.items(), key=lambda x: (-x[1], x[0])):
        f = U(g)[0]; pool = [c for c in _used if f not in _fg[c]] or _used; c = max(pool, key=lambda c: (target[c] - got[c], -CONC.index(c))); got[c] += n; _fg[c].add(f)
        for a in sorted((a for a in AC if a[1] == g), key=lambda a: (-AC[a], a)): ADDR[c].append(a); INV[a] = c
elif DEAL == 'kind':                                                               # every property gets tickets of every kind of body in the section's own mix, so the kind of body says nothing and the scribe is free to suit it to the glyph before
    fsh = {c: use[c] / sum(use.values()) for c in CONC if use[c]}; KM = collections.Counter(); [KM.update({klass(a[0], a[1]): n}) for a, n in AC.items()]; R = {c: {k: fsh[c] * KM[k] / mass for k in KM} for c in fsh}
    for a in sorted(AC, key=lambda a: (-AC[a], a)): k = klass(a[0], a[1]); c = max(fsh, key=lambda c: (R[c][k], -CONC.index(c))); ADDR[c].append(a); INV[a] = c; R[c][k] -= AC[a] / mass
elif DEAL == 'freq':
    for a, n in sorted(AC.items(), key=lambda x: (-x[1], x[0])):
        c = max(CONC, key=lambda c: (target[c] - got[c], -CONC.index(c))); ADDR[c].append(a); INV[a] = c; got[c] += n
else:                                                                             # a set of tickets per property whose share is the same at the start, inside and at the end of a line
    fsh = {c: use[c] / sum(use.values()) for c in CONC if use[c]}; R = {c: [fsh[c]] * 3 for c in fsh}                         # what each property still lacks at each place
    for a in sorted(AC, key=lambda a: (-AC[a], a)):                               # commonest tickets first; each goes where it fills the most of what a property still lacks, place by place
        v = ash(a); c = max(fsh, key=lambda c: (2 * sum(R[c][i] * v[i] for i in range(3)) - sum(x * x for x in v), -CONC.index(c))); ADDR[c].append(a); INV[a] = c; R[c] = [R[c][i] - v[i] for i in range(3)]
DRAWERS = sorted(DRW, key=lambda d: -DRW[d]); spare = [(d, s) for s in SIGNS for d in DRAWERS if (d, s) not in INV]
for c in CONC:
    if not ADDR[c]: a = spare.pop(0); ADDR[c].append(a); INV[a] = c; stat['properties given a ticket never seen in herbal A'] += 1
if not HOMO:
    for c in CONC: ADDR[c] = ADDR[c][:1]
    INV = {ADDR[c][0]: c for c in CONC}
def reads(ld, s):
    p = P4(ld + s)
    return p is not None and p['front'] is None and p['back']['E'] == s and p['back']['L'] == ld and not p['D']
def decode(w, pf=False):
    p = P4(w, pf)
    return None if p is None else [(INV.get((d, s)), MOD_OF.get(l)) for d, s, l in tickets(p)]

# ------------------------------------------------------------------ the writer
def pick(c, mod, pos, prev, pi, only=None, pos3=None):
    ld = LEADER_OF.get(mod, ''); cands = [a for a in ADDR[c] if only is None or a[0] == only]; fine = [a for a in cands if reads(ld, a[1])] if GUARD else cands; cands = fine or cands                      # a leader and sign that would read as another pair are not used together
    if not cands: return None
    if OPENF and only is None and CTX:                                           # T40: the opening first, from the neighbour; then the ticket inside it
        byx = collections.defaultdict(list); [byx[klass(a[0], ld + a[1])].append(a) for a in cands]; xs = sorted(byx); tot = sum(AC.get(a, 1) for a in cands)
        wx = [px(x, pos, prev) * ((sum(AC.get(a, 1) for a in byx[x]) / tot) / p0(x)) ** GAM * (math.exp(PMIX * tzp(x, pi)) if PMIX else 1) for x in xs]
        cs = byx[rng.choices(xs, wx)[0]]; return rng.choices(cs, [AC.get(a, 1) * math.exp(ATAU * tz('a', a, pi)) * psign(a[1], pos3) for a in cs])[0]
    wts = []
    for a in cands:
        if DEAL in ('freq', 'kind', 'sign'):
            w = AC.get(a, 1) * math.exp(ATAU * tz('a', a, pi))
            if CTX and TK != 'blind':
                if only is None: x = klass(a[0], ld + a[1]); w *= clip(prat1(x, pos) if TK == 'place' else (pratio(x, pos, prev) if ROLES else px(x, pos, prev) / p0(x)))
                w *= psign(a[1], pos3)
            if PMIX and only is None: w *= math.exp(PMIX * tzp(klass(a[0], ld + a[1]), pi))
        else:
            w = (AP[pos3][a] + 0.1) * math.exp(ATAU * tz('a', a, pi))
            if CTX and only is None:
                x = klass(a[0], ld + a[1]); c3 = X3[(pos, prev)]; c1 = X1[pos]
                if sum(c3.values()) >= 30: w *= clip(((c3[x] + 0.5) / (sum(c3.values()) + 0.5 * NX)) / ((c1[x] + 0.5) / (sum(c1.values()) + 0.5 * NX)))
        wts.append(w)
    return rng.choices(cands, wts)[0]
def marks(d, first, pf_line):
    b1, g, b2 = d; out = ''
    if b1: out += draw(CB1)
    G = draw(CD[(g, pf_line)]) if g and CD[(g, pf_line)] else g; fz = bool(G and b2 and CF[(bool(b1), G)] and draw(CF[(bool(b1), G)]))
    if b1: lk = CLK[(G, fz)] if sum(CLK[(G, fz)].values()) >= 10 else CLK['all']; out += 'o' if draw(lk) else ''
    if g: out += ('c' + G + 'h') if fz else G
    if b2 and not fz: c = CB2[(bool(g), first)]; out += draw(c if sum(c.values()) >= 20 else CB2['all'])
    return out
import os as _os
if _os.environ.get('VDUMP'): pickle.dump(dict(PAGES=PAGES, TMPL=TMPL, SHEET=SHEET, use=dict(use)), open(_os.environ['VDUMP'], 'wb')); print('content dumped'); sys.exit()
BUILT = []; wstat = collections.Counter(); tick_used = collections.Counter()
for pi, pg in enumerate(PAGES):
    ents = list(pg['entries']); k = 0; lines = []; place = list(range(len(ents)))
    for pf_line, n in TMPL[pi]:
        if k >= len(ents): break
        line = []; lent = []; prev = '^'; lb = []
        for j in range(n):
            if k >= len(ents): break
            if LOOK > 1:
                cq = list(range(k, min(k + LOOK, len(ents))))
                if k - place[k] >= LATE: q = k
                elif LEAN:                                                        # the scribe leans toward the entry whose tickets suit this place in the line
                    pos_ = placeof(j, n, pf_line and j == 0, j == n - 1 and j > 0); wq = []; pos3_ = 'first' if j == 0 else 'end' if (j == n - 1 or k + 1 >= len(ents)) else 'in'
                    for i in cq:
                        ad = ADDR[ents[i][0]]; ld_ = LEADER_OF.get(ents[i][2], ''); tot_ = sum(AC.get(a, 1) for a in ad); wq.append((sum(AC.get(a, 1) * clip(prat1(klass(a[0], ld_ + a[1]), pos_) if LEANP else pratio(klass(a[0], ld_ + a[1]), pos_, prev)) * (psign(a[1], pos3_) if LEANS else 1) for a in ad) / tot_) ** LEAN)
                    q = rng.choices(cq, wq)[0]
                else: q = rng.randrange(k, min(k + LOOK, len(ents)))
                wstat['entries written out of source order'] += q != k; ents.insert(k, ents.pop(q)); place.insert(k, place.pop(q)); q = k; wstat['entries written out of source order'] += q != k; ents.insert(k, ents.pop(q)); place.insert(k, place.pop(q))
            pf = pf_line and j == 0; e = ents[k]; best = None; nb = 1; blind = BLIND > 0 and rng.random() < BLIND
            for attempt in range(60):
                last = j == n - 1 or k + 1 >= len(ents); pos = placeof(j, n, pf, last and j > 0); pos3 = 'first' if j == 0 else 'end' if last else 'in'
                a = pick(e[0], e[2], pos, prev, pi, pos3=pos3); l1 = LEADER_OF.get(e[2], ''); es = [e]; body = None; a2 = None
                if attempt < 20 and k + 1 < len(ents) and marked(a[0]):
                    e2 = ents[k + 1]; l2 = LEADER_OF.get(e2[2], ''); r = rng.random()
                    a2 = pick(e2[0], e2[2], pos, prev, pi, only=a[0], pos3=pos3)
                    if a2 and r < FUSE * rfuse(a[1], a2[1]):
                        if a2: body = marks(a[0], U(l1 + a[1])[0], pf_line) + l1 + a[1] + l2 + a2[1]; es = [e, e2]
                    elif rng.random() < FUSE2:
                        a2 = pick(e2[0], e2[2], 'in', U(a[1])[-1], pi, pos3=pos3)
                        if a2 and marked(a2[0]): body = marks(a[0], U(l1 + a[1])[0], pf_line) + l1 + a[1] + marks(a2[0], U(l2 + a2[1])[0], pf_line) + l2 + a2[1]; es = [e, e2]
                        else: a2 = None
                if body is None: body = marks(a[0], U(l1 + a[1])[0], pf_line) + l1 + a[1]; a2 = None
                x = klass(a[0], l1 + a[1]); cap = draw(CC[x[0] == 'T']) if pf and CC[x[0] == 'T'] else ''
                w = cap + (dress(pos, prev, x, pi, blind) if attempt < 45 else '') + body
                if decode(w, pf) == [(z[0], z[2]) for z in es]: best = w; nb = len(es); break
                wstat['redrawn: would have read differently'] += 1
            if best is None:
                a = ADDR[e[0]][0]; b1, g, b2 = a[0]; best = ('ch' if b1 else '') + g + ('ch' if b2 else '') + LEADER_OF.get(e[2], '') + a[1]; nb = 1; a2 = None; wstat['fallback, bare ticket'] += 1; wstat['fallback unreadable'] += decode(best, pf) != [(e[0], e[2])]
            wstat['two tickets in one vord'] += nb == 2; tick_used[a] += 1
            if nb == 2: tick_used[a2] += 1; wstat['shared mark' if P4(best, pf)['kind'] == 'shared mark' else 'own marks'] += 1
            line.append(best); lb.append(blind); lent.append(ents[k:k + nb]); prev = U(best)[-1]; k += nb
        lines.append(dict(pf=pf_line, vords=line, entries=[x[0] for x in lent], entries2=lent, blind=lb))
    BUILT.append(dict(source=pg['source'], plant=pg['plant'], lines=lines))

# ------------------------------------------------------------------ read-back and reports
tot = good = 0
for pg in BUILT:
    for ln in pg['lines']:
        for j, (w, es) in enumerate(zip(ln['vords'], ln['entries2'])): tot += 1; good += decode(w, ln['pf'] and j == 0) == [(e[0], e[2]) for e in es]
toks = [w for pg in BUILT for ln in pg['lines'] for w in ln['vords']]; cnt = collections.Counter(toks); Hf = lambda c: -sum(v / sum(c.values()) * math.log2(v / sum(c.values())) for v in c.values())
entc = collections.Counter(tuple((e[0], e[2]) for e in es) for pg in BUILT for ln in pg['lines'] for es in ln['entries2']); nwritten = sum(len(es) for pg in BUILT for ln in pg['lines'] for es in ln['entries2'])
if __name__ == '__main__':
    print('pages by source:', dict(collections.Counter(pg['source'] for pg in PAGES)), '| entries', sum(len(pg['entries']) for pg in PAGES)); print('settings:', dict(roles=ROLES, lean=LEAN, deal=DEAL, look=LOOK, seed=SEED, bysheet=OPT.get('bysheet', '0'), homo=HOMO, ctx=CTX, fuse=FUSE, fuse2=FUSE2, sheet=STAU, ticket=ATAU, once=ONCE, pmix=PMIX, open=OPENF, gam=GAM)); print('endings per property:', sorted(collections.Counter(len({a[1] for a in ADDR[c]}) for c in CONC if use[c]).items()), '| properties given a spare ticket', stat['properties given a ticket never seen in herbal A']); print('once:', 'own properties per page mean %.1f, pages needing a second round %d' % (sum(pg['own'] for pg in PAGES) / len(PAGES), sum(pg['rounds'] > 0 for pg in PAGES)) if ONCE else 'off'); print('herbal A by the rule:', dict(stat)); print('starts in use:', len(DRESS), '| tickets seen in herbal A:', len(AC), '| tickets per property: max', max(len(v) for v in ADDR.values()), 'median', sorted(len(v) for v in ADDR.values())[len(ADDR) // 2], '| properties with one ticket', sum(len(v) == 1 for v in ADDR.values()))
    nr = sum(DRW.values()); bd = collections.Counter(); [bd.update({a[0]: n}) for a, n in tick_used.items()]; nb_ = sum(bd.values()); print('drawer shares   herbal A | built'); [print('   %-14s %5.1f%% | %5.1f%%' % ('-'.join(x or '.' for x in d), 100 * DRW[d] / nr, 100 * bd[d] / nb_)) for d in DRAWERS]
    print('writer:', dict(wstat)); print('two tickets in one vord: herbal A shared mark %.3f, own marks %.3f | built shared %.3f, own %.3f' % (stat['shared mark'] / stat['read'], stat['own marks'] / stat['read'], wstat['shared mark'] / tot, wstat['own marks'] / tot))
    print('READ-BACK: %d of %d vords (%.2f%%) carrying %d entries' % (good, tot, 100 * good / tot, nwritten)); print('built: vords', len(toks), 'types', len(cnt), '| seen once', round(sum(1 for v in cnt.values() if v == 1) / len(cnt), 3), '| top', cnt.most_common(14))
    print('bits per vord: vord as written %.2f | what it says (property and leader) %.2f' % (Hf(cnt), Hf(entc))); print('sample page', BUILT[0]['source'], BUILT[0]['plant']); [print('   ', ' '.join(ln['vords'])) for ln in BUILT[0]['lines'][:6]]
    pickle.dump(dict(seed=SEED, OPT=OPT, BUILT=BUILT, SIGNS=SIGNS, LEADERS=LEADERS, ADDR=dict(ADDR), INV=INV, AC=dict(AC), DRESS=sorted(DRESS), LEADER_OF=LEADER_OF, herbalA_stat=dict(stat), writer_stat=dict(wstat), readback=(good, tot), entries_written=nwritten, bits=(Hf(cnt), Hf(entc)), tickets_used=dict(tick_used), herbalA_drawers=dict(DRW)), open(OUT, 'wb'))
