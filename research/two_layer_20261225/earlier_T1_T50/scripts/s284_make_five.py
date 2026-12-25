"""T37 step 2: writes scripts/s282_notation_five.py from the Notation Four writer (s142), changing only what Notation Five changes.  Every replacement must match exactly once.
New options:  tk = ctx (ticket chosen by place AND the glyph just written, as in Four) | place (by place in the row only) | blind (by frequency and sheet only)
              dr = four (start drawn from place + glyph before + body kind, backing off, as in Four) | place (start by place only) | five (THE WRITING RULE: start by place, then leaned to the glyph just written)
              blind = share of spaces where the hand does not look back (a fresh dip); the rule at the other spaces is sharpened so that the mixture is the manuscript's own habit
              deal = sign: one sign, one property; the kind of body is free (T38's known answer)
              deal = kind: every property holds tickets of every kind of body (bench first, tall first, bare sign by its first glyph), so the kind carries no content
              leanp = 1: the lean of T27 sees the place in the row only
              xs = dy,...: signs added to the type case (language B writes -dy as one sign; herbal A's case, which the splitter gave, has only d and y)"""
import os; os.chdir('/home/claude'); s = open('scripts/s142_notation_four.py').read()
R = [("'scripts/s138_notation_three.py'", "'scripts/s281_three_sec.py'"),
     ("MINC = 8; NSIGN = 34", "MINC = 8; NSIGN = int(OPT.get('nsign', 34)); TK = OPT.get('tk', 'ctx'); DR = OPT.get('dr', 'four'); BLIND = float(OPT.get('blind', 0)); LEANP = OPT.get('leanp', '0') == '1'; GUARD = OPT.get('guard', '0') == '1'"),
     ("DRc = collections.Counter(); DRW = collections.Counter(); rp = []", "DRc = collections.Counter(); DRW = collections.Counter(); rp = []; CPX = collections.defaultdict(collections.Counter); CPV = collections.defaultdict(collections.Counter); CP0 = collections.Counter()"),
     ("C2[(pos, x)][p['D']] += 1; C1[x][p['D']] += 1", "C2[(pos, x)][p['D']] += 1; C1[x][p['D']] += 1; CPX[(prev, x)][p['D']] += 1; CPV[prev][p['D']] += 1; CP0[p['D']] += 1"),
     ("""def dress(pos, prev, x, pi):
    for c in (C3[(pos, prev, x)], C2[(pos, x)], C1[x]):
        if sum(c.values()) >= MINC: ks = list(c); return rng.choices(ks, [c[k] * math.exp(STAU * tz('s', k, pi)) for k in ks])[0]
    return ''""", """def prat1(x, pos):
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
    return rng.choices(ks, w)[0]"""),
     ("""            if CTX:
                if only is None: x = klass(a[0], ld + a[1]); w *= clip(pratio(x, pos, prev) if ROLES else px(x, pos, prev) / p0(x))""", """            if CTX and TK != 'blind':
                if only is None: x = klass(a[0], ld + a[1]); w *= clip(prat1(x, pos) if TK == 'place' else (pratio(x, pos, prev) if ROLES else px(x, pos, prev) / p0(x)))"""),
     ("    cands = [a for a in ADDR[c] if only is None or a[0] == only]\n    if not cands: return None\n    ld = LEADER_OF.get(mod, ''); wts = []", "    ld = LEADER_OF.get(mod, ''); cands = [a for a in ADDR[c] if only is None or a[0] == only]; fine = [a for a in cands if reads(ld, a[1])] if GUARD else cands; cands = fine or cands                      # a leader and sign that would read as another pair are not used together\n    if not cands: return None\n    wts = []"),
     ("def decode(w, pf=False):", "def reads(ld, s):\n    p = P4(ld + s)\n    return p is not None and p['front'] is None and p['back']['E'] == s and p['back']['L'] == ld and not p['D']\ndef decode(w, pf=False):"),
     ("if DEAL == 'freq':\n    for a, n in sorted(AC.items(), key=lambda x: (-x[1], x[0])):", "if DEAL == 'sign':                                                               # T38 known answer: the SIGN alone says the property (one sign, one property); every kind of body the sign is seen with is open to the scribe\n    _sg = sorted({a[1] for a in AC}, key=lambda g: (-sum(n for a, n in AC.items() if a[1] == g), g)); _pc = [c for c in CONC if use[c]] + [c for c in CONC if not use[c]]\n    for i, g in enumerate(_sg):\n        c = _pc[i % len(_pc)] if i >= len(_pc) else _pc[i]\n        for a in sorted((a for a in AC if a[1] == g), key=lambda a: (-AC[a], a)): ADDR[c].append(a); INV[a] = c\nelif DEAL == 'kind':                                                               # every property gets tickets of every kind of body in the section's own mix, so the kind of body says nothing and the scribe is free to suit it to the glyph before\n    fsh = {c: use[c] / sum(use.values()) for c in CONC if use[c]}; KM = collections.Counter(); [KM.update({klass(a[0], a[1]): n}) for a, n in AC.items()]; R = {c: {k: fsh[c] * KM[k] / mass for k in KM} for c in fsh}\n    for a in sorted(AC, key=lambda a: (-AC[a], a)): k = klass(a[0], a[1]); c = max(fsh, key=lambda c: (R[c][k], -CONC.index(c))); ADDR[c].append(a); INV[a] = c; R[c][k] -= AC[a] / mass\nelif DEAL == 'freq':\n    for a, n in sorted(AC.items(), key=lambda x: (-x[1], x[0])):"),
     ("        if DEAL == 'freq':\n            w = AC.get(a, 1)", "        if DEAL in ('freq', 'kind', 'sign'):\n            w = AC.get(a, 1)"),
     ("clip(pratio(klass(a[0], ld_ + a[1]), pos_, prev))", "clip(prat1(klass(a[0], ld_ + a[1]), pos_) if LEANP else pratio(klass(a[0], ld_ + a[1]), pos_, prev))"),
     ("        line = []; lent = []; prev = '^'", "        line = []; lent = []; prev = '^'; lb = []"),
     ("            pf = pf_line and j == 0; e = ents[k]; best = None; nb = 1", "            pf = pf_line and j == 0; e = ents[k]; best = None; nb = 1; blind = BLIND > 0 and rng.random() < BLIND"),
     ("w = cap + (dress(pos, prev, x, pi) if attempt < 45 else '') + body", "w = cap + (dress(pos, prev, x, pi, blind) if attempt < 45 else '') + body"),
     ("line.append(best); lent.append(ents[k:k + nb])", "line.append(best); lb.append(blind); lent.append(ents[k:k + nb])"),
     ("lines.append(dict(pf=pf_line, vords=line, entries=[x[0] for x in lent], entries2=lent))", "lines.append(dict(pf=pf_line, vords=line, entries=[x[0] for x in lent], entries2=lent, blind=lb))"),
     ("SIGNS = N.ATOM[:NSIGN]; MARK = lambda x: x in GAL or x in FUSED or x in BENCH; rng = random.Random(SEED)", "MARK = lambda x: x in GAL or x in FUSED or x in BENCH; rng = random.Random(SEED); SIGNS = [x for x in OPT.get('xs', '').split(',') if x] + [x for x in N.ATOM[:NSIGN] if x not in OPT.get('ds', '').split(',')]\nif OPT.get('signs') == 'own':                                                  # the type case taken from the section itself: what stands after the last mark of a vord (or the whole vord less a start, if it has no mark), commonest first\n    _c = collections.Counter()\n    for _f, _pg in N.REAL:\n        for _ln in _pg:\n            for _w in _ln['words']:\n                if not N.ok(_w): continue\n                _u = U(_w); _k = max([i for i, x in enumerate(_u) if x in GAL or x in FUSED or x in BENCH], default=-1); _v = ''.join(_u[_k + 1:])\n                if _k < 0: _v = next((_v[len(d):] for d in ('qo', 'ol', 'o', 'd', 'y', 'l', 's') if _v.startswith(d) and len(_v) > len(d) + 1), _v)\n                if _v: _c[_v] += 1\n    SIGNS = [v for v, _ in _c.most_common(NSIGN)]"),
     ("OUT = A[2] if len(A) > 2 else 'work/T25_build.pkl'", "OUT = A[2] if len(A) > 2 else 'work/T37/build.pkl'")]
for a, b in R: assert s.count(a) == 1, (s.count(a), a[:70]); s = s.replace(a, b)
s = s.replace('"""T25 NOTATION FOUR (s142)', '"""T37 NOTATION FIVE (s282; made by s284 from s142, see there for what changed).  Below: the Notation Four text.\nT25 NOTATION FOUR (s142)', 1); open('scripts/s282_notation_five.py', 'w').write(s); print('written', len(s))
