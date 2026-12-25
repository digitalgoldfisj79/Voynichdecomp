"""T40 step 1: writes scripts/s311_notation_seven.py from the Notation Six writer (s304).  Every replacement must match exactly once.
New options (inactive unless asked for, so that without them the writer rebuilds Six, Five and Four word for word):
  deal=fam    the ending says the property, and a property may hold SEVERAL endings: endings are dealt commonest first, each to the property that still lacks
              the most of its share of use, preferring a property that has no ending with the same first glyph yet.  Every kind of body an ending is seen with stays open.
  open=first  THE OPENING IS CHOSEN FIRST, from the place in the line and the glyph just written (the section's own counts, not clipped), among the openings the
              property's endings allow; only then the ticket inside that opening, by how often it is seen.
  less=F      a share F of the repeats of a property on a page is replaced in place by a property not yet said on that page.
  leans=1     T41: the choice of which property to say next also counts how well its ending suits the place in the line (start, inside, end).
  gam=G       how much the property's own mix of openings still counts in that first choice (0 = not at all; 1 = as much as the neighbour)."""
s = open('/home/claude/scripts/s304_notation_six.py').read()
R = [("ONCE = OPT.get('once', '0') == '1';", "ONCE = OPT.get('once', '0') == '1'; OPENF = OPT.get('open') == 'first'; GAM = float(OPT.get('gam', 0));"),
     ("elif DEAL == 'kind':   ", """elif DEAL == 'fam':                                                                # T40: the ending says the property; a property may hold several endings that differ in their first glyph
    _sm = collections.Counter(); [_sm.update({a[1]: n}) for a, n in AC.items()]; _fg = collections.defaultdict(set); _used = [c for c in CONC if use[c]]
    for g, n in sorted(_sm.items(), key=lambda x: (-x[1], x[0])):
        f = U(g)[0]; pool = [c for c in _used if f not in _fg[c]] or _used; c = max(pool, key=lambda c: (target[c] - got[c], -CONC.index(c))); got[c] += n; _fg[c].add(f)
        for a in sorted((a for a in AC if a[1] == g), key=lambda a: (-AC[a], a)): ADDR[c].append(a); INV[a] = c
elif DEAL == 'kind':   """),
     ("    if not cands: return None\n    wts = []\n", """    if not cands: return None
    if OPENF and only is None and CTX:                                           # T40: the opening first, from the neighbour; then the ticket inside it
        byx = collections.defaultdict(list); [byx[klass(a[0], ld + a[1])].append(a) for a in cands]; xs = sorted(byx); tot = sum(AC.get(a, 1) for a in cands)
        wx = [px(x, pos, prev) * ((sum(AC.get(a, 1) for a in byx[x]) / tot) / p0(x)) ** GAM * (math.exp(PMIX * tzp(x, pi)) if PMIX else 1) for x in xs]
        cs = byx[rng.choices(xs, wx)[0]]; return rng.choices(cs, [AC.get(a, 1) * math.exp(ATAU * tz('a', a, pi)) * psign(a[1], pos3) for a in cs])[0]
    wts = []\n"""),
     ("once=ONCE, pmix=PMIX));", "once=ONCE, pmix=PMIX, open=OPENF, gam=GAM)); print('endings per property:', sorted(collections.Counter(len({a[1] for a in ADDR[c]}) for c in CONC if use[c]).items()), '| properties given a spare ticket', stat['properties given a ticket never seen in herbal A']);")]
R += [("ONCE = OPT.get('once', '0') == '1';", "ONCE = OPT.get('once', '0') == '1'; LESS = float(OPT.get('less', 0));"),
      ("use = collections.Counter(e[0] for pg in PAGES for e in pg['entries']); CONC = sorted(N.P104,",
       """if LESS:                                                                         # T40: the page repeats itself less: a share LESS of the repeats of a property on a page is replaced, in place, by a property not yet said there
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
use = collections.Counter(e[0] for pg in PAGES for e in pg['entries']); CONC = sorted(N.P104,""")]
R += [("LESS = float(OPT.get('less', 0));", "LESS = float(OPT.get('less', 0)); LEANS = OPT.get('leans', '0') == '1';"),
      ("pos_ = placeof(j, n, pf_line and j == 0, j == n - 1 and j > 0); wq = []", "pos_ = placeof(j, n, pf_line and j == 0, j == n - 1 and j > 0); wq = []; pos3_ = 'first' if j == 0 else 'end' if (j == n - 1 or k + 1 >= len(ents)) else 'in'"),
      ("AC.get(a, 1) * clip(prat1(klass(a[0], ld_ + a[1]), pos_) if LEANP else pratio(klass(a[0], ld_ + a[1]), pos_, prev)) for a in ad", "AC.get(a, 1) * clip(prat1(klass(a[0], ld_ + a[1]), pos_) if LEANP else pratio(klass(a[0], ld_ + a[1]), pos_, prev)) * (psign(a[1], pos3_) if LEANS else 1) for a in ad")]
for a, b in R: assert s.count(a) == 1, (s.count(a), a[:70]); s = s.replace(a, b)
s = s.replace('"""T39 NOTATION SIX (s304;', '"""T40 NOTATION SEVEN (s311; made by s310 from s304, see there for what changed).  Below: the Notation Six text.\nT39 NOTATION SIX (s304;', 1); open('/home/claude/scripts/s311_notation_seven.py', 'w').write(s); print('written', len(s))
