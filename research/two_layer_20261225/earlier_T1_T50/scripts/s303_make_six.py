"""T39 step 1: writes scripts/s304_notation_six.py from the Notation Five writer (s282), changing only what Notation Six adds.  Every replacement must match exactly once.
New options (inactive unless asked for, so that without them the writer rebuilds Five and Four word for word):
  once=1   each property is said once on a page: repeats in the plant's entry are dropped, and a page with room left goes on through the rest of the list of 104
           (each once, commoner ones tending to come sooner); only when the whole list is used does a second round begin.  The key is dealt for this new usage.
  pmix=TAU each page has its own mix of kinds of body: the weight of a ticket is tilted by exp(TAU x a number drawn once for that page and that kind)."""
s = open('/home/claude/scripts/s282_notation_five.py').read()
R = [("GUARD = OPT.get('guard', '0') == '1'", "GUARD = OPT.get('guard', '0') == '1'; ONCE = OPT.get('once', '0') == '1'; PMIX = float(OPT.get('pmix', 0))"),
     ("use = collections.Counter(e[0] for pg in PAGES for e in pg['entries']); CONC = sorted(N.P104,",
      """if ONCE:                                                                         # each property once on a page; then the rest of the list, each once; then a second round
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
use = collections.Counter(e[0] for pg in PAGES for e in pg['entries']); CONC = sorted(N.P104,"""),
     ("def prat1(x, pos):", """def tzp(x, pi):                                                                  # the page's own leaning toward a kind of body (bench, each tall sign, neither)
    key = ('p', pi, x if x[0] != 'E' else 'E')
    if key not in _TZ: _TZ[key] = random.Random(f'{SEED}|{key}').gauss(0, 1)
    return _TZ[key]
def prat1(x, pos):"""),
     ("                w *= psign(a[1], pos3)\n", "                w *= psign(a[1], pos3)\n            if PMIX and only is None: w *= math.exp(PMIX * tzp(klass(a[0], ld + a[1]), pi))\n"),
     ("fuse2=FUSE2, sheet=STAU, ticket=ATAU))", "fuse2=FUSE2, sheet=STAU, ticket=ATAU, once=ONCE, pmix=PMIX)); print('once:', 'own properties per page mean %.1f, pages needing a second round %d' % (sum(pg['own'] for pg in PAGES) / len(PAGES), sum(pg['rounds'] > 0 for pg in PAGES)) if ONCE else 'off')")]
for a, b in R: assert s.count(a) == 1, (s.count(a), a[:70]); s = s.replace(a, b)
s = s.replace('"""T37 NOTATION FIVE (s282;', '"""T39 NOTATION SIX (s304; made by s303 from s282, see there for what changed).  Below: the Notation Five text.\nT37 NOTATION FIVE (s282;', 1); open('/home/claude/scripts/s304_notation_six.py', 'w').write(s); print('written', len(s))
