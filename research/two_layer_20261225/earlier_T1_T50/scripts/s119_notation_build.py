"""T18 NOTATION ZERO, variant 2: a register of the properties of a plant, written with a one-leaf key.   (variant 1: work/s119_notation_build_v1_superseded.py)
One entry (one of the 104 concepts) per vord.  READING RULE, from the right:
    value  = the longest ending that is a sign of the counting sequence
    bench  = ch or sh standing directly before the value (a benched gallows cth/ckh/cph/cfh = tall sign + bench)
    tall   = k or t before that (p reads as t, f reads as k)
    drawer = (tall, bench);  the value is the item's number in that drawer's list
    everything in front is DRESS and is ignored; on the first vord of a paragraph a leading tall letter is a capital and is ignored.
Content layer: the tagged period herbals + the key.   Dress layer: the scribe's habits measured on herbal A (start given the last glyph before, the place in
the line and what follows; sh for ch; benched or plain gallows; p/f display forms; capitals).
Usage: python3 -I s119_notation_build.py [SEED] [OUTPKL] [MINC]     MINC = fewest manuscript examples a context needs before the start is drawn from it (default 8)"""
import sys, re, json, math, pickle, random, collections, importlib.util, os
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 20261222; OUT = sys.argv[2] if len(sys.argv) > 2 else 'work/T18_build.pkl'; MINC = int(sys.argv[3]) if len(sys.argv) > 3 else 8; _a = sys.argv
sys.argv = [_a[0], 'none', '/dev/null', '400']; spec = importlib.util.spec_from_file_location('L', 'scripts/s26_order_ladder.py'); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L); sys.argv = _a
UNIT = re.compile(r'c[ktpf]h|ch|sh|[a-z]'); U = lambda w: UNIT.findall(w); GAL = {'k', 't', 'p', 'f'}; FUSED = {'ckh': 'k', 'cth': 't', 'cph': 'p', 'cfh': 'f'}; BENCH = {'ch', 'sh'}; CORE = ('d', 'o', 's', 'y', 'l', 'r', 'q', 'qo'); TALL = {'p': 't', 'f': 'k'}
rng = random.Random(SEED)

# ------------------------------------------------------------------ herbal A as written (for the type case and the dress habits only)
S = L.slim()['pages']; herbA = L.sections()['herbal A']; ok = lambda w: re.fullmatch(r'[a-z]+', w) is not None
REAL = []
for f, Ls in S.items():
    if not herbA(f): continue
    page = []
    for r in Ls.values():
        t = (r.get('t') or {}).get('ZLZB')
        if not t: continue
        words = [w for w in re.split(r'[ .]+', (r.get('s') or {}).get('ZLZB') or t) if w]
        if words: page.append(dict(pf=(r.get('u') or '').startswith('@'), words=words))
    if page: REAL.append((f, page))
TMPL = [[(ln['pf'], sum(1 for w in ln['words'] if ok(w))) for ln in pg if any(ok(w) for w in ln['words'])] for _, pg in REAL]

# ------------------------------------------------------------------ type case: herbal A's own ending forms (T8 consensus parse), pure endings, commonest first
PV = pickle.load(open('work/s56_parse_vms.pkl', 'rb')); cand = sorted(((''.join(k), v) for k, v in PV['lists'][-1].items() if k and not any(u in GAL or u in FUSED or u in BENCH for u in k)), key=lambda t: -t[1]); VALS = []
for f, p in cand:
    if any(f.startswith(d) and f[len(d):] in VALS for d in CORE): continue          # a start sign + a commoner sign: left to be read that way
    VALS.append(f)
def parser(signs):
    S_ = set(signs); mx = max(len(U(v)) for v in signs)
    def parse(w, pf=False):
        u = U(w); cap = ''
        if pf and len(u) > 1 and u[0] in GAL: cap = u[0]; u = u[1:]
        for k in range(min(len(u), mx), 0, -1):
            e = ''.join(u[-k:])
            if e in S_: break
        else: return None
        rest = u[:-k]; B = G = ''; fused = False
        if rest and rest[-1] in BENCH: B = rest.pop()
        if rest and rest[-1] in GAL: G = rest.pop()
        elif not B and rest and rest[-1] in FUSED: G = FUSED[rest.pop()]; B = 'ch'; fused = True
        return dict(cap=cap, D=''.join(rest), G=G, B=B, fused=fused, E=e)
    return parse
parse_case = parser(VALS)                                                         # the manuscript is read with the whole type case

# ------------------------------------------------------------------ dress habits measured on herbal A
C3, C2, C1 = (collections.defaultdict(collections.Counter) for _ in range(3)); CB = collections.defaultdict(collections.Counter); CF = collections.defaultdict(collections.Counter); CC = collections.defaultdict(collections.Counter); CD = collections.defaultdict(collections.Counter)
DR = collections.Counter(); stat = collections.Counter(); real_parsed = []; DRW = collections.Counter(); xof = lambda p: ('G' + p['G']) if p['G'] else 'B' if p['B'] else 'E' + U(p['E'])[0]
for f, pg in REAL:
    for ln in pg:
        ws = ln['words']; n = len(ws); prev = '^'
        for j, w in enumerate(ws):
            if not ok(w): prev = '^'; continue
            pf = ln['pf'] and j == 0; pos = 'pf' if pf else 'lf' if j == 0 else 'll' if j == n - 1 else 'in'; p = parse_case(w, pf); stat['tokens'] += 1
            if p is None: stat['no ending from the type case'] += 1; prev = U(w)[-1]; continue
            real_parsed.append((pos, prev, p, ln['pf'])); DR[p['D']] += 1; prev = U(w)[-1]
DRESS = {d for d, c in DR.items() if c >= 5}
for pos, prev, p, pfl in real_parsed:
    if p['D'] not in DRESS: stat['rare start'] += 1; continue
    stat['read by the rule'] += 1; x = xof(p); C3[(pos, prev, x)][p['D']] += 1; C2[(pos, x)][p['D']] += 1; C1[x][p['D']] += 1; g = TALL.get(p['G'], p['G']); DRW[(g, 'b' if p['B'] else '')] += 1
    if pos == 'pf': CC[bool(p['G'])][p['cap']] += 1
    if p['B'] and not p['fused']: CB[(bool(p['G']), U(p['E'])[0])][p['B']] += 1; CB['all'][p['B']] += 1
    if p['G']: CD[(g, pfl)][p['G']] += 1
    if p['G'] and p['B']: CF[p['G']][p['fused']] += 1
def draw(counter):
    ks = list(counter); return rng.choices(ks, [counter[k] for k in ks])[0]
def dress(pos, prev, x):
    for c in (C3[(pos, prev, x)], C2[(pos, x)], C1[x]):
        if sum(c.values()) >= MINC: return draw(c)
    return ''

# ------------------------------------------------------------------ content: the tagged period herbals, one plant from one source per page
H = json.load(open('dl_gpt/slots/input/historical.json')); P104 = set(H['p104'])
def plant_entries(text, plant):
    """(concept, remedy number) in the order of the source; a remedy = a run of tags with at most two untagged words between them"""
    out, run, gap, r = [], [], 0, 0
    for w, t in H['texts'][text].get(plant, []):
        if t in P104:
            if run and gap > 2: r += 1; run = []
            if not run or run[-1] != t: run.append(t); out.append((t, r))
            gap = 0
        else: gap += 1
    return out
CANDS = sorted(((t, p, plant_entries(t, p)) for t in ('silvatico', 'verse') for p in H['texts'][t]), key=lambda x: -len(x[2])); order = sorted(range(len(TMPL)), key=lambda i: -sum(n for _, n in TMPL[i]))
FREQ = collections.Counter()
for t in H['texts']:
    for p in H['texts'][t]: FREQ.update(c for c, _ in plant_entries(t, p))
PAGES = [None] * len(TMPL)
for i, (t, p, e) in zip(order, CANDS):
    need = sum(n for _, n in TMPL[i]); ent = list(e)
    for t2 in ('dictionary', 'short', 'simon'):
        if len(ent) < need: ent += [(c, 1000 * (1 + k) + r) for k, (c, r) in [(('dictionary', 'short', 'simon').index(t2), x) for x in plant_entries(t2, p)]]
    PAGES[i] = dict(source=t, plant=p, entries=ent[:need], available=len(ent), room=need)

# ------------------------------------------------------------------ the key: six numbered lists, one counting sequence
cls = lambda c: c.split('/')[0]; ail = sorted((c for c in P104 if cls(c) == 'med'), key=lambda c: (-FREQ[c], c)); tot = sum(FREQ[c] for c in ail); acc = 0; LISTS = {('', ''): [], ('k', ''): [], ('t', ''): [], ('', 'b'): [], ('k', 'b'): [], ('t', 'b'): []}
for c in ail:
    LISTS[('', '') if acc < 0.645 * tot else ('k', '') if acc < 0.839 * tot else ('t', '')].append(c); acc += FREQ[c]
for k, d in (('part', ('', 'b')), ('prep', ('k', 'b')), ('admin', ('t', 'b'))): LISTS[d] = sorted((c for c in P104 if cls(c) == k), key=lambda c: (-FREQ[c], c))
NS = max(len(v) for v in LISTS.values()); SIGNS = VALS[:NS]; parse_key = parser(SIGNS); KEY = {d: {c: SIGNS[i] for i, c in enumerate(v)} for d, v in LISTS.items()}; INV = {d: {s: c for c, s in m.items()} for d, m in KEY.items()}; WHERE = {c: d for d, m in KEY.items() for c in m}
def decode(w, pf=False):
    p = parse_key(w, pf)
    return None if p is None else INV.get((TALL.get(p['G'], p['G']), 'b' if p['B'] else ''), {}).get(p['E'])

# ------------------------------------------------------------------ the writer
BUILT = []; wstat = collections.Counter(); psh = lambda g, e: CB[(bool(g), U(e)[0])] if sum(CB[(bool(g), U(e)[0])].values()) >= 20 else CB['all']
for pi, pg in enumerate(PAGES):
    ents = pg['entries']; k = 0; lines = []
    for pf_line, n in TMPL[pi]:
        if k >= len(ents): break
        line = []; prev = '^'; m = min(n, len(ents) - k)
        for j in range(m):
            c, r = ents[k]; (g, b) = WHERE[c]; e = KEY[(g, b)][c]; pf = pf_line and j == 0; pos = 'pf' if pf else 'lf' if j == 0 else 'll' if j == m - 1 else 'in'; best = None
            for attempt in range(60):
                G = draw(CD[(g, pf_line)]) if g and CD[(g, pf_line)] else g; fused = bool(G and b and CF[G] and draw(CF[G]))
                core = ('c' + G + 'h' + e) if fused else G + (draw(psh(G, e)) if b else '') + e; cap = draw(CC[bool(G)]) if pf and CC[bool(G)] else ''
                w = cap + (dress(pos, prev, xof(dict(G=G, B=b, E=e))) if attempt < 45 else '') + core
                if decode(w, pf) == c: best = w; break
                wstat['redrawn: would have read differently'] += 1
            if best is None: best = (('c' + g + 'h') if (g and b) else g + ('ch' if b else '')) + e; wstat['fallback, bare ticket'] += 1; wstat['fallback unreadable'] += decode(best, pf) != c
            line.append(best); prev = U(best)[-1]; k += 1
        lines.append(dict(pf=pf_line, vords=line, entries=ents[k - len(line):k]))
    BUILT.append(dict(source=pg['source'], plant=pg['plant'], lines=lines))

# ------------------------------------------------------------------ read-back and reports
tot = good = 0
for pg in BUILT:
    for ln in pg['lines']:
        for j, (w, (c, r)) in enumerate(zip(ln['vords'], ln['entries'])): tot += 1; good += decode(w, ln['pf'] and j == 0) == c
toks = [w for pg in BUILT for ln in pg['lines'] for w in ln['vords']]; ent_all = [c for p in PAGES for c, _ in p['entries']]; nr = stat['read by the rule']
if __name__ == '__main__':
    print('herbal A as written:', dict(stat), '| read by the rule %.1f%% | dress list %d | type case %d signs, key uses the first %d' % (100 * nr / stat['tokens'], len(DRESS), len(VALS), NS))
    print('   display forms: share written p among t-drawer vords, first lines of paragraphs %.2f, other lines %.2f | f among k: %.2f, %.2f' % tuple(CD[(g, l)][d] / max(1, sum(CD[(g, l)].values())) for g, d in (('t', 'p'), ('k', 'f')) for l in (True, False)))
    print('   capitals on paragraph-first vords', {('with own tall sign' if a else 'without'): dict(c) for a, c in CC.items()}, '| sh share of benches', round(CB['all']['sh'] / sum(CB['all'].values()), 3), '| benched share', {g: round(c[True] / sum(c.values()), 2) for g, c in CF.items()})
    print('drawer shares    herbal A | built'); [print('   %-10s %5.1f%% | %5.1f%%   (%d concepts)' % ((d[0] or '-') + ' ' + (d[1] and 'bench' or '-'), 100 * DRW[d] / nr, 100 * sum(1 for c in ent_all if WHERE[c] == d) / len(ent_all), len(LISTS[d]))) for d in LISTS]
    print('counting sequence:', ' '.join(SIGNS)); [print('  list', (d[0] or '-') + (d[1] and '+bench' or ''), '|', '; '.join(f"{i + 1} {c.split('/')[1]}" for i, c in enumerate(v))) for d, v in LISTS.items()]
    print('content: pages', len(PAGES), '| entries written', tot, 'of', sum(sum(n for _, n in t) for t in TMPL), 'places | pages short', sum(1 for p in PAGES if p['available'] < p['room']), '| sources', dict(collections.Counter(p['source'] for p in PAGES)), '| plants on two pages', sum(1 for v in collections.Counter(p['plant'] for p in PAGES).values() if v > 1), '| concepts never used', sum(1 for c in P104 if c not in set(ent_all)))
    print('writer:', dict(wstat)); print('READ-BACK: %d of %d entries recovered (%.2f%%)' % (good, tot, 100 * good / tot)); print('built: tokens', len(toks), 'types', len(set(toks)))
    print('sample page', BUILT[0]['source'], BUILT[0]['plant']); [print('   ', ' '.join(ln['vords'])) for ln in BUILT[0]['lines'][:5]]
    pickle.dump(dict(seed=SEED, BUILT=BUILT, KEY=KEY, INV=INV, LISTS=LISTS, SIGNS=SIGNS, VALS=VALS, DRESS=sorted(DRESS), TMPL=TMPL, PAGES=PAGES, FREQ=dict(FREQ), herbalA_stat=dict(stat), herbalA_drawers={d: DRW[d] for d in DRW}, writer_stat=dict(wstat), readback=(good, tot),
                     habits=dict(capitals={a: dict(c) for a, c in CC.items()}, bench=dict(CB['all']), fused={g: dict(c) for g, c in CF.items()}, display={str(k): dict(v) for k, v in CD.items()}, dress_counts=dict(DR))), open(OUT, 'wb'))
