"""T45 THE DESK VERSION of Notation Seven: three leaves and a die.  Everything on the leaves is counted on one half of the language B herbal pages; the text is written on the other half's line layout.
Usage: python3 -I s360_desk_writer.py AB|BA SEED OUTPKL [look=4] [cells=5] [nopen=14] [leaves=DIR]
LEAF 1  key: property -> ending; the openings the ending takes; the starts that are safe when it stands bare
LEAF 2  opening by what was just written (last glyph, line start, paragraph start): five cells and "6 = this page's own opening"
LEAF 3  start by place, last glyph and kind of opening: six cells
Reader: skip the start, find the last bench or tall sign, read what follows; with neither, strip the longest start that leaves two glyphs or more."""
import sys, os, re, json, pickle, random, collections
os.chdir('/home/claude'); DIR, SEED, OUT = sys.argv[1], int(sys.argv[2]), sys.argv[3]; OPT = dict(a.split('=', 1) for a in sys.argv[4:]); LOOK = int(OPT.get('look', 4)); CELLS = int(OPT.get('cells', 5)); NOPEN = int(OPT.get('nopen', 14)); WAIT = int(OPT.get('wait', 2)); FLAT = OPT.get('flat') == '1'   # bound: inside a line read leaf 2 on its general row whatever was just written
CH, SH = ('A', 'B') if DIR == 'AB' else ('B', 'A'); U = re.compile(r'c[ktpf]h|ch|sh|[a-z]').findall; MARK = {'ch', 'sh', 'k', 't', 'p', 'f', 'ckh', 'cth', 'cph', 'cfh'}; TALLS = {'k', 't', 'p', 'f', 'ckh', 'cth', 'cph', 'cfh'}; STARTS = ('qo', 'ol', 'o', 'd', 'y', 'l', 's'); okw = lambda w: re.fullmatch(r'[a-z]+', w) is not None
def parse(w):
    """-> (start, opening, ending) by the reader's rule"""
    u = U(w); m = [i for i, x in enumerate(u) if x in MARK]
    if m:
        pre, e = ''.join(u[:m[-1] + 1]), ''.join(u[m[-1] + 1:])
        for s in STARTS:
            if pre.startswith(s) and U(pre[len(s):]) and U(pre[len(s):])[0] in MARK: return s, pre[len(s):], e
        return '', pre, e
    for s in STARTS:
        if w.startswith(s) and len(U(w[len(s):])) >= 2: return s, '', w[len(s):]
    return '', '', w
klass = lambda o: 'none' if not o else 'tall' if any(x in TALLS for x in U(o)) else 'bench'
grp = lambda g: g if g in ('y', 'n') else 'l or r' if g in ('l', 'r') else 'other'
def share(counter, k):
    """k cells shared among the choices in proportion to their counts (largest remainders), commonest first"""
    tot = sum(counter.values()); it = sorted(counter.items(), key=lambda x: (-x[1], x[0])); q = [(c * k / tot, a) for a, c in it]; n = {a: int(x) for x, a in q}; left = k - sum(n.values())
    for x, a in sorted(q, key=lambda t: -(t[0] - int(t[0])))[:left]: n[a] += 1
    return [a for a, _ in it for _ in range(n[a])]
# ------------------------------------------------------------------ count on one half
RC = pickle.load(open(f'work/T37/real_herbalBh{CH}.pkl', 'rb')); RS = pickle.load(open(f'work/T37/real_herbalBh{SH}.pkl', 'rb')); obs = []
for pg in RC['BUILT']:
    for ln in pg['lines']:
        prev = None
        for j, w in enumerate(ln['vords']):
            if not okw(w): prev = None; continue
            s, o, e = parse(w); row = ('paragraph start' if ln['pf'] else 'line start') if j == 0 else ('?' if prev is None else prev); obs.append(dict(s=s, o=o, e=e, row=row, first=j == 0, prev=prev)); prev = U(w)[-1]
OC = collections.Counter(x['o'] for x in obs if x['e']); OPEN = [o for o, _ in OC.most_common(NOPEN)]; assert '' in OPEN; good = [x for x in obs if x['e'] and x['o'] in OPEN and x['row'] != '?']
LASTS = [g for g, _ in collections.Counter(x['prev'] for x in good if x['prev']).most_common(8)]; rowof = lambda r: r if r in ('paragraph start', 'line start') or r in LASTS else 'other'
EC = collections.Counter(x['e'] for x in good if parse(x['e']) == ('', '', x['e']))                # endings that read back when they stand bare
TAKES = collections.defaultdict(collections.Counter); [TAKES[x['e']].update([x['o']]) for x in good]
L2 = collections.defaultdict(collections.Counter); [L2[rowof(x['row'])].update([x['o']]) for x in good]; L2['general'] = collections.Counter(x['o'] for x in good)
L3 = collections.defaultdict(collections.Counter)
for x in good: L3[(('first',) if x['first'] else ('in', grp(x['prev']))) + (klass(x['o']),)].update([x['s']])
LEAF2 = {r: share(c, CELLS) for r, c in L2.items()}; LEAF3 = {r: share(c, 6) for r, c in L3.items()}
D = pickle.load(open(f'work/T45/content_{DIR}_{SEED}.pkl', 'rb')); use = collections.Counter(e[0] for pg in D['PAGES'] for e in pg['entries']); props = [c for c, _ in sorted(use.items(), key=lambda x: (-x[1], x[0]))]; ends = [e for e, _ in sorted(EC.items(), key=lambda x: (-x[1], x[0]))]; assert len(ends) >= len(props)
KEY = dict(zip(props, ends)); READ = {e: c for c, e in KEY.items()}; SAFE = {e: [s for s in STARTS if parse(s + e) == (s, '', e)] for e in READ}
def reader(w): return READ.get(parse(w)[2])
# ------------------------------------------------------------------ write on the other half's layout
rnd = random.Random(SEED); die = lambda: rnd.randint(1, 6); BUILT = []; stat = collections.Counter()
for pi, (pg, cp) in enumerate(zip(RS['BUILT'], D['PAGES'])):
    items = [e[0] for e in cp['entries']]; passed = collections.Counter(); k = 0; lines = []
    r = die()
    while r == 6: r = die()
    own = LEAF2['general'][r - 1 if r - 1 < CELLS else CELLS - 1]                                       # this page's own opening
    queue = list(range(len(items)))
    for ln in pg['lines']:
        vs, es = [], []; prev = None
        for j in range(len(ln['vords'])):
            if not queue: break
            row = ('paragraph start' if ln['pf'] else 'line start') if j == 0 else ('general' if FLAT else rowof(prev)); cells = LEAF2.get(row) or LEAF2['general']; r = die(); want = own if r == 6 else cells[min(r, CELLS) - 1]; stat['die showed 6: the page\'s own opening'] += r == 6
            win = queue[:LOOK]; pick = None
            if passed[win[0]] < WAIT: pick = next((i for i in win if want in TAKES[KEY[items[i]]]), None)
            if pick is None:
                pick = win[0]; e = KEY[items[pick]]; o = want if want in TAKES[e] else next((c for c in cells if c in TAKES[e]), None) or TAKES[e].most_common(1)[0][0]; stat['took the first waiting item with another opening'] += o != want
            else: e = KEY[items[pick]]; o = want
            for i in win:
                if i == pick: break
                passed[i] += 1
            stat['said out of order'] += pick != win[0]; queue.remove(pick)
            c3 = LEAF3.get((('first',) if j == 0 else ('in', grp(prev))) + (klass(o),)) or ['']; s = c3[die() - 1]
            if not o and s and s not in SAFE[e]: s = ''; stat['start dropped: not safe on a bare ending'] += 1
            w = s + o + e; vs.append(w); es.append([(items[pick], 0, None)]); prev = U(w)[-1]
        lines.append(dict(pf=ln['pf'], vords=vs, entries2=es, entries=[x[0] for x in es]))
    BUILT.append(dict(source=pg['source'], plant=cp.get('plant', pg['source']), lines=lines, own=own))
tot = sum(len(l['vords']) for p in BUILT for l in p['lines']); goodn = sum(reader(w) == e[0][0] for p in BUILT for l in p['lines'] for w, e in zip(l['vords'], l['entries2']))
B = dict(RS); B.update(BUILT=BUILT, readback=(goodn, tot), seed=SEED, OPT=OPT, KEY=KEY, LEAF2=LEAF2, LEAF3={' | '.join(k): v for k, v in LEAF3.items()}, TAKES={e: sorted(TAKES[e]) for e in READ}, SAFE=SAFE, OPEN=OPEN, stat=dict(stat)); pickle.dump(B, open(OUT, 'wb'))
print(f"READ-BACK: {goodn} of {tot} vords ({100 * goodn / tot:.2f}%) | properties in the key {len(KEY)} | openings {OPEN} | last glyphs with a row {LASTS} | {dict(stat)} | types {len({w for p in BUILT for l in p['lines'] for w in l['vords']})}")
if OPT.get('leaves'):
    d = OPT['leaves']; os.makedirs(d, exist_ok=True); W = 'LEAVES MADE BY CLAUDE FROM COUNTS ON HALF ' + CH + ' OF THE LANGUAGE B HERBAL PAGES, WITH ENDINGS DEALT TO PROPERTIES BY CLAUDE. NOT A READING OF THE VOYNICH MANUSCRIPT. DO NOT USE TO READ A VOYNICH PAGE.\n\n'; sh = lambda x: x if x else '(none)'
    with open(f'{d}/leaf_1_key.txt', 'w') as f:
        f.write(W + 'LEAF 1. THE KEY. property | its ending | openings the ending takes | starts that are safe when the ending stands bare\n\n')
        for c in props: e = KEY[c]; f.write(f"{c:32s} | {e:8s} | {' '.join(sh(o) for o in sorted(TAKES[e], key=lambda o: -TAKES[e][o])):40s} | {' '.join(SAFE[e]) or '(none)'}\n")
    with open(f'{d}/leaf_2_opening.txt', 'w') as f:
        f.write(W + f'LEAF 2. THE OPENING. Find the row for what you have just written. Roll the die: 1 to {CELLS} reads a cell; 6 = this page\'s own opening (settled at the top of the page by a roll on the general row).\n\n' + f"{'just written':18s} | " + ' | '.join(f'{i + 1:^6d}' for i in range(CELLS)) + '\n')
        for r in ['general', 'paragraph start', 'line start'] + LASTS + ['other']:
            if r in LEAF2: f.write(f"{('-' + r) if r in LASTS else r:18s} | " + ' | '.join(f'{sh(o):^6s}' for o in LEAF2[r]) + '\n')
    with open(f'{d}/leaf_3_start.txt', 'w') as f:
        f.write(W + 'LEAF 3. THE START. Row: first in the line or not; the last glyph just written; the kind of opening you chose. Roll the die and read the cell. On a bare ending use the start only if leaf 1 lists it as safe.\n\n' + f"{'row':34s} | " + ' | '.join(f'{i + 1:^6d}' for i in range(6)) + '\n')
        for r in sorted(LEAF3, key=lambda r: (r[0] != 'first', r)): f.write(f"{', '.join(('first in line' if r[0] == 'first' else 'after -' + r[1],) + (('opening: ' + r[-1]),)):34s} | " + ' | '.join(f'{sh(o):^6s}' for o in LEAF3[r]) + '\n')
    with open(f'{d}/sample_page.txt', 'w') as f:
        pg = BUILT[0]; f.write(W + f"First page written by the desk rules (seed {SEED}; this page's own opening: {sh(pg['own'])}). Each line: the vords, then what each says.\n\n")
        for ln in pg['lines']: f.write(' '.join(ln['vords']) + '\n      ' + ' | '.join(e[0][0] for e in ln['entries2']) + '\n')
