"""T23 NOTATION THREE (s138; s134 plus fuse=RATE: an entry from a benched or tall list and the next entry may be written as one vord; ends=1: on the last vord of a line the signs or/am and o/g change places).
Reading rule adds: after the back body, a front part that ends in a number sign and carries a bench or tall sign is a second entry.
T22 NOTATION TWO (s134; s123 plus options given as name=value after the seventh argument: sheet=TAU a start taste per physical sheet, page=TAU per page,
rows=part|ail each line written as a row of a table in fixed column order, posblind=1 start drawn blind to the place in the line).  With no option the output equals s123.
T19 NOTATION ONE: the plant register with a seventh list (medium or grade) written as a leader, and a scribe who may write any of the next W entries.
Built on s119 (Notation Zero, variant 2); the only changes are marked A and B.
READING RULE, from the right:
    value  = the longest ending that is a sign of the counting sequence (simple signs only)
    leader = the longest leader sign standing directly before the value (seventh list: with what, or how much)          [A]
    bench  = ch or sh directly before that (a benched tall sign cth/ckh/cph/cfh = tall sign + bench)
    tall   = k or t before that (p reads as t, f as k);   list = (tall, bench);   the value is the item's number in that list
    everything in front is DRESS and is ignored; on the first vord of a paragraph a leading tall letter is a capital and is ignored.
B: the next entry written is drawn from the following W entries with weight P(what follows the start | place in line, last glyph before)^BETA, as measured on herbal A.
Usage: python3 -I s123_notation_one.py [SEED] [OUTPKL] [W] [BETA] [MINC] [mod|nomod] [LATE]
   W = look-ahead (1 = source order);  MINC = fewest manuscript examples a context needs before the start is drawn from it (10**9 = no dress);  nomod = no seventh list;
   LATE = most places an entry may be written after its turn in the source (default: no limit, as first run; the head of the window is written when it has waited that long)"""
import sys, re, json, math, pickle, random, collections, importlib.util, os
A = sys.argv; SEED = int(A[1]) if len(A) > 1 else 20261222; OUT = A[2] if len(A) > 2 else 'work/T19_build.pkl'; W = int(A[3]) if len(A) > 3 else 4; BETA = float(A[4]) if len(A) > 4 else 1.0; MINC = int(A[5]) if len(A) > 5 else 8; MODS = (A[6] != 'nomod') if len(A) > 6 else True; LATE = int(A[7]) if len(A) > 7 else 10 ** 9; WAIT = []
OPT = dict(a.split('=') for a in A[8:]); STAU = float(OPT.get('sheet', 0)); PTAU = float(OPT.get('page', 0)); ROWS = OPT.get('rows', ''); POSB = OPT.get('posblind', '0') == '1'; FUSE = float(OPT.get('fuse', 0)); ENDS = OPT.get('ends', '0') == '1'; SWAP = {'or': 'am', 'am': 'or', 'o': 'g', 'g': 'o'}
sys.argv = [A[0], 'none', '/dev/null', '400']; spec = importlib.util.spec_from_file_location('L', 'scripts/s26_order_ladder.py'); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L); sys.argv = A
UNIT = re.compile(r'c[ktpf]h|ch|sh|[a-z]'); U = lambda w: UNIT.findall(w); GAL = {'k', 't', 'p', 'f'}; FUSED = {'ckh': 'k', 'cth': 't', 'cph': 'p', 'cfh': 'f'}; BENCH = {'ch', 'sh'}; CORE = ('d', 'o', 's', 'y', 'l', 'r', 'q', 'qo'); TALL = {'p': 't', 'f': 'k'}
LEAD_E = [x for x in os.environ.get('VLEADE', 'e,ee,eod,eee').split(',') if x]; LEAD_O = [x for x in os.environ.get('VLEADO', 'od,old,yd,ald,ord,os').split(',') if x]; LEADERS = LEAD_E + LEAD_O                                                         # [A] in order of their frequency in herbal A's endings
rng = random.Random(SEED)

# ------------------------------------------------------------------ herbal A as written (for the type case and the habits only)
S = L.slim()['pages']; herbA = L.sections()[(__import__('os').environ.get('VSECTION', 'herbal A'))]; ok = lambda w: re.fullmatch(r'[a-z]+', w) is not None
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
def sheet_of(name):
    L_ = int(re.match(r'f(\d+)', name).group(1))
    if L_ <= 56: q = (L_ - 1) // 8; return (q, min(L_ - 8 * q - 1, 8 * q + 8 - L_))
    return (7, {57: 0, 66: 0, 58: 1, 65: 1}[L_])
_vc, _vt = __import__('os').environ.get('VCOUNT'), __import__('os').environ.get('VTMPL'); REALT = [x for x in REAL if not _vt or x[0] in _vt.split(',')]; REAL = [x for x in REAL if not _vc or x[0] in _vc.split(',')]
SHEET = [sheet_of(f) for f, _ in REALT]
TMPL = [[(ln['pf'], sum(1 for w in ln['words'] if ok(w))) for ln in pg if any(ok(w) for w in ln['words'])] for _, pg in REALT]

# ------------------------------------------------------------------ type case, and the simple signs in it
PV = pickle.load(open('work/s56_parse_vms.pkl', 'rb')); cand = sorted(((''.join(k), v) for k, v in PV['lists'][-1].items() if k and not any(u in GAL or u in FUSED or u in BENCH for u in k)), key=lambda t: -t[1]); VALS = []
for f, p in cand:
    if any(f.startswith(d) and f[len(d):] in VALS for d in CORE): continue
    VALS.append(f)
ATOM = []                                                                                                                                                                   # [A] simple signs: not a leader, not leader + sign, not two signs joined
for f in VALS:
    joined = any(f.endswith(s) and len(f) > len(s) and (f[:-len(s)] in LEADERS or f[:-len(s)] in ATOM) for s in ATOM)
    if joined or f in LEADERS or f[0] == 'e' or set(f) - set('aoylrmnisdg') or (len(f) > 1 and f[0] in 'dq') or re.search(r'd.', f): continue
    ATOM.append(f)
def parser(signs, leaders=()):
    S_ = set(signs); mx = max(len(U(v)) for v in signs); LD = sorted((U(l) for l in leaders), key=len, reverse=True)
    def parse(w, pf=False):
        u = U(w); cap = ''
        if pf and len(u) > 1 and u[0] in GAL: cap = u[0]; u = u[1:]
        for k in range(min(len(u), mx), 0, -1):
            e = ''.join(u[-k:])
            if e in S_: break
        else: return None
        rest = u[:-k]; B = G = ld = ''; fused = False
        for l in LD:
            if len(rest) >= len(l) and rest[-len(l):] == l: ld = ''.join(l); rest = rest[:-len(l)]; break
        if rest and rest[-1] in BENCH: B = rest.pop()
        if rest and rest[-1] in GAL: G = rest.pop()
        elif not B and rest and rest[-1] in FUSED: G = FUSED[rest.pop()]; B = 'ch'; fused = True
        return dict(cap=cap, D=''.join(rest), G=G, B=B, fused=fused, L=ld, E=e)
    return parse
parse_case = parser(VALS)                                                         # habits are measured exactly as in Notation Zero: whole type case, no leaders
parse_lead = parser(ATOM, LEADERS)                                                # the manuscript read by the new rule, for reporting only
def parser3(signs, leaders):
    S_ = set(signs); mx = max(len(U(v)) for v in signs); LD = sorted((U(l) for l in leaders), key=len, reverse=True)
    def body(u):
        for k in range(min(len(u), mx), 0, -1):
            if ''.join(u[-k:]) in S_: break
        else: return None
        e = ''.join(u[-k:]); rest = u[:-k]; ld = b = g = ''; fz = False
        for l in LD:
            if len(rest) >= len(l) and rest[-len(l):] == l: ld = ''.join(l); rest = rest[:-len(l)]; break
        if rest and rest[-1] in BENCH: b = rest.pop()
        if rest and rest[-1] in GAL: g = rest.pop()
        elif not b and rest and rest[-1] in FUSED: g = FUSED[rest.pop()]; b = 'ch'; fz = True
        return dict(G=g, B=b, L=ld, E=e, fused=fz), rest
    def parse(w, pf=False):
        u = U(w); cap = ''
        if pf and len(u) > 1 and u[0] in GAL: cap = u[0]; u = u[1:]
        r = body(u)
        if r is None: return None
        back, rest = r; front = None
        if rest:
            r2 = body(list(rest))
            if r2 is not None and (r2[0]['G'] or r2[0]['B']): front, rest = r2
        return dict(cap=cap, D=''.join(rest), front=front, back=back)
    return parse
parse3m = parser3(ATOM, LEADERS)
def hab(w, pf):
    r = parse3m(w, pf)
    if r is None: return None
    fb = r['front'] or r['back']; return dict(cap=r['cap'], D=r['D'], G=fb['G'], B=fb['B'], fused=fb['fused'], E=fb['L'] + fb['E'], two=r['front'] is not None)

# ------------------------------------------------------------------ habits measured on herbal A
C3, C2, C1 = (collections.defaultdict(collections.Counter) for _ in range(3)); CB = collections.defaultdict(collections.Counter); CF = collections.defaultdict(collections.Counter); CC = collections.defaultdict(collections.Counter); CD = collections.defaultdict(collections.Counter)
X3, X2, X1 = (collections.defaultdict(collections.Counter) for _ in range(3)); X0 = collections.Counter()                                                                 # [B] what follows the start, given place and the last glyph before
DR = collections.Counter(); stat = collections.Counter(); real_parsed = []; DRW = collections.Counter(); xof = lambda p: ('G' + p['G']) if p['G'] else 'B' if p['B'] else 'E' + U(p['E'])[0]
xd = lambda p: ('G' + TALL.get(p['G'], p['G'])) if p['G'] else 'B' if p['B'] else 'E' + U(p['E'])[0]; ms_lead = collections.Counter()
for f, pg in REAL:
    for ln in pg:
        ws = ln['words']; n = len(ws); prev = '^'
        for j, w in enumerate(ws):
            if not ok(w): prev = '^'; continue
            pf = ln['pf'] and j == 0; pos = 'pf' if pf else 'lf' if j == 0 else 'll' if j == n - 1 else 'in'; p = hab(w, pf); stat['tokens'] += 1; q = parse_lead(w, pf)
            if q is not None:
                ms_lead['read'] += 1
                if q['L']: fam = 'e' if q['L'] in LEAD_E else 'od'; ms_lead[fam] += 1; ms_lead[fam + ' bare'] += not q['G'] and not q['B']
            if p is None: stat['no ending from the type case'] += 1; prev = U(w)[-1]; continue
            real_parsed.append((pos, prev, p, ln['pf'])); DR[p['D']] += 1; prev = U(w)[-1]
DRESS = {d for d, c in DR.items() if c >= 5 and not any(x in BENCH or x in GAL or x in FUSED for x in U(d))}
for pos, prev, p, pfl in real_parsed:
    if p['D'] not in DRESS: stat['rare start'] += 1; continue
    stat['read by the rule'] += 1; stat['two-body'] += p['two']; x = xof(p); C3[(pos, prev, x)][p['D']] += 1; C2[(pos, x)][p['D']] += 1; C1[x][p['D']] += 1; C3[('*', prev, x)][p['D']] += 1; C2[('*', x)][p['D']] += 1; g = TALL.get(p['G'], p['G']); DRW[(g, 'b' if p['B'] else '')] += 1
    y = xd(p); X3[(pos, prev)][y] += 1; X2[prev][y] += 1; X1[pos][y] += 1; X0[y] += 1
    if pos == 'pf': CC[bool(p['G'])][p['cap']] += 1
    if p['B'] and not p['fused']: CB[(bool(p['G']), U(p['E'])[0])][p['B']] += 1; CB['all'][p['B']] += 1
    if p['G']: CD[(g, pfl)][p['G']] += 1
    if p['G'] and p['B']: CF[p['G']][p['fused']] += 1
NX = len(X0)
def draw(counter):
    ks = list(counter); return rng.choices(ks, [counter[k] for k in ks])[0]
_TZ = {}
def tdraw(c):
    ks = list(c)
    if not (STAU or PTAU): return rng.choices(ks, [c[k] for k in ks])[0]
    w = []
    for k in ks:
        z = 0.0
        for tau, u in ((STAU, ('s',) + SHEET[pi]), (PTAU, ('p', pi))):
            if tau:
                if (u, k) not in _TZ: _TZ[(u, k)] = random.Random(f'{SEED}|{u}|{k}').gauss(0, 1)
                z += tau * _TZ[(u, k)]
        w.append(c[k] * math.exp(z))
    return rng.choices(ks, w)[0]
def dress(pos, prev, x):
    if POSB: pos = '*'
    for c in (C3[(pos, prev, x)], C2[(pos, x)], C1[x]):
        if sum(c.values()) >= MINC: return tdraw(c)
    return ''
def px(x, pos, prev):
    for c in (X3[(pos, prev)], X2[prev], X1[pos], X0):
        n = sum(c.values())
        if n >= 30 or c is X0: return (c[x] + 0.5) / (n + 0.5 * NX)

# ------------------------------------------------------------------ content: the tagged period herbals; [A] media and grades attached to their nearest entry
H = json.load(open('dl_gpt/slots/input/historical.json')); P104 = set(H['p104']); mf = collections.Counter(t for ents in H['texts'].values() for e in ents.values() for _, t in e if t and t.split('/')[0] in ('medium', 'mod'))
MEDIA = [t for t, _ in sorted(((t, c) for t, c in mf.items() if t.startswith('medium/')), key=lambda x: -x[1])[:len(LEAD_E)]]; GRADE = [t for t, _ in sorted(((t, c) for t, c in mf.items() if t.startswith('mod/')), key=lambda x: -x[1])[:len(LEAD_O)]]
LEADER_OF = dict(zip(MEDIA, LEAD_E)); LEADER_OF.update(zip(GRADE, LEAD_O)); MOD_OF = {v: k for k, v in LEADER_OF.items()}; att = collections.Counter()
def plant_entries(text, plant):
    """[concept, remedy number, medium or grade] in the order of the source; a remedy = a run of tags with at most two untagged words between them"""
    out, run, gap, r, mods = [], [], 0, 0, []
    for i, (w, t) in enumerate(H['texts'][text].get(plant, [])):
        if t in P104:
            if run and gap > 2: r += 1; run = []
            if not run or run[-1] != t: run.append(t); out.append([t, r, None, i])
            gap = 0
        else:
            gap += 1
            if t in LEADER_OF: mods.append((i, t))
    for i, t in (mods if MODS else []):
        c = [(abs(i - e[3]), e[3] > i, k) for k, e in enumerate(out) if e[2] is None and abs(i - e[3]) <= 3]; att['media and grades seen'] += 1
        if c: out[min(c)[2]][2] = t; att['attached'] += 1
    return [(c, r, m) for c, r, m, _ in out]
CANDS = sorted(((t, p, plant_entries(t, p)) for t in ('silvatico', 'verse') for p in H['texts'][t]), key=lambda x: -len(x[2])); order = sorted(range(len(TMPL)), key=lambda i: -sum(n for _, n in TMPL[i]))
FREQ = collections.Counter(); att.clear()
for t in H['texts']:
    for p in H['texts'][t]: FREQ.update(c for c, _, _ in plant_entries(t, p))
ATT = dict(att)                                                                   # counted once over every plant of every source
PAGES = [None] * len(TMPL)
for i, (t, p, e) in zip(order, CANDS):
    need = sum(n for _, n in TMPL[i]); ent = list(e)
    for k, t2 in enumerate(('dictionary', 'short', 'simon')):
        if len(ent) < need: ent += [(c, 1000 * (1 + k) + r, m) for c, r, m in plant_entries(t2, p)]
    PAGES[i] = dict(source=t, plant=p, entries=ent[:need], available=len(ent), room=need)

# ------------------------------------------------------------------ the key: the six lists of Notation Zero, a counting sequence of simple signs, and the seventh list
cls = lambda c: c.split('/')[0]; ail = sorted((c for c in P104 if cls(c) == 'med'), key=lambda c: (-FREQ[c], c)); tot = sum(FREQ[c] for c in ail); acc = 0; LISTS = {('', ''): [], ('k', ''): [], ('t', ''): [], ('', 'b'): [], ('k', 'b'): [], ('t', 'b'): []}
for c in ail:
    LISTS[('', '') if acc < 0.645 * tot else ('k', '') if acc < 0.839 * tot else ('t', '')].append(c); acc += FREQ[c]
for k, d in (('part', ('', 'b')), ('prep', ('k', 'b')), ('admin', ('t', 'b'))): LISTS[d] = sorted((c for c in P104 if cls(c) == k), key=lambda c: (-FREQ[c], c))
NS = max(len(v) for v in LISTS.values()); SIGNS = ATOM[:NS]; parse_key = parser(SIGNS, LEADERS); KEY = {d: {c: SIGNS[i] for i, c in enumerate(v)} for d, v in LISTS.items()}; INV = {d: {s: c for c, s in m.items()} for d, m in KEY.items()}; WHERE = {c: d for d, m in KEY.items() for c in m}
def decode(w, pf=False):
    p = parse_key(w, pf)
    return None if p is None else (INV.get((TALL.get(p['G'], p['G']), 'b' if p['B'] else ''), {}).get(p['E']), MOD_OF.get(p['L']))
parse_key3 = parser3(SIGNS, LEADERS)
def decode3(w, pf=False, last=False):
    p = parse_key3(w, pf)
    if p is None: return None
    out = []
    for nm in ('front', 'back'):
        b = p[nm]
        if b is None: continue
        s_ = b['E']
        if nm == 'back' and last and ENDS: s_ = SWAP.get(s_, s_)
        out.append((INV.get((TALL.get(b['G'], b['G']), 'b' if b['B'] else ''), {}).get(s_), MOD_OF.get(b['L'])))
    return out
val = lambda e: LEADER_OF.get(e[2], '') + KEY[WHERE[e[0]]][e[0]]; head = lambda e: ('G' + WHERE[e[0]][0]) if WHERE[e[0]][0] else 'B' if WHERE[e[0]][1] else 'E' + U(val(e))[0]

# ------------------------------------------------------------------ the writer
BUILT = []; wstat = collections.Counter(); psh = lambda g, v: CB[(bool(g), U(v)[0])] if sum(CB[(bool(g), U(v)[0])].values()) >= 20 else CB['all']
def sign_of(e, last): s_ = KEY[WHERE[e[0]]][e[0]]; return SWAP.get(s_, s_) if (last and ENDS) else s_
def core_of(e, pf_line, last):
    (g, b) = WHERE[e[0]]; v = LEADER_OF.get(e[2], '') + sign_of(e, last); G = draw(CD[(g, pf_line)]) if g and CD[(g, pf_line)] else g; fz = bool(G and b and CF[G] and draw(CF[G]))
    return (('c' + G + 'h' + v) if fz else G + (draw(psh(G, v)) if b else '') + v), ('G' + G) if G else 'B' if b else 'E' + U(v)[0], bool(G)
for pi, pg in enumerate(PAGES):
    ents = list(pg['entries']); k = 0; lines = []; place = list(range(len(ents)))
    for pf_line, n in TMPL[pi]:
        if k >= len(ents): break
        line = []; lent = []; prev = '^'
        for j in range(n):
            if k >= len(ents): break
            pf = pf_line and j == 0
            if W > 1:
                cq = list(range(k, min(k + W, len(ents)))); q = k if k - place[k] >= LATE else rng.choices(cq, [px(head(ents[i]), 'pf' if pf else 'lf' if j == 0 else 'in', prev) ** BETA for i in cq])[0]; wstat['entries written out of source order'] += q != k; ents.insert(k, ents.pop(q)); place.insert(k, place.pop(q))
            two = bool(FUSE) and k + 1 < len(ents) and WHERE[ents[k][0]] != ('', '') and rng.random() < FUSE; best = None
            for nb in ((2, 1) if two else (1,)):
                es = ents[k:k + nb]; last = j == n - 1 or k + nb >= len(ents); pos = 'pf' if pf else 'lf' if j == 0 else 'll' if last else 'in'; want = [(e[0], e[2]) for e in es]
                for attempt in range(60 if nb == 1 else 20):
                    parts = [core_of(e, pf_line, last and i == nb - 1) for i, e in enumerate(es)]; cap = draw(CC[parts[0][2]]) if pf and CC[parts[0][2]] else ''
                    w = cap + (dress(pos, prev, parts[0][1]) if attempt < (45 if nb == 1 else 15) else '') + ''.join(p[0] for p in parts)
                    if decode3(w, pf, last) == want: best = w; break
                    wstat['redrawn: would have read differently'] += 1
                if best is not None: break
                if nb == 2: wstat['fusing given up'] += 1
            if best is None:
                e = ents[k]; (g, b) = WHERE[e[0]]; nb = 1; best = (('c' + g + 'h') if (g and b) else g + ('ch' if b else '')) + LEADER_OF.get(e[2], '') + sign_of(e, last); wstat['fallback, bare ticket'] += 1; wstat['fallback unreadable'] += decode3(best, pf, last) != [(e[0], e[2])]
            wstat['two-body vords'] += nb == 2
            for i in range(nb): WAIT.append((pi, k + i, place[k + i], KEY[WHERE[ents[k + i][0]]][ents[k + i][0]]))
            line.append(best); lent.append(ents[k:k + nb]); prev = U(best)[-1]; k += nb
        lines.append(dict(pf=pf_line, vords=line, entries=[x[0] for x in lent], entries2=lent))
    BUILT.append(dict(source=pg['source'], plant=pg['plant'], lines=lines))

# ------------------------------------------------------------------ read-back and reports
tot = good = 0
for pg in BUILT:
    for ln in pg['lines']:
        for j, (w, es) in enumerate(zip(ln['vords'], ln['entries2'])): tot += 1; good += decode3(w, ln['pf'] and j == 0, j == len(ln['vords']) - 1) == [(e[0], e[2]) for e in es]
toks = [w for pg in BUILT for ln in pg['lines'] for w in ln['vords']]; ent_all = [e for pg in BUILT for ln in pg['lines'] for e in ln['entries']]; nr = stat['read by the rule']
bl = collections.Counter()
for c, r, mod in ent_all:
    if mod: fam = 'e' if LEADER_OF[mod] in LEAD_E else 'od'; bl[fam] += 1; bl[fam + ' bare'] += WHERE[c] == ('', '')
if __name__ == '__main__':
    print(f'settings: seed {SEED} look-ahead {W} power {BETA} minc {MINC} seventh list {MODS}')
    print('counting sequence:', ' '.join(SIGNS)); print('seventh list:', '; '.join(f"{LEADER_OF[t]} = {t.split('/')[1]}" for t in MEDIA + GRADE))
    print('herbal A read by the new rule: vords read', ms_lead['read'], '| with an e leader', ms_lead['e'], f"({100 * ms_lead['e bare'] / max(ms_lead['e'], 1):.1f}% of them bare)", '| with an od leader', ms_lead['od'], f"({100 * ms_lead['od bare'] / max(ms_lead['od'], 1):.1f}% bare)", '| leader share %.1f%%' % (100 * (ms_lead['e'] + ms_lead['od']) / ms_lead['read']))
    print('built: entries', len(ent_all), '| with an e leader', bl['e'], f"({100 * bl['e bare'] / max(bl['e'], 1):.1f}% bare)", '| with an od leader', bl['od'], f"({100 * bl['od bare'] / max(bl['od'], 1):.1f}% bare)", '| leader share %.1f%%' % (100 * (bl['e'] + bl['od']) / len(ent_all)), '| attachment over all sources:', ATT)
    print('drawer shares    herbal A | built'); [print('   %-10s %5.1f%% | %5.1f%%' % ((d[0] or '-') + ' ' + (d[1] and 'bench' or '-'), 100 * DRW[d] / nr, 100 * sum(1 for e in ent_all if WHERE[e[0]] == d) / len(ent_all))) for d in LISTS]
    print('writer:', dict(wstat)); print('two-body share: herbal A %.3f | built %.3f | entries written %d' % (stat['two-body'] / nr, wstat['two-body vords'] / tot, sum(len(x) for pg in BUILT for ln in pg['lines'] for x in ln['entries2']))); print('READ-BACK (entry and leader): %d of %d (%.2f%%)' % (good, tot, 100 * good / tot)); cnt = collections.Counter(toks); print('built: tokens', len(toks), 'types', len(cnt), '| seen once', round(sum(1 for v in cnt.values() if v == 1) / len(cnt), 3), '| top', cnt.most_common(14))
    print('sample page', BUILT[0]['source'], BUILT[0]['plant']); [print('   ', ' '.join(ln['vords'])) for ln in BUILT[0]['lines'][:5]]
    pickle.dump(dict(seed=SEED, OPT=OPT, LATE=LATE, WAIT=WAIT, W=W, BETA=BETA, MINC=MINC, MODS=MODS, BUILT=BUILT, KEY=KEY, INV=INV, LISTS=LISTS, SIGNS=SIGNS, ATOM=ATOM, VALS=VALS, LEADERS=LEADERS, LEAD_E=LEAD_E, LEAD_O=LEAD_O, LEADER_OF=LEADER_OF, DRESS=sorted(DRESS), TMPL=TMPL, PAGES=PAGES, FREQ=dict(FREQ),
                     herbalA_stat=dict(stat), herbalA_leaders=dict(ms_lead), built_leaders=dict(bl), attach=ATT, herbalA_drawers={d: DRW[d] for d in DRW}, writer_stat=dict(wstat), readback=(good, tot)), open(OUT, 'wb'))
