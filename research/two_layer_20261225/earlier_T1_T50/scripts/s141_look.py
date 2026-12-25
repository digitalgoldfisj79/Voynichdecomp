"""T25 look at herbal A before Notation Four is designed (descriptive).  Usage: python3 -I s141_look.py"""
import sys, re, json, math, pickle, collections, importlib.util, random
sys.argv = ['x', '1', '/dev/null', '4', '1', '8', 'mod', '3']; spec = importlib.util.spec_from_file_location('N', 'scripts/s138_notation_three.py'); N = importlib.util.module_from_spec(spec); spec.loader.exec_module(N)
U, GAL, FUSED, BENCH, TALL = N.U, N.GAL, N.FUSED, N.BENCH, N.TALL; P1 = N.parser(N.ATOM, N.LEADERS); MARK = lambda x: x in GAL or x in FUSED or x in BENCH; out = {}
rows = []
for f, pg in N.REAL:
    for ln in pg:
        ws = ln['words']; n = len(ws); prev = '^'
        for j, w in enumerate(ws):
            if not N.ok(w): prev = '^'; continue
            pf = ln['pf'] and j == 0; pos = 'pf' if pf else 'lf' if j == 0 else 'll' if j == n - 1 else 'in'; p = P1(w, pf); rows.append((f, pos, prev, w, p)); prev = U(w)[-1]
cnt = collections.Counter(r[3] for r in rows); once = {w for w, c in cnt.items() if c == 1}; print('vords', len(rows), 'types', len(cnt), 'one-offs', len(once))
# A: where the start (everything in front of the single body) comes from
def klass(p):
    if p is None: return 'no ending'
    d = U(p['D'])
    if not d: return 'no start'
    if any(MARK(x) for x in d): return 'start holds a bench or tall sign'
    return 'plain start, one of the 53' if p['D'] in N.DRESS else 'plain start, rare'
A = collections.defaultdict(lambda: [0, set(), 0])
for f, pos, prev, w, p in rows: k = klass(p); A[k][0] += 1; A[k][1].add(w); A[k][2] += w in once
print('\nA. start class: tokens | types | one-off vords'); [print(f'   {k:36s} {v[0]:5d} | {len(v[1]):4d} | {v[2]:4d}') for k, v in sorted(A.items(), key=lambda x: -x[1][0])]; out['A'] = {k: (v[0], len(v[1]), v[2]) for k, v in A.items()}
# B: the starts that hold a mark: pre + mark cluster + link
B = collections.Counter(); LK = collections.Counter(); PRE = collections.Counter(); MK = collections.Counter(); X = collections.Counter(); T = collections.defaultdict(set); ex = collections.defaultdict(collections.Counter); nmark = 0
def split(d):
    i = max(k for k, x in enumerate(d) if MARK(x)); j = i
    while j > 0 and MARK(d[j - 1]): j -= 1
    return ''.join(d[:j]), d[j:i + 1], ''.join(d[i + 1:])
def mtype(units):
    g = any(x in GAL or x in FUSED for x in units); b = any(x in BENCH or x in FUSED for x in units); return 'tall+bench' if g and b else 'tall' if g else 'bench'
for f, pos, prev, w, p in rows:
    if p is None or klass(p) != 'start holds a bench or tall sign': continue
    pre, mk, link = split(U(p['D'])); nmark += 1; LK[link] += 1; PRE[pre] += 1; MK[''.join(mk)] += 1; bt = 'tall+bench' if p['G'] and p['B'] else 'tall' if p['G'] else 'bench' if p['B'] else 'leader' if p['L'] else 'plain'; X[(mtype(mk), bt)] += 1; T[link].add(w); ex[link][w] += 1
print('\nB. starts holding a mark:', nmark); print('   link after the mark:', [(k or '(none)', v, len(T[k])) for k, v in LK.most_common(14)]); print('   before the mark:', [(k or '(none)', v) for k, v in PRE.most_common(10)]); print('   mark:', MK.most_common(12))
print('   front mark x back body:'); [print(f'      {a:11s} then {b:11s} {v:4d}') for (a, b), v in sorted(X.items(), key=lambda x: -x[1])]
for l in ['o', '', 'e', 'eo', 'ol', 'y']: print(f"   examples link '{l}':", ex[l].most_common(12))
out['B'] = dict(n=nmark, link=LK.most_common(30), pre=PRE.most_common(20), mark=MK.most_common(20), cross={f'{a}|{b}': v for (a, b), v in X.items()})
# C: how much of the join and of the line effect sits in forms the notation leaves free (which bench, joined or not, p/f for t/k), given the content class
def cmi(trip, nsh=200, seed=1):
    def H(c): n = sum(c.values()); return -sum(v / n * math.log2(v / n) for v in c.values())
    def mi(tr):
        tot = 0; G = collections.defaultdict(list)
        for z, a, b in tr: G[z].append((a, b))
        for z, ab in G.items(): tot += len(ab) / len(tr) * (H(collections.Counter(a for a, _ in ab)) + H(collections.Counter(b for _, b in ab)) - H(collections.Counter(ab)))
        return tot
    obs = mi(trip); rg = random.Random(seed); G = collections.defaultdict(list)
    for i, (z, a, b) in enumerate(trip): G[z].append(i)
    nl = []
    for _ in range(nsh):
        bb = [None] * len(trip)
        for z, ix in G.items():
            sh = [trip[i][2] for i in ix]; rg.shuffle(sh)
            for i, v in zip(ix, sh): bb[i] = v
        nl.append(mi([(z, a, v) for (z, a, _), v in zip(trip, bb)]))
    m = sum(nl) / len(nl); sd = (sum((x - m) ** 2 for x in nl) / (len(nl) - 1)) ** 0.5; return round(obs - m, 4), round(sd, 4)
C = {}
ok_rows = [(f, pos, prev, w, p) for f, pos, prev, w, p in rows if p is not None and klass(p) in ('no start', 'plain start, one of the 53', 'plain start, rare')]
def form(p):
    u = U(p['D']); body = U(''.join(U(''.join([]))) or '') ; return None
def raw_follow(w, p): return U(w)[len(U(p['cap'])) + len(U(p['D']))] if len(U(w)) > len(U(p['cap'])) + len(U(p['D'])) else '$'
tr_join = [(N.xd(dict(G=p['G'], B=p['B'], E=p['L'] + p['E'])), prev, raw_follow(w, p)) for f, pos, prev, w, p in ok_rows if prev != '^']; tr_pos = [(N.xd(dict(G=p['G'], B=p['B'], E=p['L'] + p['E'])), pos, raw_follow(w, p)) for f, pos, prev, w, p in ok_rows]
C['free form given content class x last glyph before'] = cmi(tr_join); C['free form given content class x place in line'] = cmi(tr_pos)
tr2 = [(1, prev, N.xd(dict(G=p['G'], B=p['B'], E=p['L'] + p['E']))) for f, pos, prev, w, p in ok_rows if prev != '^']; C['content class x last glyph before'] = cmi(tr2); tr3 = [(1, pos, N.xd(dict(G=p['G'], B=p['B'], E=p['L'] + p['E']))) for f, pos, prev, w, p in ok_rows]; C['content class x place in line'] = cmi(tr3)
tr4 = [(1, pos, p['D']) for f, pos, prev, w, p in ok_rows]; C['start string x place in line'] = cmi(tr4); tr5 = [(1, pos, U(w)[0]) for f, pos, prev, w, p in rows]; C['first glyph x place in line (all vords)'] = cmi(tr5)
print('\nC. bits above shuffle (null SD):'); [print(f'   {k:55s} {v[0]:+.4f} ({v[1]:.4f})') for k, v in C.items()]; out['C'] = C
# D: endings inside the line and at its end, and what the content would give
D = collections.defaultdict(collections.Counter)
for f, pos, prev, w, p in rows:
    if p is not None and p['E'] in N.SIGNS: D['end' if pos == 'll' else 'first' if pos in ('lf', 'pf') else 'in'][p['E']] += 1
Bq = pickle.load(open('work/T22_build_n2flow_0.pkl', 'rb')); q = collections.Counter(Bq['KEY'][d][e[0]] for pg in Bq['BUILT'] for ln in pg['lines'] for e in ln['entries'] for d in [next(dd for dd, m in Bq['KEY'].items() if e[0] in m)])
ni, ne, nf = (sum(D[k].values()) for k in ('in', 'end', 'first')); nq = sum(q.values()); print(f'\nD. sign: share inside, at line end, at line start, in built content (n inside {ni}, end {ne}, first {nf})')
for s in N.SIGNS[:24]: print(f"   {s:6s} {100 * D['in'][s] / ni:5.1f} | {100 * D['end'][s] / ne:5.1f} | {100 * D['first'][s] / nf:5.1f} | {100 * q[s] / nq:5.1f}")
out['D'] = {s: (D['in'][s] / ni, D['end'][s] / ne, D['first'][s] / nf, q[s] / nq) for s in N.SIGNS}
# E: sources
H = N.H; print('\nE. sources:', {t: (len(H['texts'][t]), sum(len(N.plant_entries(t, p)) for p in H['texts'][t])) for t in H['texts']}); print('   pages by source in the current build:', collections.Counter(pg['source'] for pg in N.PAGES)); print('   starts in use:', len(N.DRESS))
json.dump(out, open('work/s141_look.json', 'w'), indent=1, default=str)
