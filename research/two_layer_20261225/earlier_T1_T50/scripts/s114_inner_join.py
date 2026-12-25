"""T17 step 0: every junction between two glyph units inside a word box on the herbal A pages, with the atlas inner gap (if any) and
the share of the 20 T8 trees that cut there.  Also marks ZL word breaks that fall inside one box (the positive control), on every atlas page.
Prints counts only: no gap is compared with a cut here.   Usage: python3 -I s114_inner_join.py"""
import sys, re, json, pickle, collections, importlib.util
sys.argv = [sys.argv[0], 'none', '/dev/null', '400']; spec = importlib.util.spec_from_file_location('L', 'scripts/s26_order_ladder.py'); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
UNIT = re.compile(r'c[ktpf]h|ch|sh|[a-z]'); U = lambda w: tuple(UNIT.findall(w)); D = 'ext3/voynichstats_spaces/'
I = json.load(open(D + 'space-inner.json'))['folios']; B = json.load(open(D + 'voynichese-boxes.json'))['folios']; S76 = pickle.load(open('work/s76_breaks.pkl', 'rb')); hdr = S76['hdr']
rows = [json.loads(l) for f in ('work/s55_vms_a.jsonl', 'work/s55_vms_b.jsonl') for l in open(f)]; NT = len(rows); fq = collections.defaultdict(collections.Counter)
for r in rows:
    for k, c in r['cuts'].items():
        w = tuple(k.split()); fq[w]                     # every type gets an entry, cut or not
        for i in c: fq[w][i] += 1
herbA = L.sections()['herbal A']; slim = L.slim()['pages']; pagesA = [f for f in slim if herbA(f)]; inA = [f for f in pagesA if f in I]; print('trees', NT, '| vord types with cuts recorded', len(fq), '| herbal A pages in the slim file', len(pagesA), '| of which in the atlas', len(inA))
# ZL breaks inside one box -> (f, box, char index)
byline = collections.defaultdict(list)
for f, p in B.items():
    for bi, b in enumerate(p['boxes']): byline[(f, b[4])].append((bi, b[5]))
zl = {}
for r in S76['rows']:
    if r['kind'] != 1: continue
    for bi, wd in byline.get((r['f'], r['ln']), []):
        j = wd.find(r['L'] + r['R'])
        if j >= 0: zl[(r['f'], bi, j + len(r['L']) - 1)] = r['mark']; break
J = []; st = collections.Counter(); allj = 0; plainj = 0
for f in I:
    bx = B[f]['boxes']; inn = {(e[0], e[1]): e for e in I[f]}; A = f in inA; h = hdr.get(f, {})
    for bi, b in enumerate(bx):
        wd = b[5] or ''; allj += max(len(wd) - 1, 0)
        if not re.fullmatch(r'[a-z]+', wd): st['boxes not plain a-z'] += 1; continue
        plainj += len(wd) - 1; u = U(wd); n = len(u); st['plain boxes'] += 1; st['plain boxes, herbal A'] += A; tree = u in fq; st['herbal A boxes whose word is a tree type'] += (A and tree); ends = set(); k = -1
        for i in range(1, n):
            k += len(u[i - 1]); ends.add(k); e = inn.get((bi, k))
            J.append(dict(f=f, box=bi, line=b[4], word=wd, n=n, i=i, pos_s=i, pos_e=n - i, a=u[i - 1], b=u[i], k=k, sep=int(e is not None), w=(e[6] / 100 if e else 0.0), gx=(e[2] if e else None), gy=(e[3] if e else None), gw=(e[4] if e else None), gh=(e[5] if e else None),
                          herbA=A, tree=tree, c=(fq[u][i] / NT if tree else None), zl=zl.get((f, bi, k)), H=h.get('$H'), Lang=h.get('$L'), bw=b[2] / len(wd)))
        st['inner entries inside a glyph unit (ch, sh, benched gallows)'] += sum(1 for (b2, k2) in inn if b2 == bi and k2 not in ends and k2 < len(wd) - 1)
print('atlas pages', len(I), '| character junctions in all boxes', allj, '| in plain boxes', plainj, '| atlas says measured 47,135 + touching or joined 85,941 = 133,076'); print(dict(st))
ent = sum(len(v) for v in I.values()); used = sum(x['sep'] for x in J); print('inner entries', ent, '| matched to a junction between glyph units', used, '| ZL breaks inside one box located', len(zl), '| of which on a unit junction', sum(1 for x in J if x['zl'] is not None))
T = [x for x in J if x['herbA'] and x['tree']]; print('TEST SET (herbal A, word is a tree type): boxes', len({(x['f'], x['box']) for x in T}), '| junctions', len(T), '| pages', len({x['f'] for x in T}), '| vord types', len({x['word'] for x in T}), '| hands', dict(collections.Counter(x['H'] for x in T)))
cb = lambda c: 'cut (0.8 or more)' if c >= 0.8 else 'not cut (0.2 or less)' if c <= 0.2 else 'undecided'
print('cut share classes', dict(collections.Counter(cb(x['c']) for x in T))); print('by junction number from the start', {p: dict(collections.Counter(cb(x['c']) for x in T if min(x['pos_s'], 5) == p)) for p in range(1, 6)}); print('by junction number from the end', {p: dict(collections.Counter(cb(x['c']) for x in T if min(x['pos_e'], 5) == p)) for p in range(1, 6)})
pr = collections.defaultdict(collections.Counter)
for x in T: pr[(x['a'], x['b'])][cb(x['c'])] += 1
both = {p: v for p, v in pr.items() if v['cut (0.8 or more)'] >= 30 and v['not cut (0.2 or less)'] >= 30}; print('glyph pairs', len(pr), '| pairs with 30 or more junctions of EACH kind (cut and not cut):', len(both), '| junctions in those pairs', sum(sum(v.values()) for v in both.values()))
print('   ', ' '.join(f"{a}|{b}:{v['cut (0.8 or more)']}/{v['undecided']}/{v['not cut (0.2 or less)']}" for (a, b), v in sorted(both.items(), key=lambda t: -sum(t[1].values()))))
print('overall separated share in the test set (one number, not by cut):', round(sum(x['sep'] for x in T) / len(T), 4))
pickle.dump(dict(J=J, NT=NT, pagesA=inA), open('work/T17_junctions.pkl', 'wb'))
