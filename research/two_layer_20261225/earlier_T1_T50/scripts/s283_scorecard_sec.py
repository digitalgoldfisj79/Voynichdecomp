"""T18 and T19 scorecard (T19 adds the leader to the ticket; the T18 file as run is work/s120_scorecard_T18_as_run.py): the built notation text beside herbal A on the yardsticks already frozen (functions loaded unchanged from s60, s51, s53, s26).
Every part writes its own file, so a part can be rerun alone.
Usage: python3 -I s120_scorecard.py BUILDPKL TAG PART [args]
   PART = inventory | links | glue | order | trees K0 K1 | consensus | subject
   herbal A is run through the same call in links, glue and order as a check that the code path reproduces the logged figures."""
import sys, re, json, math, pickle, random, collections, statistics as st, time, os
PKL, TAG, PART = sys.argv[1], sys.argv[2], sys.argv[3]; ARGS = sys.argv[4:]; B = pickle.load(open(PKL, 'rb')); t0 = time.time()
UNIT = re.compile(r'c[ktpf]h|ch|sh|[a-z]'); U = lambda w: tuple(UNIT.findall(w)); GAL = {'k', 't', 'p', 'f'}; FUSED = {'ckh': 'k', 'cth': 't', 'cph': 'p', 'cfh': 'f'}; BENCH = {'ch', 'sh'}; TALL = {'p': 't', 'f': 'k'}
built = [[list(ln['vords']) for ln in pg['lines']] for pg in B['BUILT']]; SIGNS = set(B['SIGNS']); MX = max(len(U(s)) for s in SIGNS); LEAD = sorted((list(U(l)) for l in B.get('LEADERS', [])), key=len, reverse=True)
def head(path, argv):
    src = open(path).read().split("\nif __name__ == '__main__':\n")[0]; keep = sys.argv; sys.argv = argv; ns = {'__name__': 'H'}; exec(compile(src, path, 'exec'), ns); sys.argv = keep; return ns
def ticket(w, pf=False):
    """pieces of a built vord by the reading rule: (capital, dress, tall, bench, value) and the true boundaries in glyph units"""
    u = list(U(w)); cap = []
    if pf and len(u) > 1 and u[0] in GAL: cap = [u[0]]; u = u[1:]
    for k in range(min(len(u), MX), 0, -1):
        if ''.join(u[-k:]) in SIGNS: break
    e = u[-k:]; rest = u[:-k]; b = []; g = []; ld = []
    for l_ in LEAD:                                                                                      # T19: a leader standing directly before the value
        if len(rest) >= len(l_) and rest[-len(l_):] == l_: ld = l_; rest = rest[:-len(l_)]; break
    if rest and rest[-1] in BENCH: b = [rest.pop()]
    if rest and rest[-1] in GAL: g = [rest.pop()]
    elif not b and rest and rest[-1] in FUSED: g = [rest.pop()]
    parts = [cap, rest, g, b, ld, e]; cuts, a = set(), 0
    for p in parts[:-1]:
        a += len(p)
        if p and a < len(U(w)): cuts.add(a)
    G = (FUSED.get(g[0], g[0]) if g else ''); return dict(drawer=(TALL.get(G, G), 'b' if (b or (g and g[0] in FUSED)) else ''), value=''.join(ld) + '+' + ''.join(e), cuts=frozenset(cuts))
def card(pages):
    t = [w for p in pages for ln in p for w in ln if not w.startswith('?')]; c = collections.Counter(t); n = len(t)
    adj = sum(1 for p in pages for ln in p for a, b in zip(ln, ln[1:]) if a == b and not a.startswith('?')) / max(1, sum(len(ln) - 1 for p in pages for ln in p))
    return dict(tokens=n, types=len(c), once_share_of_types=round(sum(1 for v in c.values() if v == 1) / len(c), 3), top10_share=round(sum(v for _, v in c.most_common(10)) / n, 3), mean_units=round(st.mean(len(U(w)) for w in t), 2), adjacent_repeat=round(adj, 4),
                types_per_1000=round(st.mean(len(set(t[i:i + 1000])) for i in range(0, n - 999, 500)), 1), top20=c.most_common(20))
out = {}
if PART == 'inventory':
    L = head('scripts/s53_tree.py', ['s53', 'vms', '/dev/null', '0.05'])['L']; real = L.vms_pages(L.sections()[(__import__('os').environ.get('VSECTION', 'herbal A'))]); out = dict(built=card(built), herbal_A=card(real))
    for k in ('tokens', 'types', 'once_share_of_types', 'top10_share', 'mean_units', 'adjacent_repeat', 'types_per_1000'): print(f"{k:22s} built {out['built'][k]} | herbal A {out['herbal_A'][k]}")
elif PART == 'links':
    ns = head('scripts/s60_yardstick.py'.replace('.py', '.py'), ['s60', '/dev/null']) if False else None
    src = open('scripts/s60_yardstick.py').read().split("\nTEXTS = ")[0]; keep = sys.argv; sys.argv = ['s60', '/dev/null']; ns = {'__name__': 'Y'}; exec(compile(src, 's60_head', 'exec'), ns); sys.argv = keep
    ns['cl'] = lambda w: tuple(UNIT.findall(w)); L, arrays, table = ns['L'], ns['arrays'], ns['table']
    out = dict(herbal_A=table(arrays(L.vms_pages(L.sections()[(__import__('os').environ.get('VSECTION', 'herbal A'))])), 20269000), built=table(arrays(built), 20269100))
    for nm in ('herbal_A', 'built'):
        t = out[nm]; print(nm, '| join (first 1 after the word before) %+.3f z %+.0f | place in line %+.3f z %+.0f | page, two units %+.3f z %+.0f | own vord, one unit %+.3f z %+.0f | own vord, two units %+.3f | page, one unit %+.3f | join, two units %+.3f' % (
            t['first 1']['after the word before']['excess'], t['first 1']['after the word before']['z'], t['first 1']['place in line']['excess'], t['first 1']['place in line']['z'], t['first 2']['page']['excess'], t['first 2']['page']['z'],
            t['first 1']['own word']['excess'], t['first 1']['own word']['z'], t['first 2']['own word']['excess'], t['first 1']['page']['excess'], t['first 2']['after the word before']['excess']))
elif PART == 'glue':
    ns = head('scripts/s51_fields.py', ['s51', 'vms', '/dev/null']); L, run = ns['L'], ns['run']; flat = lambda ps: [U(w) for p in ps for ln in p for w in ln if not w.startswith('?')]
    real = L.vms_pages(L.sections()[(__import__('os').environ.get('VSECTION', 'herbal A'))])
    for nm, pages in (('herbal_A', real), ('built', built)):
        r = run('T18', nm, flat(pages[0::2]), flat(pages[1::2]), None, seed=20267200); out[nm] = dict(glue=r['K'][4]['glue'], bits_whole=r['K'][1]['bits'], bits_four=r['K'][4]['bits'], new_buildable=r['K'][4]['new_buildable'], pieces=r['K'][4]['pieces'], seen_share=r['seen_share'])
elif PART == 'order':
    L = head('scripts/s53_tree.py', ['s53', 'vms', '/dev/null', '0.05'])['L']
    for nm, pages in (('herbal_A', L.vms_pages(L.sections()[(__import__('os').environ.get('VSECTION', 'herbal A'))])), ('built', built)):
        r = L.measure(pages, 400, 20263000); out[nm] = {k: r[k] for k in r if k not in ('real', 'mean', 'sd', 'z')}; print(L.show('T18', nm, r))
elif PART == 'trees':
    ns = head('scripts/s53_tree.py', ['s53', 'vms', '/dev/null', '0.05']); grow, cuts_of, leaves = ns['grow'], ns['cuts_of'], ns['leaves']; units = [[U(w) for ln in p for w in ln] for p in built]; types = sorted(set(w for p in units for w in p))
    with open(f'work/s120_{TAG}_trees.jsonl', 'a') as fh:
        for k in range(int(ARGS[0]), int(ARGS[1])):
            idx = list(range(len(units))); random.Random(20268000 + k).shuffle(idx); h = len(idx) // 2; log = []
            tr = collections.Counter(w for i in idx[:h] for w in units[i]); te = collections.Counter(w for i in idx[h:] for w in units[i]); T = grow(tr, te, 0.05, seed=20268100 + k, log=log)
            fh.write(json.dumps(dict(k=k, leaves=len(leaves(T)), nodes=[(x['path'], x['score'], x['kept']) for x in log], cuts={' '.join(w): sorted(cuts_of(T, w)) for w in types})) + '\n'); fh.flush(); print('tree', k, 'leaves', len(leaves(T)), 'root', log[0]['score'], log[0]['kept'], round(time.time() - t0), 's', flush=True)
    sys.exit()
elif PART == 'consensus':
    rows = {}
    for l in open(f'work/s120_{TAG}_trees.jsonl'): r = json.loads(l); rows[r['k']] = r
    rows = [rows[k] for k in sorted(rows)]; N = len(rows); toks, truth = [], []
    for pg in B['BUILT']:
        for ln in pg['lines']:
            for j, w in enumerate(ln['vords']): toks.append(U(w)); truth.append(ticket(w, ln['pf'] and j == 0)['cuts'])
    cnt = collections.Counter(toks); n = len(toks); fq = {w: collections.Counter() for w in cnt}
    for r in rows:
        for k, c in r['cuts'].items():
            for i in c: fq[tuple(k.split())][i] += 1
    cons = {w: set(i for i, c in fq[w].items() if c >= 0.8 * N) for w in cnt}; und = {w: any(0.2 * N < c < 0.8 * N for c in fq[w].values()) for w in cnt}; roots = [r['nodes'][0] for r in rows]; keep = collections.Counter(); seen = collections.Counter()
    for r in rows:
        for path, score, kept in r['nodes']: seen[path] += 1; keep[path] += bool(kept)
    hit = pred = true = 0; byk = collections.Counter(); found = collections.Counter(); last = lasthit = 0
    for w, t in zip(toks, truth):
        c = cons[w]; hit += len(c & t); pred += len(c); true += len(t)
        if t: m = max(t); last += 1; lasthit += m in c                                                       # the boundary before the value
    out = dict(trees=N, decided_share=round(sum(c for w, c in cnt.items() if not und[w]) / n, 3), root_kept=f"{sum(bool(x[2]) for x in roots)}/{N}", root_score_mean=round(st.mean(x[1] for x in roots), 3), root_score_min=round(min(x[1] for x in roots), 3),
               leaves=dict(collections.Counter(r['leaves'] for r in rows)), node_kept={p: f'{keep[p]}/{N}' for p in sorted(seen)}, cut_precision=round(hit / max(pred, 1), 3), cut_recall=round(hit / max(true, 1), 3), value_boundary_found=round(lasthit / max(last, 1), 3),
               consensus_cuts_per_vord=round(pred / n, 2), true_boundaries_per_vord=round(true / n, 2))
elif PART == 'subject':
    rng = random.Random(20261223); P = B['BUILT']; vec = lambda pg, f: collections.Counter(f(w, ln['pf'] and j == 0) for ln in pg['lines'] for j, w in enumerate(ln['vords']))
    def cos(a, b): d = sum(a[k] * b.get(k, 0) for k in a); return d / math.sqrt(sum(v * v for v in a.values()) * sum(v * v for v in b.values()))
    by = collections.defaultdict(dict)
    for i, pg in enumerate(P): by[pg['plant']][pg['source']] = i
    pairs = [(d['silvatico'], d['verse']) for d in by.values() if len(d) == 2]
    for nm, f in (('vords as written', lambda w, pf: w), ('ticket read by the rule (drawer and value, dress ignored)', lambda w, pf: (ticket(w, pf)['drawer'], ticket(w, pf)['value']))):
        V = [vec(pg, f) for pg in P]; real = st.mean(cos(V[a], V[b]) for a, b in pairs); nl = []; bs = [b for _, b in pairs]
        for _ in range(2000): sh = bs[:]; rng.shuffle(sh); nl.append(st.mean(cos(V[a], V[b]) for (a, _), b in zip(pairs, sh)))
        out[nm] = dict(pairs=len(pairs), same_plant=round(real, 4), other_plant=round(st.mean(nl), 4), null_sd=round(st.stdev(nl), 4), z=round((real - st.mean(nl)) / st.stdev(nl), 1), p=(1 + sum(x >= real for x in nl)) / 2001)
json.dump(out, open(f'work/s120_{TAG}_{PART}.json', 'w'), indent=1, default=str); print(PART, json.dumps({k: v for k, v in out.items()}, default=str)[:1800]); print('seconds', round(time.time() - t0))
