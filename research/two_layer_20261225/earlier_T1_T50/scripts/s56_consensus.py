"""T8 stage 2: consensus cuts over the refits of stage 1, and the fields read off them.
A cut is a consensus cut if at least 80% of the trees make it.  Each vord's consensus pieces are then lined up on K ordered slots
(K = most pieces any common vord has); slot lists fitted by EM over the possible line-ups.   Usage: python3 -I s56_consensus.py vms|known OUTJSON"""
import sys, json, math, random, itertools, collections, pickle
WHAT, OUT = sys.argv[1], sys.argv[2]
src = open('scripts/s53_tree.py').read().split("\nif __name__ == '__main__':\n")[0]
sys.argv = [sys.argv[0], 'vms', '/dev/null', '0.05']; ns = {'__name__': 'T'}; exec(compile(src, 's53_head', 'exec'), ns); L, U, bundle_lang = ns['L'], ns['U'], ns['bundle_lang']
rows = [json.loads(l) for f in (f'work/s55_{WHAT}_a.jsonl', f'work/s55_{WHAT}_b.jsonl') for l in open(f)]; N = len(rows); truth = None
if WHAT == 'vms': toks = [U(w) for p in L.vms_pages(L.sections()['herbal A']) for ln in p for w in ln if not w.startswith('?')]
else: toks, truth, sizes = bundle_lang(20267301, 7000, 0.6)
cnt = collections.Counter(toks); n = len(toks); fq = {w: collections.Counter() for w in cnt}
for r in rows:
    for k, c in r['cuts'].items():
        w = tuple(k.split())
        for i in c: fq[w][i] += 1
cons = {w: sorted(i for i, c in fq[w].items() if c >= 0.8 * N) for w in cnt}; undecided = {w: any(0.2 * N < c < 0.8 * N for c in fq[w].values()) for w in cnt}
res = dict(what=WHAT, trees=N, tokens=n, types=len(cnt), leaves=dict(collections.Counter(r['leaves'] for r in rows)), decided_share=round(sum(c for w, c in cnt.items() if not undecided[w]) / n, 3))
keep = collections.Counter(); seen = collections.Counter()
for r in rows:
    for path, score, kept in r['nodes']: seen[path] += 1; keep[path] += bool(kept)
res['node_kept'] = {p: f'{keep[p]}/{N}' for p in sorted(seen)}
if truth is not None:
    hit = pred = true = 0
    for w, t in zip(toks, truth): c = set(cons[w]); hit += len(c & t); pred += len(c); true += len(t)
    res.update(cut_precision=round(hit / max(pred, 1), 3), cut_recall=round(hit / max(true, 1), 3))
pieces = {w: [w[a:b] for a, b in zip([0] + cons[w], cons[w] + [len(w)])] for w in cnt}; order = sorted(cnt, key=lambda w: -cnt[w]); acc = 0; K = 1
for w in order:
    acc += cnt[w]; K = max(K, len(pieces[w]))
    if acc >= 0.995 * n: break
K = min(K, 6); res['slots'] = K; P = [collections.defaultdict(float) for _ in range(K)]; use = [w for w in cnt if len(pieces[w]) <= K]
def lineups(m): return list(itertools.combinations(range(K), m))
for w in use:                                                            # start: pieces spread evenly over the slots
    m = len(pieces[w]); sl = [round(j * (K - 1) / (m - 1)) if m > 1 else None for j in range(m)]
    for a in lineups(m):
        wt = 1.0 if (m > 1 and list(a) == sl) else (1.0 / K if m == 1 else 0.02)
        for s in range(K): P[s][pieces[w][a.index(s)] if s in a else ()] += cnt[w] * wt
for it in range(40):
    tot = [sum(p.values()) for p in P]; Q = [collections.defaultdict(float) for _ in range(K)]
    for w in use:
        m = len(pieces[w]); sc = []
        for a in lineups(m): sc.append(math.prod((P[s].get(pieces[w][a.index(s)] if s in a else (), 0.0) + 1e-6) / tot[s] for s in range(K)))
        t = sum(sc)
        for a, x in zip(lineups(m), sc):
            for s in range(K): Q[s][pieces[w][a.index(s)] if s in a else ()] += cnt[w] * x / t
    P = Q
tot = [sum(p.values()) for p in P]; parse = {}
for w in use:
    m = len(pieces[w]); a = max(lineups(m), key=lambda a: math.prod((P[s].get(pieces[w][a.index(s)] if s in a else (), 0.0) + 1e-6) / tot[s] for s in range(K))); parse[w] = [pieces[w][a.index(s)] if s in a else () for s in range(K)]
F = [collections.Counter() for _ in range(K)]
for w, fl in parse.items():
    for s in range(K): F[s][fl[s]] += cnt[w]
res['fields'] = []
for s in range(K):
    f = F[s].most_common(); t = sum(c for _, c in f); a = 0; n95 = 0
    for _, c in f:
        a += c; n95 += 1
        if a >= 0.95 * t: break
    res['fields'].append(dict(slot=s + 1, distinct=len([x for x, _ in f if x]), n95=n95, empty=round(F[s].get((), 0) / t, 3), top=[(''.join(x) or '∅', round(c / t, 4)) for x, c in f[:20]]))
res['parsed_share'] = round(sum(cnt[w] for w in parse) / n, 3); json.dump(res, open(OUT, 'w'), ensure_ascii=False, indent=1)
pickle.dump(dict(K=K, lists=[{x: c / sum(F[s].values()) for x, c in F[s].items()} for s in range(K)], parse=parse, cons=cons), open(f'work/s56_parse_{WHAT}.pkl', 'wb'))
print(WHAT, '| trees', N, '| leaves per tree', res['leaves'], '| nodes kept', res['node_kept'], '| tokens with no undecided position', res['decided_share'], '| slots', K, '| parsed', res['parsed_share'], ('| consensus cuts right %.2f found %.2f' % (res['cut_precision'], res['cut_recall'])) if truth is not None else '')
for d in res['fields']: print(f"  slot {d['slot']}: distinct {d['distinct']} n95 {d['n95']} empty {d['empty']:.2f} | " + ' '.join(f"{x}:{100 * p:.0f}" for x, p in d['top'][:16]))
