"""T8-C2: decided share of the consensus procedure on known answers (positives: designed field codes; negatives: generator, Naibbe).
Same frozen tool (head of s53_tree.py), same seeds as s55 (20268000+k for the split, 20268100+k for the fit), 20 random halves, 80% rule.
Resumable: trees are appended to work/s59_trees_NAME.jsonl; the summary is appended to OUTJSONL.
Usage: python3 -I s59_bound.py NAME OUTJSONL        NAME in C1_0 C1_60 C1_100 C2_60 gen1 gen6 naibbe vmscheck"""
import sys, json, random, collections, re, os
NAME, OUT = sys.argv[1], sys.argv[2]
src = open('scripts/s53_tree.py').read().split("\nif __name__ == '__main__':\n")[0]
sys.argv = [sys.argv[0], 'vms', '/dev/null', '0.05']; ns = {'__name__': 'T'}; exec(compile(src, 's53_head', 'exec'), ns); L, U, grow, cuts_of, leaves, bundle_lang = (ns[k] for k in ('L', 'U', 'grow', 'cuts_of', 'leaves', 'bundle_lang'))
truth = None; NT = 20
if NAME == 'vmscheck': units = [[U(w) for ln in p for w in ln if not w.startswith('?')] for p in L.vms_pages(L.sections()['herbal A'])]
elif NAME.startswith('C'): toks, truth, sizes = bundle_lang({'C1': 20267301, 'C2': 20267401}[NAME[:2]], 7000, int(NAME[3:]) / 100); units = [toks[i:i + 80] for i in range(0, len(toks), 80)]
elif NAME.startswith('gen'): pg, bad = L.ts_pages(f'work/timm_herbal/herbal_selfcite_seed{NAME[3:]}.txt', True); units = [[U(w) for ln in p for w in ln if not w.startswith('?')] for p in pg]
elif NAME == 'naibbe': nb = [U(w) for l in open('ext2/voynich-units/data/controls/naibbe/naibbe_caesar_ciphertext_lines.txt') for w in l.split() if re.fullmatch(r'[a-z]+', w)][:7000]; units = [nb[i:i + 80] for i in range(0, len(nb), 80)]
else: raise SystemExit('unknown name')
toks = [w for p in units for w in p]; types = sorted(set(toks)); TF = f'work/s59_trees_{NAME}.jsonl'
if NAME == 'vmscheck': rows = [json.loads(l) for f in ('work/s55_vms_a.jsonl', 'work/s55_vms_b.jsonl') for l in open(f)]
else:
    rows = [json.loads(l) for l in open(TF)] if os.path.exists(TF) else []; done = {r['k'] for r in rows}
    with open(TF, 'a') as fh:
        for k in range(NT):
            if k in done: continue
            idx = list(range(len(units))); random.Random(20268000 + k).shuffle(idx); h = len(idx) // 2; log = []
            tr = collections.Counter(w for i in idx[:h] for w in units[i]); te = collections.Counter(w for i in idx[h:] for w in units[i]); T = grow(tr, te, 0.05, seed=20268100 + k, log=log)
            r = dict(what=NAME, k=k, leaves=len(leaves(T)), nodes=[(x['path'], x['score'], x['kept']) for x in log], cuts={' '.join(w): sorted(cuts_of(T, w)) for w in types}); fh.write(json.dumps(r) + '\n'); fh.flush(); rows.append(r)
N = len(rows); cnt = collections.Counter(toks); n = len(toks); fq = {w: collections.Counter() for w in cnt}
for r in rows:
    for k, c in r['cuts'].items():
        w = tuple(k.split())
        if w in fq:
            for i in c: fq[w][i] += 1
cons = {w: sorted(i for i, c in fq[w].items() if c >= 0.8 * N) for w in cnt}; und = {w: [i for i, c in fq[w].items() if 0.2 * N < c < 0.8 * N] for w in cnt}
pos = sum(c * (len(w) - 1) for w, c in cnt.items()); keep = collections.Counter(); seen = collections.Counter()
for r in rows:
    for path, score, kept in r['nodes']: seen[path] += 1; keep[path] += bool(kept)
res = dict(name=NAME, trees=N, tokens=n, types=len(cnt), pages=len(units), leaves=dict(sorted(collections.Counter(r['leaves'] for r in rows).items())), decided_share=round(sum(c for w, c in cnt.items() if not und[w]) / n, 3),
           positions_decided=round(1 - sum(c * len(und[w]) for w, c in cnt.items()) / max(pos, 1), 3), consensus_cuts_per_vord=round(sum(c * len(cons[w]) for w, c in cnt.items()) / n, 2),
           mean_cuts_per_vord_per_tree=round(sum(cnt[tuple(k.split())] * len(c) for r in rows for k, c in r['cuts'].items() if tuple(k.split()) in cnt) / (n * N), 2), node_kept={p: f'{keep[p]}/{N}' for p in sorted(seen)}, root_score=round(sum(s for r in rows for p, s, kp in r['nodes'] if p == 'root') / N, 3))
if truth is not None:
    hit = pred = true = 0
    for w, t in zip(toks, truth): c = set(cons[w]); hit += len(c & t); pred += len(c); true += len(t)
    res.update(cut_precision=round(hit / max(pred, 1), 3), cut_recall=round(hit / max(true, 1), 3))
open(OUT, 'a').write(json.dumps(res) + '\n'); print(json.dumps(res), flush=True)
