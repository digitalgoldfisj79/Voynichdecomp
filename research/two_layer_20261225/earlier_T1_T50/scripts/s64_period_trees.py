"""T8-G: the consensus procedure (frozen T7 tool, 20 random page halves, 80% rule) on real period texts in their own spelling.
Texts and cuts as in s60_yardstick.py (head loaded unchanged); units = characters.   Usage: python3 -I s64_period_trees.py NAME OUTJSONL    NAME in F001 F120 F116 macer"""
import sys, json, random, collections, os
NAME, OUT = sys.argv[1], sys.argv[2]
src = open('scripts/s60_yardstick.py').read().split("\nTEXTS = ")[0]; sys.argv = ['s60', '/dev/null']; ny = {'__name__': 'Y'}; exec(compile(src, 's60_head', 'exec'), ny); ref, macer, cl = ny['ref'], ny['macer'], ny['cl']
src = open('scripts/s53_tree.py').read().split("\nif __name__ == '__main__':\n")[0]; sys.argv = ['s53', 'vms', '/dev/null', '0.05']; ns = {'__name__': 'T'}; exec(compile(src, 's53_head', 'exec'), ns); grow, cuts_of, leaves = ns['grow'], ns['cuts_of'], ns['leaves']
pages = macer() if NAME == 'macer' else ref(NAME); units = [[cl(w) for ln in p for w in ln] for p in pages]; toks = [w for p in units for w in p]; types = sorted(set(toks)); TF = f'work/s64_trees_{NAME}.jsonl'; NT = 20
rows = [json.loads(l) for l in open(TF)] if os.path.exists(TF) else []; done = {r['k'] for r in rows}
with open(TF, 'a') as fh:
    for k in range(NT):
        if k in done: continue
        idx = list(range(len(units))); random.Random(20268000 + k).shuffle(idx); h = len(idx) // 2; log = []
        tr = collections.Counter(w for i in idx[:h] for w in units[i]); te = collections.Counter(w for i in idx[h:] for w in units[i]); T = grow(tr, te, 0.05, seed=20268100 + k, log=log)
        r = dict(what=NAME, k=k, leaves=len(leaves(T)), nodes=[(x['path'], x['score'], x['kept']) for x in log], cuts={'\t'.join(w): sorted(cuts_of(T, w)) for w in types}); fh.write(json.dumps(r, ensure_ascii=False) + '\n'); fh.flush(); rows.append(r)
N = len(rows); cnt = collections.Counter(toks); n = len(toks); fq = {w: collections.Counter() for w in cnt}
for r in rows:
    for k, c in r['cuts'].items():
        w = tuple(k.split('\t'))
        if w in fq:
            for i in c: fq[w][i] += 1
cons = {w: sorted(i for i, c in fq[w].items() if c >= 0.8 * N) for w in cnt}; und = {w: [i for i, c in fq[w].items() if 0.2 * N < c < 0.8 * N] for w in cnt}; pos = sum(c * (len(w) - 1) for w, c in cnt.items()); keep = collections.Counter(); seen = collections.Counter()
for r in rows:
    for path, score, kept in r['nodes']: seen[path] += 1; keep[path] += bool(kept)
top = [(''.join(w), '|'.join(''.join(w[a:b]) for a, b in zip([0] + cons[w], cons[w] + [len(w)])), c) for w, c in cnt.most_common(400) if cons[w]][:14]
res = dict(name=NAME, trees=N, tokens=n, types=len(cnt), pages=len(units), leaves=dict(sorted(collections.Counter(r['leaves'] for r in rows).items())), decided_share=round(sum(c for w, c in cnt.items() if not und[w]) / n, 3), positions_decided=round(1 - sum(c * len(und[w]) for w, c in cnt.items()) / max(pos, 1), 3),
           consensus_cuts_per_vord=round(sum(c * len(cons[w]) for w, c in cnt.items()) / n, 2), mean_cuts_per_vord_per_tree=round(sum(cnt[tuple(k.split('\t'))] * len(c) for r in rows for k, c in r['cuts'].items() if tuple(k.split('\t')) in cnt) / (n * N), 2),
           node_kept={p: f'{keep[p]}/{N}' for p in sorted(seen)}, root_score=round(sum(s for r in rows for p, s, kp in r['nodes'] if p == 'root') / N, 3), examples=top)
open(OUT, 'a').write(json.dumps(res, ensure_ascii=False) + '\n'); print(json.dumps(res, ensure_ascii=False), flush=True)
