"""T8 stage 1: the frozen T7 tool on random page halves; saves every vord type's cuts per tree.
Usage: python3 -I s55_trees.py vms|known K0 K1 OUTJSONL"""
import sys, json, random, collections
WHAT, K0, K1, OUT = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
src = open('scripts/s53_tree.py').read().split("\nif __name__ == '__main__':\n")[0]
sys.argv = [sys.argv[0], 'vms', '/dev/null', '0.05']; ns = {'__name__': 'T'}; exec(compile(src, 's53_head', 'exec'), ns); L, U, grow, cuts_of, leaves, bundle_lang = (ns[k] for k in ('L', 'U', 'grow', 'cuts_of', 'leaves', 'bundle_lang'))
if WHAT == 'vms': units = [[U(w) for ln in p for w in ln if not w.startswith('?')] for p in L.vms_pages(L.sections()['herbal A'])]
else: toks, cuts, sizes = bundle_lang(20267301, 7000, 0.6); units = [toks[i:i + 80] for i in range(0, len(toks), 80)]
types = sorted(set(w for p in units for w in p))
with open(OUT, 'a') as fh:
    for k in range(K0, K1):
        idx = list(range(len(units))); random.Random(20268000 + k).shuffle(idx); h = len(idx) // 2; log = []
        tr = collections.Counter(w for i in idx[:h] for w in units[i]); te = collections.Counter(w for i in idx[h:] for w in units[i]); T = grow(tr, te, 0.05, seed=20268100 + k, log=log)
        fh.write(json.dumps(dict(what=WHAT, k=k, leaves=len(leaves(T)), nodes=[(x['path'], x['score'], x['kept']) for x in log], cuts={' '.join(w): sorted(cuts_of(T, w)) for w in types})) + '\n'); fh.flush(); print(WHAT, k, 'leaves', len(leaves(T)), flush=True)
