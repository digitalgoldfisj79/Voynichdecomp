"""T8-E: does the ending-block split of herbal A follow the page half or the fit's random starting point?
Same 20 halves as s55 (split seed 20268000+k); two further starting points (fit seeds 20268300+k, 20268500+k).
Usage: python3 -I s61_seedcheck.py OUTJSONL"""
import sys, json, random, collections
OUT = sys.argv[1]
src = open('scripts/s53_tree.py').read().split("\nif __name__ == '__main__':\n")[0]
sys.argv = [sys.argv[0], 'vms', '/dev/null', '0.05']; ns = {'__name__': 'T'}; exec(compile(src, 's53_head', 'exec'), ns); L, U, grow, cuts_of, leaves = (ns[k] for k in ('L', 'U', 'grow', 'cuts_of', 'leaves'))
units = [[U(w) for ln in p for w in ln if not w.startswith('?')] for p in L.vms_pages(L.sections()['herbal A'])]; types = sorted(set(w for p in units for w in p))
with open(OUT, 'a') as fh:
    for base in (20268300, 20268500):
        for k in range(20):
            idx = list(range(len(units))); random.Random(20268000 + k).shuffle(idx); h = len(idx) // 2; log = []
            tr = collections.Counter(w for i in idx[:h] for w in units[i]); te = collections.Counter(w for i in idx[h:] for w in units[i]); T = grow(tr, te, 0.05, seed=base + k, log=log)
            fh.write(json.dumps(dict(k=k, base=base, leaves=len(leaves(T)), nodes=[(x['path'], x['score'], x['kept'], x['both']) for x in log], cuts={' '.join(w): sorted(cuts_of(T, w)) for w in types})) + '\n'); fh.flush()
