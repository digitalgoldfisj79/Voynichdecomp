"""T7 bounding: root GLUE of the two-way split (no keep-or-stop step) for generator seeds 2-5, to put a spread on the comparison
with herbal A.   Usage: python3 -I s54_root_spread.py OUTJSONL"""
import sys, json, math, collections
OUT = sys.argv[1]; src = open('scripts/s53_tree.py').read().split("\nif __name__ == '__main__':\n")[0]
sys.argv = [sys.argv[0], 'vms', '/dev/null', '0.05']; ns = {'__name__': 'T'}; exec(compile(src, 's53_head', 'exec'), ns); U, split, fit_node, Split = ns['U'], ns['split'], ns['fit_node'], ns['Split']
with open(OUT, 'w') as fh:
    for s in (2, 3, 4, 5):
        ts = [U(w) for l in open(f'work/timm_herbal/herbal_selfcite_seed{s}.txt') for w in l.split()][:7000]; tr, te, _ = split(ts); a, b = collections.Counter(tr), collections.Counter(te); CL, CR = fit_node(a, seed=20267800 + s); m = Split(CL, CR, a)
        seen = [w for w in b if w in a]; g = sum(b[w] * (math.log2(m.whole(w)) - math.log2(m.prob(w))) for w in seen) / sum(b[w] for w in seen); fh.write(json.dumps(dict(name=f'self-citation generator s{s}', root_glue=round(g, 3))) + '\n'); print(f'generator s{s} root GLUE {g:+.3f}', flush=True)
