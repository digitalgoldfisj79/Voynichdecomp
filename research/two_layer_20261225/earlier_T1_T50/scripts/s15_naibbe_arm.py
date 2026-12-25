"""Specificity arm: Greshko Naibbe ciphertext, size-matched exactly as s14. Usage: python3 -I s15_naibbe_arm.py OUTPKL"""
import sys, os, random, pickle, importlib.util, collections
import numpy as np
OUT = sys.argv[1]; sys.argv = [sys.argv[0], 'phase1', '/dev/null']
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location('s', 'scripts/s12_bundle_shape.py'); s = importlib.util.module_from_spec(spec); spec.loader.exec_module(s)
N = s.NPAIRS
def score(toks, rng):
    allp = s.oe_pairs_from_words(toks)
    blocks = [allp[i:i + N] for i in range(0, len(allp) - N + 1, N)]
    if len(blocks) == 1 and len(allp) > N: blocks.append(allp[-N:])
    return float(np.mean([s.features(b, rng)['XMI'] for b in blocks])) if blocks else None
D = 'ext2/voynich-units/data/controls/naibbe/'
rd = lambda p: [w for l in open(p) for w in l.split() if w.isalpha()]
texts = {'NAIBBE nathist': rd(D + 'greshko_nathist_output_ciphertext.txt'), 'NAIBBE caesar': rd(D + 'naibbe_caesar_ciphertext_lines.txt')}
SIZES = {'herbal B': 3161, 'pharma': 3873, 'herbal A': 7178, 'herbal pooled': 10382}
rng = random.Random(20261290); res = collections.defaultdict(dict)
for tname, toks in texts.items():
    for sname, n in SIZES.items():
        res[sname][tname] = [score(toks[st:st + n], rng) for st in (rng.randrange(0, len(toks) - n + 1) for _ in range(8))]
    print(tname, len(toks), {k: [None if x is None else round(x, 3) for x in res[k][tname]] for k in SIZES}, flush=True)
pickle.dump(dict(res), open(OUT, 'wb'))
