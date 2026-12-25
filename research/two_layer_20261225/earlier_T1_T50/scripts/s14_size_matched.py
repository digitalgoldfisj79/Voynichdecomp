"""Size-matched bound for the XMI level (registered in RESULTS_running.md before running).
Every comparison text is cut to each target's token count (random contiguous chunk), learns its own 32-merge split on that chunk,
and is scored with the s13 block rule (non-overlapping 1,500-pair blocks from the start; if exactly one fits, add the last 1,500 as overlapping).
Usage: python3 -I s14_size_matched.py OUTPKL"""
import sys, os, re, json, random, pickle, importlib.util, collections
import numpy as np
OUT = sys.argv[1]; sys.argv = [sys.argv[0], 'phase1', '/dev/null']
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location('s', 'scripts/s12_bundle_shape.py'); s = importlib.util.module_from_spec(spec); spec.loader.exec_module(s)
N = s.NPAIRS
def score(toks, rng):
    allp = s.oe_pairs_from_words(toks)
    blocks = [allp[i:i + N] for i in range(0, len(allp) - N + 1, N)]
    if len(blocks) == 1 and len(allp) > N: blocks.append(allp[-N:])
    if not blocks: return None
    return float(np.mean([s.features(b, rng)['XMI'] for b in blocks]))
rd = lambda p: [w for l in open(p) for w in l.split()]
texts = {}
for k in range(1, 11): texts[f'TIMM-herbal seed{k}'] = rd(f'work/timm_herbal/herbal_selfcite_seed{k}.txt')
for k in (1, 2, 3): texts[f'TIMM-whole seed{k}'] = rd(f'ext2/voynich-units/data/controls/selfcitation/selfcite_seed{k}.txt')
texts['WORDS Gart'] = pickle.load(open('work/german_tokens.pkl', 'rb'))['gart']
texts['WORDS Latin herbal'] = pickle.load(open('work/latin_expanded.pkl', 'rb'))
texts['WORDS Silvatico+Simon'] = s.hist_words('silvatico') + s.hist_words('simon')
SIZES = {'herbal B': 3161, 'pharma': 3873, 'herbal A': 7178, 'herbal pooled': 10382}
CHUNKS = {'TIMM-herbal': 1, 'TIMM-whole': 3, 'WORDS': 8}
rng = random.Random(20261280); res = collections.defaultdict(dict)
for tname, toks in texts.items():
    reps = CHUNKS[tname.split()[0]]
    for sname, n in SIZES.items():
        if len(toks) < n:
            # deviation logged: herbal-tuned streams are 10,042 tokens, 3% short of the pooled-herbal 10,382; use the whole stream
            if tname.startswith('TIMM-herbal') and len(toks) >= 0.95 * n: n = len(toks)
            else: res[sname][tname] = None; continue
        vals = []
        for _ in range(reps):
            st = rng.randrange(0, len(toks) - n + 1); vals.append(score(toks[st:st + n], rng))
        res[sname][tname] = vals
    print(tname, len(toks), {k: (None if v is None else [None if x is None else round(x, 3) for x in v]) for k, v in ((k, res[k][tname]) for k in SIZES)}, flush=True)
pickle.dump(dict(res), open(OUT, 'wb'))
