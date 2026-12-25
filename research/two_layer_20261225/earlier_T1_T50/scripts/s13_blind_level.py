"""Blind level tests (registered in RESULTS_running.md before running): T1 pharmaceutical pages; T2 herbal Currier A vs Currier B.
XMI at n=1,500 opening/ending pairs, split learned on each target's own text, non-overlapping contiguous blocks from the start
(if only one full block, the last 1,500 pairs are added as a second, overlapping, descriptive block).
Usage: python3 -I s13_blind_level.py OUTPKL"""
import sys, os, re, json, random, pickle, importlib.util
import numpy as np
sys.argv, OUT = [sys.argv[0], 'phase1', '/dev/null'], sys.argv[1]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location('s', 'scripts/s12_bundle_shape.py'); s = importlib.util.module_from_spec(spec); spec.loader.exec_module(s)
N = s.NPAIRS
d = json.load(open('ext/Voynichdecomp/voynich_transcriptions_slim.json')); sm = json.load(open('work/vms_folio_section.json'))
lang = json.load(open('work/zl3b_folio_lang.json'))
fnum = lambda f: int(re.match(r'f(\d+)', f).group(1))
byn = {}
for f, sec in sm.items(): byn.setdefault(fnum(f), sec)
herb = lambda f: (1 <= fnum(f) <= 57 and f != 'f57v') or fnum(f) in (65, 66)
def tokens(pred):
    out = []
    for f, L in d['pages'].items():
        if not pred(f): continue
        for r in L.values():
            out += [w for w in re.split(r'[ .]+', r.get('t', {}).get('ZLZB', '') or '') if w and re.fullmatch(r'[a-z]+', w)]
    return out
targets = {
    'T1 pharmaceutical (all)': tokens(lambda f: (sm.get(f) or byn.get(fnum(f))) == 'Pharmaceutical'),
    'T2 herbal Currier A': tokens(lambda f: herb(f) and lang.get(f, ['?'])[0] == 'A'),
    'T2 herbal Currier B': tokens(lambda f: herb(f) and lang.get(f, ['?'])[0] == 'B'),
}
rng = random.Random(20261270); res = {}
for name, toks in targets.items():
    allp = s.oe_pairs_from_words(toks)
    blocks = [allp[i:i + N] for i in range(0, len(allp) - N + 1, N)]
    extra = len(blocks) == 1 and len(allp) > N
    if extra: blocks.append(allp[-N:])
    X = [s.features(b, rng)['XMI'] for b in blocks]
    res[name] = dict(tokens=len(toks), pairs=len(allp), XMI=X, overlapping_second=extra)
    print(f'{name:28s} tokens {len(toks):5d} pairs {len(allp):5d} blocks {len(X)}{" (2nd overlapping)" if extra else ""}  XMI per block {[round(x, 3) for x in X]}  mean {np.mean(X):.3f}', flush=True)
pickle.dump(res, open(OUT, 'wb'))
