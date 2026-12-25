"""Bounding run of the frozen pair instrument (s26) on the full ZL3b release, parsed with the Rozanova-Temerev line parser.
Usage: python3 -I s32_zl3b_check.py OUTJSONL"""
import sys, re, json, importlib.util, collections
from pathlib import Path
OUT = sys.argv[1]; sys.argv = [sys.argv[0], 'none', '/dev/null', '2000']
spec = importlib.util.spec_from_file_location('L', 'scripts/s26_order_ladder.py'); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
sys.path.insert(0, 'ext2/voynich-units/analysis'); import reproduce_selfcitation_control as R
b = Path('ext2/voynich-units/voynich_decipherment_repro_bundle'); pk = R.load_package(b); pc = pk[1]
pages = collections.OrderedDict(); k = 0
for raw in (b / 'voynich_calibration_sources' / 'ZL3b.txt').read_text(encoding='utf-8', errors='replace').splitlines():
    m = pc.LOCUS_RE.match(raw)
    if not m or m.group(4) != 'P': continue
    toks = pc.clean_tokens(m.group(5)); line = []
    for w in toks:
        if re.fullmatch(r'[a-z]+', w): line.append(w)
        else: k += 1; line.append(f'?{k}?')
    if line: pages.setdefault(m.group(1), []).append(line)
secs = L.sections()
with open(OUT, 'w') as fh:
    for i, (name, pred) in enumerate(secs.items()):
        P = [ls for f, ls in pages.items() if re.match(r'f\d+', f) and pred(f)]   # the Rosettes sheet has a non-numeric page id
        r = L.measure(P, ndraw=2000, seed=20262700 + i); r.update(cls='ZL3b', name=name, stats=[list(s) for s in L.STATS])
        fh.write(json.dumps(r) + '\n'); print(L.show('ZL3b', name, r)[:300], '| pages', len(P), 'placeholders', sum(w.startswith('?') for p in P for l in p for w in l), flush=True)
