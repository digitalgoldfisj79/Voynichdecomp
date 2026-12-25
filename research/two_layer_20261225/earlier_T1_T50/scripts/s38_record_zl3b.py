"""T4 second bounding step: record statistics on the full ZL3b, with the frozen strata and with paragraph-first lines ('<%>') added.
Usage: python3 -I s38_record_zl3b.py OUTJSONL"""
import sys, re, json, importlib.util, collections
from pathlib import Path
OUT = sys.argv[1]; sys.argv = [sys.argv[0], '/dev/null']
spec = importlib.util.spec_from_file_location('B', 'scripts/s37_record_bound.py'); B = importlib.util.module_from_spec(spec); spec.loader.exec_module(B)
L = B.L
sys.path.insert(0, 'ext2/voynich-units/analysis'); import reproduce_selfcitation_control as R
b = Path('ext2/voynich-units/voynich_decipherment_repro_bundle'); pc = R.load_package(b)[1]
pages = collections.OrderedDict(); k = 0
for raw in (b / 'voynich_calibration_sources' / 'ZL3b.txt').read_text(encoding='utf-8', errors='replace').splitlines():
    m = pc.LOCUS_RE.match(raw)
    if not m or m.group(4) != 'P': continue
    line = []
    for w in pc.clean_tokens(m.group(5)):
        if re.fullmatch(r'[a-z]+', w): line.append(w)
        else: k += 1; line.append(f'?{k}?')
    if line: pages.setdefault(m.group(1), []).append((line, 0 if m.group(5).lstrip().startswith('<%>') else 1))
with open(OUT, 'w') as fh:
    for i, (name, pred) in enumerate(L.sections().items()):
        P = [ls for f, ls in pages.items() if re.match(r'f\d+', f) and pred(f)]
        for tag, PT in (('frozen strata', [[(ln, 1) for ln, ty in p] for p in P]), ('paragraph-first lines kept apart', P)):
            r = B.measure_x(PT, seed=20264000 + i); r.update(name=name, variant=tag, para_first=sum(ty == 0 for p in P for _, ty in p), lines=sum(len(p) for p in P)); fh.write(json.dumps(r) + '\n'); fh.flush()
            print(f"{name:9s} [{tag:32s}] tok {r['tokens']} lines {r['lines']} para-first {r['para_first']} mov {r['movable']:.2f} | z " + ' '.join(f"{x:+.1f}" for x in r['z']) + f" | max z{r['maxz']:+.1f} {' / '.join(r['best'])} fw p {r['fw_p']:.4f}", flush=True)
