"""T4 third bounding step: record statistics with the line's third of the page (top / middle / bottom) added to the shuffle strata.
Usage: python3 -I s39_record_thirds.py OUTJSONL"""
import sys, re, json, importlib.util, collections
from pathlib import Path
OUT = sys.argv[1]; sys.argv = [sys.argv[0], '/dev/null']
spec = importlib.util.spec_from_file_location('B', 'scripts/s37_record_bound.py'); B = importlib.util.module_from_spec(spec); spec.loader.exec_module(B)
L = B.L
def thirds(pages): return [[(ln, min(2, 3 * i // max(len(p), 1))) for i, ln in enumerate(p)] for p in pages]
def zl3b_pages():
    sys.path.insert(0, 'ext2/voynich-units/analysis'); import reproduce_selfcitation_control as R
    b = Path('ext2/voynich-units/voynich_decipherment_repro_bundle'); pc = R.load_package(b)[1]; pages = collections.OrderedDict(); k = 0
    for raw in (b / 'voynich_calibration_sources' / 'ZL3b.txt').read_text(encoding='utf-8', errors='replace').splitlines():
        m = pc.LOCUS_RE.match(raw)
        if not m or m.group(4) != 'P': continue
        line = []
        for w in pc.clean_tokens(m.group(5)):
            if re.fullmatch(r'[a-z]+', w): line.append(w)
            else: k += 1; line.append(f'?{k}?')
        if line: pages.setdefault(m.group(1), []).append(line)
    return pages
with open(OUT, 'w') as fh:
    jobs = [('slim', name, L.vms_pages(pred)) for name, pred in L.sections().items()]
    Z = zl3b_pages(); jobs.append(('ZL3b', 'bathing', [ls for f, ls in Z.items() if re.match(r'f\d+', f) and L.sections()['bathing'](f)]))
    for i, (base, name, P) in enumerate(jobs):
        r = B.measure_x(thirds(P), seed=20264100 + i); r.update(name=name, base=base, variant='thirds of the page kept apart'); fh.write(json.dumps(r) + '\n'); fh.flush()
        print(f"{base:5s} {name:9s} tok {r['tokens']} mov {r['movable']:.2f} | z " + ' '.join(f"{x:+.1f}" for x in r['z']) + f" | max z{r['maxz']:+.1f} {' / '.join(r['best'])} fw p {r['fw_p']:.4f}", flush=True)
