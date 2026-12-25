"""Section-tuned Timm-Schinner streams with the Rozanova-Temerev port (their code, unchanged). Same procedure as timm_herbal.py, for a
folio range.  Usage: python3 -I timm_section.py REPO OUTDIR NSEEDS FIRSTFOLIO LASTFOLIO NAME"""
import sys, re, json
from pathlib import Path
repo = Path(sys.argv[1]).resolve(); outdir = Path(sys.argv[2]).resolve(); nseeds = int(sys.argv[3]); lo, hi, name = int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
outdir.mkdir(parents=True, exist_ok=True); sys.path.insert(0, str(repo / 'analysis'))
import reproduce_selfcitation_control as R
bundle = repo / 'voynich_decipherment_repro_bundle'; plant_crib = R.load_package(bundle)[1]
def insec(page):
    m = re.match(r'f(\d+)([rv])', page); return bool(m) and lo <= int(m.group(1)) <= hi
template = [row for row in R.voynich_template(bundle, plant_crib.LOCUS_RE, plant_crib.clean_tokens) if insec(row[0])]; lines = []
for raw in (bundle / 'voynich_calibration_sources' / 'ZL3b.txt').read_text(encoding='utf-8', errors='replace').splitlines():
    m = plant_crib.LOCUS_RE.match(raw)
    if not m or m.group(4) != 'P' or not insec(m.group(1)): continue
    toks = plant_crib.clean_tokens(m.group(5))
    if toks: lines.append(toks)
target_n = sum(map(len, lines)); prof = R.stream_profile(lines); targets = {k: prof[k] for k in ('mean_token_length', 'types', 'hapax_share')}
print(name, 'template rows', len(template), 'tokens', target_n, 'targets', {k: round(v, 3) for k, v in targets.items()}, flush=True)
tmpl = R.extend_template(template, target_n + 500)
grid = [(p, w) for p in (0.0, 0.05, 0.10, 0.20) for w in ((30, 50, 20), (15, 45, 40), (0, 20, 80), (0, 0, 100))]
cal = R.calibrate(tmpl, target_n, targets, grid, [1, 2, 3], 2); best = cal['best']; print('BEST', best['p_copy'], best['replace_weights'], 'loss', round(best['loss'], 3), 'mean', {k: round(v, 3) for k, v in best['mean'].items()}, flush=True)
for s in range(1, nseeds + 1):
    Ls = R.truncate_tokens(R.SelfCitation(seed=100 + s, p_copy=best['p_copy'], replace_weights=tuple(best['replace_weights'])).generate(tmpl), target_n)
    (outdir / f'{name}_selfcite_seed{s}.txt').write_text('\n'.join(' '.join(l) for l in Ls) + '\n')
json.dump(dict(targets=targets, target_n=target_n, rows=[[r[0], r[1]] for r in tmpl], best={k: best[k] for k in ('p_copy', 'replace_weights', 'loss', 'mean')},
               grid=[{k: r[k] for k in ('p_copy', 'replace_weights', 'loss', 'mean')} for r in cal['grid']]), open(outdir / f'{name}_calibration.json', 'w'), indent=1)
print('wrote', nseeds, 'streams to', outdir)
