"""Herbal-tuned Timm-Schinner streams with the Rozanova-Temerev port (their code, unchanged; Ed approved running it 2026-12-21).
Template = ZL3b paragraph lines of the HERBAL folios only (f1-f57 except f57v, f65, f66); targets = herbal mean token length, types,
hapax share; grid and loss exactly as their calibrate(); then generate SEEDS streams with the best parameters.
Usage: python3 -I timm_herbal.py REPO OUTDIR NSEEDS"""
import sys, re, json, random
from pathlib import Path
repo = Path(sys.argv[1]).resolve(); outdir = Path(sys.argv[2]).resolve(); nseeds = int(sys.argv[3])
outdir.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(repo / 'analysis'))
import reproduce_selfcitation_control as R
bundle = repo / 'voynich_decipherment_repro_bundle'
unit_probe, plant_crib, headlines, scale_transition, unit_scale = R.load_package(bundle)
def herbal(page):
    m = re.match(r'f(\d+)([rv])', page)
    if not m: return False
    n = int(m.group(1))
    return (1 <= n <= 57 and page != 'f57v') or n in (65, 66)
template = [row for row in R.voynich_template(bundle, plant_crib.LOCUS_RE, plant_crib.clean_tokens) if herbal(row[0])]
lines = []
for raw in (bundle / 'voynich_calibration_sources' / 'ZL3b.txt').read_text(encoding='utf-8', errors='replace').splitlines():
    m = plant_crib.LOCUS_RE.match(raw)
    if not m or m.group(4) != 'P' or not herbal(m.group(1)): continue
    toks = plant_crib.clean_tokens(m.group(5))
    if toks: lines.append(toks)
target_n = sum(map(len, lines)); prof = R.stream_profile(lines)
targets = {k: prof[k] for k in ('mean_token_length', 'types', 'hapax_share')}
print('HERBAL template rows', len(template), 'tokens', target_n, 'targets', {k: round(v, 3) for k, v in targets.items()}, flush=True)
tmpl = R.extend_template(template, target_n + 500)
grid = [(p, w) for p in (0.0, 0.05, 0.10, 0.20) for w in ((30, 50, 20), (15, 45, 40), (0, 20, 80), (0, 0, 100))]
cal = R.calibrate(tmpl, target_n, targets, grid, [1, 2, 3], 2)
best = cal['best']; print('BEST', best['p_copy'], best['replace_weights'], 'loss', round(best['loss'], 3), flush=True)
for s in range(1, nseeds + 1):
    L = R.truncate_tokens(R.SelfCitation(seed=100 + s, p_copy=best['p_copy'], replace_weights=tuple(best['replace_weights'])).generate(tmpl), target_n)
    (outdir / f'herbal_selfcite_seed{s}.txt').write_text('\n'.join(' '.join(l) for l in L) + '\n')
json.dump(dict(targets=targets, target_n=target_n, best={k: best[k] for k in ('p_copy', 'replace_weights', 'loss', 'mean')},
               grid=[{k: r[k] for k in ('p_copy', 'replace_weights', 'loss', 'mean')} for r in cal['grid']]), open(outdir / 'calibration.json', 'w'), indent=1)
print('wrote', nseeds, 'streams to', outdir)
