"""T-A: Timm-Schinner settings sweep at pharma size (registered in RESULTS_running.md before running).
Usage: python3 -I s17_timm_sweep.py REPO OUTPKL"""
import sys, os, re, json, random, pickle, time, importlib.util
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
repo = Path(sys.argv[1]).resolve(); OUT = sys.argv[2]
sys.path.insert(0, str(repo / 'analysis'))
import reproduce_selfcitation_control as R
bundle = repo / 'voynich_decipherment_repro_bundle'
N_PH = 3873
def herbal(page):
    m = re.match(r'f(\d+)([rv])', page)
    if not m: return False
    n = int(m.group(1)); return (1 <= n <= 57 and page != 'f57v') or n in (65, 66)
def job(a):
    tmpl, target_n, p, w, ar, cs, seed = a
    g = R.SelfCitation(seed=seed, p_copy=p, replace_weights=w, p_add_remove=ar, p_combine_split=cs)
    L = R.truncate_tokens(g.generate(tmpl), target_n); prof = R.stream_profile(L); prof.pop('top_15', None)
    return prof, [t for l in L for t in l]
if __name__ == '__main__':
    unit_probe, plant_crib, headlines, scale_transition, unit_scale = R.load_package(bundle)
    template = [row for row in R.voynich_template(bundle, plant_crib.LOCUS_RE, plant_crib.clean_tokens) if herbal(row[0])]
    cal = json.load(open('work/timm_herbal/calibration.json')); targets, target_n = cal['targets'], cal['target_n']
    tmpl = R.extend_template(template, target_n + 500)
    grid = [(p, w, 20, 30) for p in (0.0, 0.05, 0.10, 0.20) for w in ((30, 50, 20), (15, 45, 40), (0, 20, 80), (0, 0, 100))]
    grid += [(0.0, (0, 0, 100), 40, 30), (0.0, (0, 0, 100), 20, 50), (0.0, (0, 0, 100), 5, 10)]
    jobs = [(tmpl, target_n, p, w, ar, cs, s) for p, w, ar, cs in grid for s in (1, 2, 3)]
    if os.path.exists(OUT + '.streams'): outs = pickle.load(open(OUT + '.streams', 'rb'))['outs']   # atomic: reuse generated streams
    else:
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=2) as pool: outs = list(pool.map(job, jobs))
        print('generated', len(outs), 'streams in', round(time.time() - t0), 's', flush=True)
        pickle.dump(dict(grid=grid, outs=outs), open(OUT + '.streams', 'wb'))
    sys.argv = [sys.argv[0], 'phase1', '/dev/null']
    spec = importlib.util.spec_from_file_location('s', 'scripts/s12_bundle_shape.py'); s = importlib.util.module_from_spec(spec); spec.loader.exec_module(s)
    N = s.NPAIRS; rng = random.Random(20261310)
    def score(toks):
        allp = s.oe_pairs_from_words(toks); b = [allp[i:i + N] for i in range(0, len(allp) - N + 1, N)]
        if len(b) == 1 and len(allp) > N: b.append(allp[-N:])
        return float(np.mean([s.features(x, rng)['XMI'] for x in b])) if b else None
    rows = []
    for gi, (p, w, ar, cs) in enumerate(grid):
        blk = outs[gi * 3:(gi + 1) * 3]
        mean = {k: float(np.mean([b[0][k] for b in blk])) for k in ('mean_token_length', 'types', 'hapax_share')}
        loss = ((mean['mean_token_length'] - targets['mean_token_length']) / 0.25) ** 2 + ((mean['types'] - targets['types']) / 500) ** 2 + ((mean['hapax_share'] - targets['hapax_share']) / 0.03) ** 2
        X = []
        for prof, toks in blk:
            st = rng.randrange(0, len(toks) - N_PH + 1); X.append(score(toks[st:st + N_PH]))
        rows.append(dict(p_copy=p, w=w, add_remove=ar, combine_split=cs, loss=loss, mean=mean, XMI=X))
        print(f'p_copy {p:.2f} w {w} ar/cs {ar}/{cs}  loss {loss:6.2f}  len {mean["mean_token_length"]:.2f} types {mean["types"]:.0f} hapax {mean["hapax_share"]:.3f}  XMI {[None if x is None else round(x, 3) for x in X]} mean {np.mean([x for x in X if x is not None]) if any(x is not None for x in X) else float("nan"):.3f}', flush=True)
    pickle.dump(rows, open(OUT, 'wb'))
