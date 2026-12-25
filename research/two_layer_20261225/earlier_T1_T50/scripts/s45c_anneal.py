"""T5-A Phase 1 diagnostic 2 (known answers only): WIDTH dealer run two ways at several strengths - chains from the text itself, and
independent annealed deals from a random start.  Agreement of the two = the dealer's answer does not depend on how it is run.
Usage: python3 -I s45c_anneal.py OUTJSONL"""
import sys, json, time, importlib.util
import numpy as np
OUT = sys.argv[1]; sys.argv = [sys.argv[0], 'dev', '/dev/null']
spec = importlib.util.spec_from_file_location('D', 'scripts/s45_width_dev.py'); D = importlib.util.module_from_spec(spec); spec.loader.exec_module(D)
H = D.H; T = {name: pages for cls, name, pages in D.texts()}
with open(OUT, 'w') as fh:
    for name in ('register, graded code (own lines)', 'generator bathing-tuned s1, lines filled to width', 'Gart prose in code, lines filled to width', 'width-filled generator s1 with register planted on 100% of pages'):
        P = H.Prep(T[name], nextline=False); rng = np.random.default_rng(20264660); real = np.array(P.q(P.tok))
        for bw in (0.0625, 0.125, 0.25):
            for tag, f in (('chains from the text', lambda: P.width_null(bw, rng, nsamp=120, chains=6, burn=300, thin=30)), ('annealed from random deals', lambda: P.width_anneal(bw, rng, nsamp=120))):
                t0 = time.time(); w = f(); r = dict(name=name, bw=bw, run=tag, mean=np.round(w['mean'], 1).tolist(), sd=np.round(w['sd'], 1).tolist(), z=np.round(w['resid_z'], 2).tolist(), rms=round(w['rms_dev'], 2), moved=round(w['moved'], 3))
                fh.write(json.dumps(r) + '\n'); fh.flush(); print(f"{name[:44]:44s} b{bw:<6} {tag:26s} mean Q {w['mean'][0]:9.1f} {w['mean'][1]:9.1f} sd {w['sd'][0]:6.1f} {w['sd'][1]:6.1f} | z{w['resid_z'][0]:+5.1f}{w['resid_z'][1]:+5.1f} rms {w['rms_dev']:.2f} moved {w['moved']:.3f} ({time.time() - t0:.0f}s)", flush=True)
