"""T5-A Phase 1 diagnostic (known answers only): is the WIDTH dealer mixed?  Same text, same strength, three ways of running the chains:
short from the text itself (as used), long from the text itself, long from a random deal.  If the three agree the dealer has no memory
of where it started.   Usage: python3 -I s45b_mixing.py OUTJSONL"""
import sys, json, importlib.util
import numpy as np
OUT = sys.argv[1]; sys.argv = [sys.argv[0], 'dev', '/dev/null']
spec = importlib.util.spec_from_file_location('D', 'scripts/s45_width_dev.py'); D = importlib.util.module_from_spec(spec); spec.loader.exec_module(D)
H = D.H; T = {name: pages for cls, name, pages in D.texts()}
with open(OUT, 'w') as fh:
    for name in ('register, graded code (own lines)', 'generator bathing-tuned s1, lines filled to width', 'Gart prose in code, lines filled to width'):
        P = H.Prep(T[name], nextline=False); rng = np.random.default_rng(20264650); real = np.array(P.q(P.tok))
        for bw in (0.25, 1.0):
            for tag, kw in (('short, from the text', dict(burn=150, thin=15)), ('long, from the text', dict(burn=1500, thin=100)), ('long, from a random deal', dict(burn=1500, thin=100, null_start=True))):
                w = P.width_null(bw, rng, nsamp=120, chains=6, **kw); r = dict(name=name, bw=bw, run=tag, mean=np.round(w['mean'], 1).tolist(), sd=np.round(w['sd'], 1).tolist(), z=np.round(w['resid_z'], 2).tolist(), rms=round(w['rms_dev'], 2), moved=round(w['moved'], 3))
                fh.write(json.dumps(r) + '\n'); fh.flush(); print(f"{name[:46]:46s} b{bw} {tag:24s} mean Q {w['mean'][0]:9.1f} {w['mean'][1]:9.1f} sd {w['sd'][0]:6.1f} {w['sd'][1]:6.1f} | real {real[0]:.0f} {real[1]:.0f} | z{w['resid_z'][0]:+5.1f}{w['resid_z'][1]:+5.1f} rms {w['rms_dev']:.2f} moved {w['moved']:.3f}", flush=True)
