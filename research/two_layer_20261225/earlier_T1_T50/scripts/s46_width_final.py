"""T5-A candidate frozen instrument on KNOWN ANSWERS: what is left of the same-line statistics once every line keeps its own width.
For each text:  N0 = piece null (the T4 reading)   N3 = piece null with exact vord length added (hard limit, no sampler)
RESIDUAL = WIDTH dealer at strength 0.125, 240 independent annealed deals (primary) and 240 deals from chains started at the text (check).
Two statistics (same-line Q on all pairs and on form-unrelated pairs); largest residual z and its family-wise p; reading by H.reading.
Usage: python3 -I s46_width_final.py dev|heldout OUTJSONL"""
import sys, json, importlib.util
import numpy as np
MODE, OUT = sys.argv[1], sys.argv[2]; sys.argv = [sys.argv[0], MODE, '/dev/null']
spec = importlib.util.spec_from_file_location('D', 'scripts/s45_width_dev.py'); D = importlib.util.module_from_spec(spec); spec.loader.exec_module(D)
H = D.H; BW = 0.125
def final(cls, name, pages, seed, mode=MODE, lenfn=len, n0=600, nsamp=240):
    rng = np.random.default_rng(seed); P = H.Prep(pages, nextline=False, lenfn=lenfn); N0 = P.null(rng, n0); P3 = H.Prep(pages, nextline=False, tclass=lenfn); N3 = P3.null(rng, n0)
    a = P.width_anneal(BW, rng, nsamp=nsamp); c = P.width_null(BW, rng, nsamp=nsamp, chains=6, burn=300, thin=30); za, ma, pa = H.family(a['real'], a['G']); zc, mc, pc = H.family(c['real'], c['G'])
    r = dict(cls=cls, name=name, mode=mode, tokens=P.n, types=P.T, lines=len(P.lines), movable=round(P.movable, 3), real=N0['real'].tolist(), N0_mean=np.round(N0['mean'], 1).tolist(), N0_sd=np.round(N0['sd'], 2).tolist(),
             N0_z=np.round(N0['z'], 2).tolist(), N0_p=np.round(N0['p'], 4).tolist(), N3_z=np.round(N3['z'], 2).tolist(), N3_movable=round(P3.movable, 3),
             W_mean=np.round(a['mean'], 1).tolist(), W_sd=np.round(a['sd'], 2).tolist(), W_z=np.round(za, 2).tolist(), W_maxz=round(ma, 2), W_fwp=round(pa, 4), W_rms=round(a['rms_dev'], 2), W_moved=round(a['moved'], 3),
             C_z=np.round(zc, 2).tolist(), C_maxz=round(mc, 2), C_fwp=round(pc, 4), C_rms=round(c['rms_dev'], 2), reading=H.reading(ma, pa), bw=BW, nsamp=nsamp)
    print(f"{cls:5s} {name[:64]:64s} tok {P.n:5d} | N0 z{N0['z'][0]:+5.1f}{N0['z'][1]:+5.1f} | N3 z{N3['z'][0]:+5.1f}{N3['z'][1]:+5.1f} | WIDTH left z{za[0]:+5.1f}{za[1]:+5.1f} fw p {pa:.4f} rms {a['rms_dev']:.1f} | chains z{zc[0]:+5.1f}{zc[1]:+5.1f} | {r['reading']}", flush=True)
    return r
if __name__ == '__main__':
    with open(OUT, 'w') as fh:
        for k, (cls, name, pages) in enumerate(D.texts()): fh.write(json.dumps(final(cls, name, pages, (20264810 if MODE == 'dev' else 20264910) + k)) + '\n'); fh.flush()
