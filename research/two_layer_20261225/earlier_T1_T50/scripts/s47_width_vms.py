"""T5-A on the Voynich with the frozen WIDTH instrument (final() of s46, unchanged).
  power   : (S) width writer on the bathing pages x6, (D) register planted on every bathing page x3 (T4 seeds) and on half x3
  writer  : the writer's own piece-null z, same-line and next-line, 20 replicates, beside the manuscript's
  vms     : bathing on both text bases, 2,000 piece-null draws, 1,000 deals
  sens    : bathing at strengths 0.0625 and 0.25, and with width counted in glyph units
  sections: the other four sections (slim)
Usage: python3 -I s47_width_vms.py MODE OUTJSONL"""
import sys, re, json, random, importlib.util
import numpy as np
MODE, OUT = sys.argv[1], sys.argv[2]; sys.argv = [sys.argv[0], 'dev', '/dev/null']
spec = importlib.util.spec_from_file_location('F', 'scripts/s46_width_final.py'); F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)
H, PW = F.H, F.D.PW; L = H.L; secs = L.sections(); units = lambda w: len(re.findall(r'c[tkpf]h|ch|sh|[a-z?0-9]', w))
slim = L.vms_pages(secs['bathing']); Z, bad = H.zl3b_full(); zp = [[d['v'] for d in p] for f, p in Z.items() if re.match(r'f\d+', f) and secs['bathing'](f)]
with open(OUT, 'w') as fh:
    def put(r): fh.write(json.dumps(r) + '\n'); fh.flush()
    if MODE == 'power':
        for rep in range(6): put(F.final('POWER-S', f'width writer on the bathing pages, rep {rep + 1}', H.width_writer(slim, np.random.default_rng(20265000 + rep)), 20265010 + rep, mode='power'))
        for lam in (1.0, 0.5):
            for rep in range(3): put(F.final('POWER-D', f'register planted on {int(lam * 100)}% of bathing pages, rep {rep + 1}', PW.plant(slim, lam, random.Random(20263700 + 1000 * 3 + int(lam * 100) * 10 + rep), 'register'), 20265020 + int(lam * 10) + rep, mode='power'))
    elif MODE == 'writer':
        for base, pages in (('slim', slim), ('ZL3b', zp)):
            P = H.Prep(pages); N = P.null(np.random.default_rng(20265100), 1000); put(dict(kind='manuscript', base=base, z=np.round(N['z'], 2).tolist(), real=N['real'].tolist(), mean=np.round(N['mean'], 1).tolist(), sd=np.round(N['sd'], 2).tolist()))
            print(f"manuscript bathing {base}: same-line z {N['z'][0]:+.2f} {N['z'][1]:+.2f} | next-line z {N['z'][2]:+.2f} {N['z'][3]:+.2f}", flush=True)
            for rep in range(20):
                W = H.width_writer(pages, np.random.default_rng(20265200 + rep + (100 if base == 'ZL3b' else 0))); P = H.Prep(W); N = P.null(np.random.default_rng(20265300 + rep), 400)
                put(dict(kind='writer', base=base, rep=rep + 1, tokens=P.n, lines=len(P.lines), z=np.round(N['z'], 2).tolist(), real=N['real'].tolist(), mean=np.round(N['mean'], 1).tolist(), sd=np.round(N['sd'], 2).tolist()))
                print(f"writer {base} rep {rep + 1:2d}: same-line z {N['z'][0]:+.2f} {N['z'][1]:+.2f} | next-line z {N['z'][2]:+.2f} {N['z'][3]:+.2f}", flush=True)
    elif MODE == 'vms':
        put(F.final('VMS', 'bathing (slim)', slim, 20265400, mode='vms', n0=2000, nsamp=1000)); put(F.final('VMS', 'bathing (ZL3b)', zp, 20265401, mode='vms', n0=2000, nsamp=1000))
    elif MODE == 'sens':
        for base, pages in (('slim', slim), ('ZL3b', zp)):
            P = H.Prep(pages, nextline=False); rng = np.random.default_rng(20265500)
            for bw in (0.0625, 0.25):
                a = P.width_anneal(bw, rng, nsamp=400); z, mz, fp = H.family(a['real'], a['G']); put(dict(kind='strength', base=base, bw=bw, z=np.round(z, 2).tolist(), maxz=round(mz, 2), fwp=round(fp, 4), rms=round(a['rms_dev'], 2)))
                print(f"bathing {base} strength {bw}: residual z {z[0]:+.2f} {z[1]:+.2f} fw p {fp:.4f} rms {a['rms_dev']:.2f}", flush=True)
            r = F.final('VMS-SENS', f'bathing ({base}), width in glyph units', pages, 20265510, mode='sens', lenfn=units, n0=600, nsamp=400); put(r)
    elif MODE == 'sections':
        for i, name in enumerate(('herbal A', 'herbal B', 'pharma', 'stars')): put(F.final('VMS', f'{name} (slim)', L.vms_pages(secs[name]), 20265600 + i, mode='sections', n0=600, nsamp=300))
