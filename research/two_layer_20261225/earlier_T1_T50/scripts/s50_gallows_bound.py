"""T5 gallows flag, bounding runs: known answers (G4), held-out sections (G3), next line against same line (G1), distance (G2).
Statistic: share of form-unrelated pairs agreeing on the gallows letter (k, t, p, f, none) in ordinary (not paragraph-first) lines,
under the frozen WIDTH dealer (0.125, 600 annealed deals); ZL3b with drawing gaps as breaks.
Usage: python3 -I s50_gallows_bound.py known|vms OUTJSONL"""
import sys, re, json, collections, importlib.util
import numpy as np
from pathlib import Path
MODE, OUT = sys.argv[1], sys.argv[2]; sys.argv = [sys.argv[0], 'dev', '/dev/null']
spec = importlib.util.spec_from_file_location('F', 'scripts/s46_width_final.py'); F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)
H, D = F.H, F.D; L = H.L; secs = L.sections(); BW = F.BW; gl = lambda w: (re.search(r'[ktpf]', w) or ['-'])[0]
def zl(pred):
    sys.path.insert(0, 'ext2/voynich-units/analysis'); import reproduce_selfcitation_control as R
    b = Path('ext2/voynich-units/voynich_decipherment_repro_bundle'); pc = R.load_package(b)[1]; pages = collections.OrderedDict()
    for raw in (b / 'voynich_calibration_sources' / 'ZL3b.txt').read_text(encoding='utf-8', errors='replace').splitlines():
        m = pc.LOCUS_RE.match(raw)
        if not m or m.group(4) != 'P' or not re.match(r'f\d+', m.group(1)) or not pred(m.group(1)): continue
        body = m.group(5); line = [w for part in body.split('<->') for w in pc.clean_tokens(part)]
        if line: pages.setdefault(m.group(1), []).append((line, body.lstrip().startswith('<%>')))
    return [[v for v, f in p] for p in pages.values()], [[f for v, f in p] for p in pages.values()]
def run(name, pages, flags, seed, nd=600):
    P = H.Prep(pages); pf = np.zeros(P.n, bool); k = 0
    for pi, p in enumerate(pages):
        for li, ln in enumerate(p): pf[k:k + len(ln)] = bool(flags[pi][li]) if flags is not None else False; k += len(ln)
    g = P.ids(gl); d = P.idx[P.PJ] - P.idx[P.PI]; o1 = ~pf[P.PI]; o2 = ~pf[P.NI] & ~pf[P.NJ]; half = (P.pg[P.PI] % 2) == 0
    def stat(t):
        a, c = t[P.PI], t[P.PJ]; unr = P.masks(a, c)[1] & o1; ag = g[a] == g[c]; sh = lambda num, den: float(num.sum()) / max(int(den.sum()), 1)
        a2, c2 = t[P.NI], t[P.NJ]; unr2 = P.masks(a2, c2)[1] & o2; ag2 = g[a2] == g[c2]
        return np.array([sh(ag & unr, unr), sh(ag2 & unr2, unr2), sh(ag & unr & (d == 1), unr & (d == 1)), sh(ag & unr & (d == 2), unr & (d == 2)), sh(ag & unr & (d >= 3), unr & (d >= 3)), sh(ag & unr & half, unr & half), sh(ag & unr & ~half, unr & ~half)])
    a = P.width_anneal(BW, np.random.default_rng(seed), nsamp=nd, stat=stat); real = stat(P.tok); X = a['X']; m, sd = X.mean(0), X.std(0, ddof=1); z = (real - m) / np.where(sd > 0, sd, np.inf)
    r = dict(name=name, tokens=P.n, lines=len(P.lines), ordinary_pairs=int(o1.sum()), labels=['same line', 'next line', 'distance 1', 'distance 2', 'distance 3+', 'half A', 'half B'], real=np.round(real, 4).tolist(), dealt=np.round(m, 4).tolist(), sd=np.round(sd, 5).tolist(), z=np.round(z, 2).tolist(), p_same=(1 + int((X[:, 0] >= real[0]).sum())) / (nd + 1))
    print(f"{name:52s} tok {P.n:5d} | same line {real[0]:.4f}/{m[0]:.4f} z {z[0]:+5.2f} | next line {real[1]:.4f}/{m[1]:.4f} z {z[1]:+5.2f} | d1 {z[2]:+5.2f} d2 {z[3]:+5.2f} d3+ {z[4]:+5.2f} | halves {z[5]:+5.2f} {z[6]:+5.2f}", flush=True)
    return r
with open(OUT, 'w') as fh:
    put = lambda r: (fh.write(json.dumps(r) + '\n'), fh.flush())
    if MODE == 'known':
        cal = json.load(open('work/timm_bathing/bathing_calibration.json')); brows = [(p, n) for p, n in cal['rows']][:792]; slim = L.vms_pages(secs['bathing'])
        for k in (1, 2, 3):
            fl = D.stream(f'work/timm_bathing/bathing_selfcite_seed{k}.txt'); put(run(f'KNOWN generator bathing-tuned s{k}, count template', D.count_fill(fl, brows), None, 20266500 + k, 300)); put(run(f'KNOWN generator bathing-tuned s{k}, width-filled', D.width_fill(fl, brows), None, 20266510 + k, 300))
        for rep in range(3): put(run(f'KNOWN width writer on the bathing pages, rep {rep + 1}', H.width_writer(slim, np.random.default_rng(20266520 + rep)), None, 20266530 + rep, 300))
    else:
        for i, name in enumerate(('bathing', 'herbal A', 'herbal B', 'pharma', 'stars')):
            pages, flags = zl(secs[name]); put(run(f'VMS {name} (ZL3b, gaps as breaks)', pages, flags, 20266600 + i))
