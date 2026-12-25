"""T5 follow-ups on the bathing pages.  (1) Frozen WIDTH instrument on ZL3b with drawing gaps treated as breaks (corrected parse).
(2) Check of the exploratory gallows-letter flag for the paragraph-first-line artifact; (3) same-side / across-gap split of the Q excess.
Usage: python3 -I s49_gallows.py OUTJSONL"""
import sys, re, json, collections, importlib.util
import numpy as np
from pathlib import Path
OUT = sys.argv[1]; sys.argv = [sys.argv[0], 'dev', '/dev/null']
spec = importlib.util.spec_from_file_location('F', 'scripts/s46_width_final.py'); F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)
H = F.H; L = H.L; secs = L.sections(); BW = F.BW
sys.path.insert(0, 'ext2/voynich-units/analysis'); import reproduce_selfcitation_control as R
b = Path('ext2/voynich-units/voynich_decipherment_repro_bundle'); pc = R.load_package(b)[1]; pages = collections.OrderedDict()
for raw in (b / 'voynich_calibration_sources' / 'ZL3b.txt').read_text(encoding='utf-8', errors='replace').splitlines():
    m = pc.LOCUS_RE.match(raw)
    if not m or m.group(4) != 'P' or not re.match(r'f\d+', m.group(1)) or not secs['bathing'](m.group(1)): continue
    body = m.group(5); line, seg = [], []
    for si, part in enumerate(body.split('<->')):
        for w in pc.clean_tokens(part): line.append(w); seg.append(si)
    if line: pages.setdefault(m.group(1), []).append(dict(v=line, seg=seg, first=body.lstrip().startswith('<%>'), final='<$>' in body))
zb = list(pages.values()); zp = [[d['v'] for d in p] for p in zb]
with open(OUT, 'w') as fh:
    def put(r): fh.write(json.dumps(r) + '\n'); fh.flush()
    put(F.final('VMS', 'bathing (ZL3b, drawing gaps as breaks)', zp, 20266400, mode='vms-gapfix', n0=2000, nsamp=1000))
    P = H.Prep(zp, nextline=False, seg=[[d['seg'] for d in p] for p in zb]); pf = np.zeros(P.n, bool); k = 0
    for p in zb:
        for d in p: pf[k:k + len(d['v'])] = d['first']; k += len(d['v'])
    g = P.ids(lambda w: (re.search(r'[ktpf]', w) or ['-'])[0]); gname = {}
    for w, i in zip(P.types, g): gname[int(i)] = (re.search(r'[ktpf]', w) or ['-'])[0]
    kt = np.array([gname[int(i)] in 'kt' for i in g]); has = np.array([gname[int(i)] != '-' for i in g]); first = pf[P.PI]; half = (P.pg[P.PI] % 2) == 0; ss = P.seg[P.PI] == P.seg[P.PJ]
    def stat(t):
        a, c = t[P.PI], t[P.PJ]; unr = P.masks(a, c)[1]; ag = g[a] == g[c]; both = kt[a] & kt[c]; hg = has[a] == has[c]; out = []
        sh = lambda num, den: float(num.sum()) / max(int(den.sum()), 1)
        out += [sh(ag & unr, unr), sh(ag & unr & first, unr & first), sh(ag & unr & ~first, unr & ~first)]
        for sel in (np.ones_like(half), half, ~half):
            base = unr & ~first & sel; out += [sh(ag & base, base), sh(ag & base & both, base & both), sh(hg & base, base)]
        return np.array(out + P.qsub(t, [ss, ~ss]))
    names = ['(a) gallows letter, all lines', '(b) gallows letter, paragraph-first lines', '(c) gallows letter, other lines',
             'other lines, whole section: gallows letter', '(d) other lines, whole section: k against t among k/t vords', '(e) other lines, whole section: has a gallows or not',
             'other lines, half A: gallows letter', 'other lines, half A: k against t', 'other lines, half A: has a gallows or not',
             'other lines, half B: gallows letter', 'other lines, half B: k against t', 'other lines, half B: has a gallows or not',
             'Q all pairs, same side of a drawing gap', 'Q unrelated pairs, same side', 'Q all pairs, across a drawing gap', 'Q unrelated pairs, across a gap']
    a = P.width_anneal(BW, np.random.default_rng(20266410), nsamp=600, stat=stat); real = stat(P.tok); X = a['X']; m, sd = X.mean(0), X.std(0, ddof=1); z = (real - m) / np.where(sd > 0, sd, np.inf)
    put(dict(kind='gallows', names=names, real=np.round(real, 4).tolist(), dealt=np.round(m, 4).tolist(), sd=np.round(sd, 5).tolist(), z=np.round(z, 2).tolist(), across_pairs=int((~ss).sum()), kt_types=int(kt.sum()), lines_first=int(sum(d['first'] for p in zb for d in p))))
    for n_, r_, m_, z_ in zip(names, real, m, z): print(f"   {n_:62s} real {r_:10.4f} dealt {m_:10.4f} z {z_:+6.2f}")
