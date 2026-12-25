"""T28b/T28c: bounds on the slope and the join across line breaks, for every text of the main count and herbal A.
Usage: python3 s161_bounds.py   writes work/T28_bounds.json and out/period_slope/T28_bounds.csv"""
import sys, os, json, pickle, csv, glob, math, time, zlib, ctypes, collections, statistics as st, numpy as np, re
os.chdir('/home/claude'); from concurrent.futures import ProcessPoolExecutor
L_ = ctypes.CDLL('/home/claude/work/libmore.so'); I_ = np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS'); D_ = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS'); ci, cu = ctypes.c_int, ctypes.c_uint64
L_.place.argtypes = [I_, I_, ci, ci, ci, ci, ci, ci, cu, D_]; L_.cut.argtypes = [I_, I_, I_, I_, ci, ci, ci, ci, ci, ci, cu, D_]; L_.keepshare.argtypes = [I_, I_, ci, ci, ctypes.c_double, ci, ci, cu, D_]; L_.init_log()
def enc(lines, f):
    lab = {}; return np.array([lab.setdefault(f(w), len(lab)) for l in lines for w in l], dtype=np.int32), len(lab)
def place(c, K, ln, mode, nsh=1000, seed=1):
    o = np.zeros(3); L_.place(c, ln, len(ln), K, mode, 5, 1 << 30, nsh, seed, o); return dict(e=float(o[0]), sd=float(o[1]), z=float(o[0] / o[1]) if o[1] > 0 else 0.0, n=int(o[2]))
def cut(blocks, first, last, seed, nsh=60, nrw=40):
    lines = [l for b in blocks for l in b]; a, Ka = enc(lines, last); b, Kb = enc(lines, first); ln = np.array([len(l) for l in lines], dtype=np.int32); blk = np.array([i for i, bl in enumerate(blocks) for l in bl for _ in l], dtype=np.int32); o = np.zeros(4 + 2 * nrw)
    L_.cut(a, b, blk, ln, len(ln), len(a), Ka, Kb, nsh, nrw, seed, o); d = o[4::2] - o[5::2]; real = o[0] - o[1]
    return dict(inside=float(o[0]), across=float(o[1]), n_in=int(o[2]), n_cr=int(o[3]), rew_inside=float(o[4::2].mean()), rew_across=float(o[5::2].mean()), cut=float(real - d.mean()), sd=float(d.std(ddof=1)), z=float((real - d.mean()) / d.std(ddof=1)))
def width(blocks, wid):
    x = [abs(math.log(wid(b[i]) / wid(b[i + 1]))) for b in blocks for i in range(len(b) - 1) if b[i] and b[i + 1]]; return math.exp(st.median(x)) - 1 if x else float('nan')
def H(c):
    n = np.bincount(c); p = n[n > 0] / n.sum(); return float(-(p * np.log2(p)).sum())
def allof(blocks, first, last, length, wid, seed, curve=False):
    lines = [l for b in blocks for l in b]; ln = np.array([len(l) for l in lines], dtype=np.int32); a, Ka = enc(lines, first); z, Kz = enc(lines, last); g, Kg = enc(lines, length); o = dict(lines=len(lines), n5=int((ln >= 5).sum()))
    o['slope'] = place(a, Ka, ln, 0, seed=seed); o['slope last'] = place(z, Kz, ln, 0, seed=seed + 1); o['slope length'] = place(g, Kg, ln, 0, seed=seed + 2); o['deep from start'] = place(a, Ka, ln, 1, seed=seed + 3); o['deep from end'] = place(a, Ka, ln, 2, seed=seed + 4); o['line start'] = place(a, Ka, ln, 3, 300, seed + 5); o['line end'] = place(z, Kz, ln, 4, 300, seed + 6)
    o['variety'] = H(a); o['slope per bit of variety'] = o['slope']['e'] / o['variety']; o['cut'] = cut(blocks, first, last, seed + 7); o['width step'] = width(blocks, wid)
    if curve:
        o['curve'] = {}
        for s in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0): e = np.zeros(10); L_.keepshare(a, ln, len(ln), Ka, s, 10, 100, seed % 100000 + 8, e); o['curve'][f'{s:.1f}'] = float(e.mean())
    return o
LINEGROUPS = {'verse by the line', 'records', 'recipes cut one clause per line'}
D = pickle.load(open('work/T28_texts.pkl', 'rb'))['T']; CL = pickle.load(open('work/T28_clauses.pkl', 'rb')); BR = pickle.load(open('work/T28_broken.pkl', 'rb')); R0 = json.load(open('work/T28_slopes.json'))
def rejoin(blocks):
    """broken words where the source does not mark them: x|y at a line end is one word if xy is a word inside lines and x or y is not"""
    v = {w for b in blocks for l in b for w in l[1:-1]}; n = 0; out = []
    for b in blocks:
        b = [list(l) for l in b]
        for i in range(len(b) - 1):
            if b[i] and b[i + 1] and b[i][-1] + b[i + 1][0] in v and (b[i][-1] not in v or b[i + 1][0] not in v): b[i][-1] += b[i + 1][0]; b[i + 1] = b[i + 1][1:]; n += 1
        out.append([l for l in b if l])
    return out, n
def job(o):
    k = o['text']; sd = zlib.crc32(k.encode()) % 10 ** 8; n = None
    if '| clauses' in k: bl = [[l for l in CL[k.split(' | ')[0]]['lines'] if len(l) <= 16]]
    elif k in BR: bl = BR[k]
    else:
        bl = D[k]['blocks']
        if o['corpus'] in ('Georgenberg', 'Nuremberg') and o['group'] == 'prose': bl, n = rejoin(bl)
    r = allof(bl, lambda w: w[0], lambda w: w[-1], lambda w: min(len(w), 7), lambda l: sum(map(len, l)) + len(l) - 1, sd, o['group'] in LINEGROUPS); r.update(text=k, group=o['group'], corpus=o['corpus'], title=o['title'], date=o['date'], rejoined=n); return r
if __name__ == '__main__':
    t0 = time.time(); jobs = [o for o in R0 if o.get('corpus')]
    with ProcessPoolExecutor(2) as ex: R = list(ex.map(job, jobs, chunksize=2))
    src = open('scripts/s147_row_test.py').read().split("rg = np.random.default_rng(20262600")[0]; ns = {'__name__': 'R'}; sys.argv = ['x', 'real']; exec(compile(src, 's147', 'exec'), ns); U = ns['U']; F = lambda w: U(w)[0]; Z = lambda w: U(w)[-1]; G = lambda w: min(len(U(w)), 7); W = lambda l: sum(len(U(w)) for w in l) + len(l) - 1
    def pages(rows):
        b = collections.OrderedDict(); [b.setdefault(pg, []).append(ws) for pg, _, ws in rows]; return list(b.values())
    for layer, tag in (('ZLZB', 'HERBAL A'), ('TTLI', 'HERBAL A, Takahashi')):
        try: rows = ns['herbalA'](layer)
        except TypeError: rows = ns['herbalA']() if layer == 'ZLZB' else None
        if rows is None: continue
        o = allof(pages(rows), F, Z, G, W, 77); o.update(text=tag, group='HERBAL A'); R.append(o)
        first = [i for i, (pg, pf, ws) in enumerate(rows) if pf]; last = {i - 1 for i in range(1, len(rows) + 1) if i == len(rows) or rows[i][1] or rows[i][0] != rows[i - 1][0]}
        for nm, keep in (('no paragraph-first lines', [r for i, r in enumerate(rows) if not r[1]]), ('no paragraph-first or last lines', [r for i, r in enumerate(rows) if not r[1] and i not in last]), ('paragraph-first lines only', [r for r in rows if r[1]])):
            ls = [r[2] for r in keep]; ln = np.array([len(l) for l in ls], dtype=np.int32); a, Ka = enc(ls, F); R.append(dict(text=f'{tag}: {nm}', group='B1', lines=len(ls), n5=int((ln >= 5).sum()), slope=place(a, Ka, ln, 0, seed=5)))
    for p in sorted(glob.glob('work/timm_herbal/herbal_selfcite_seed*.txt')):
        ls = [[w for w in l.split() if U(w)] for l in open(p).read().split('\n') if l.split()]; bl = [ls[i:i + 14] for i in range(0, len(ls), 14)]; o = allof(bl, F, Z, G, W, 78); o.update(text=os.path.basename(p), group='self-citation generator'); R.append(o)
    json.dump(R, open('work/T28_bounds.json', 'w'), indent=1); print('done in', round(time.time() - t0), 's;', len(R), 'rows')
