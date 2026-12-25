"""T34 step 1: ink darkness of the last part of the vord before, and the first part of the vord after, every space in T14's blind manifest.  Geometry and images only; the key (glyphs, widths) is never opened.
For each vord box: letter band = the rows (0.9 letter widths high) with most ink inside the box, following the box.  D = 1 - L/B, B = local parchment (bright side of the crop).  Ink = D above half of the crop's 98th percentile (November's rule).
Darkness of a part = mean of the darkest third of its ink pixels in the band (core of the strokes), log; LOAD = sum of D over ink / number of ink columns.
Usage: python3 s214_darkness.py OUT.csv [factor]      factor: darken the ink of every vord AFTER a space by this factor before measuring (planted dip; each space on its own copy)"""
import sys, csv, math, collections, numpy as np, cv2
OUT = sys.argv[1] if len(sys.argv) > 1 else None; FAC = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
def lum(im): return im[..., 2] * .299 + im[..., 1] * .587 + im[..., 0] * .114
def dens(L):
    """1 - L/B with the parchment level taken as the median of the brighter half"""
    B = np.median(L[L >= np.median(L)]); return 1 - L / max(B, 1), B
def band(D, cw, y0, y1):
    h = max(5, int(round(.9 * cw))); R = np.clip(D, 0, None).sum(1); S = np.convolve(R, np.ones(h), 'valid'); c = np.arange(len(S)) + h / 2; ok = (c >= y0) & (c <= y1); S = np.where(ok, S, -1) if ok.any() else S; t = int(np.argmax(S)); return t, t + h
def part(D, m, a, b):
    """columns a..b of the band: core darkness, load, number of ink pixels"""
    d, k = D[:, a:b], m[:, a:b]; n = int(k.sum())
    if n < 8: return np.nan, np.nan, n
    v = np.sort(d[k])[::-1]; c = v[:max(4, n // 3)].mean(); return math.log(max(c, 1e-3)), math.log(max(d[k].sum() / max(k.any(0).sum(), 1), 1e-3)), n
def vord(L, x0, y0, x1, y1, cw, fac=1.0, w=1.5):
    H, W = L.shape; a, b = max(0, int(x0) - 2), min(W, int(math.ceil(x1)) + 2); t, u = max(0, int(y0) - 3), min(H, int(math.ceil(y1)) + 3); C = L[t:u, a:b]
    if C.shape[0] < 8 or C.shape[1] < 6: return None
    D, B = dens(C); thr = .5 * np.percentile(D, 98)
    if fac != 1: D = np.where(D > .5 * thr, np.minimum(D * fac, .98), D); thr = .5 * np.percentile(D, 98)
    q = (y1 - y0) * .2; r0, r1 = band(D, cw, y0 - t + q, y1 - t - q); E = D[r0:r1]; m = E > thr; col = np.where(m.any(0))[0]
    if len(col) < 3: return None
    s, e = col.min(), col.max() + 1; k = max(4, int(round(w * cw))); return part(E, m, s, min(e, s + k)) + part(E, m, max(s, e - k), e) + part(E, m, s, e) + (e - s, B)
if __name__ == '__main__':
    M = [{k: (int(v) if k in ('id', 'service') else float(v)) for k, v in r.items()} for r in csv.DictReader(open('work/T14_manifest_blind.csv'))]; by = collections.defaultdict(list); [by[r['service']].append(r) for r in M]; n = 0
    with open(OUT, 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['id'] + [f'{s}_{p}_{q}' for s in 'LR' for p in ('start', 'end', 'all') for q in ('core', 'load', 'n')] + ['L_width', 'L_B', 'R_width', 'R_B'])
        for s, rs in by.items():
            L = lum(cv2.imread(f'ext3/yale_1700/{s}.jpg').astype(np.float32))
            for r in rs:
                a = vord(L, r['lx0'], r['ly0'], r['lx1'], r['ly1'], r['cw']); b = vord(L, r['rx0'], r['ry0'], r['rx1'], r['ry1'], r['cw'], FAC)
                if a and b: w.writerow([r['id']] + [round(x, 4) if isinstance(x, float) else x for x in a[:9] + b[:9]] + [a[9], round(float(a[10]), 1), b[9], round(float(b[10]), 1)]); n += 1
    print('measured', n, 'of', len(M), '->', OUT)
