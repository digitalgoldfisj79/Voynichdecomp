"""T14 step 1: the 12 December ink measure, copied from the record (local_ink_mask and measure unchanged in logic), rerun on its five folia.
Compares my values with the stored ones by md5 of the ordered list per folio (stored digests computed in SQL on the record).
Usage: python3 -I s84_ink12dec.py"""
import json, math, hashlib
from types import SimpleNamespace
import numpy as np
from scipy import ndimage
from PIL import Image
def local_ink_mask(arr, threshold_offset=0):
    gray = np.rint(arr[..., 0] * .299 + arr[..., 1] * .587 + arr[..., 2] * .114).astype(np.uint8)
    vmax = arr.max(axis=2).astype(float); vmin = arr.min(axis=2)
    saturation = np.divide(255 * (vmax - vmin), vmax, out=np.zeros_like(vmax), where=vmax != 0)
    hist = np.bincount(gray.ravel(), minlength=256)
    w = hist.cumsum(); wt = w[-1] - w; m = (np.arange(256) * hist).cumsum()
    numer = (m[-1] * w - m * w[-1]).astype(float) ** 2
    div = np.divide(numer, w * wt, out=np.zeros(256), where=(w > 0) & (wt > 0))
    base = min(170, max(105, int(div.argmax()))); thr = max(80, min(200, base + threshold_offset))
    mask = (gray < thr) & (saturation < 150)
    lab, n = ndimage.label(mask, structure=np.ones((3, 3))); good = np.bincount(lab.ravel()) >= 2; good[0] = False
    return good[lab], thr
def measure(r, im, threshold_offset=0):
    W, H = im.size
    x0 = max(0, int(math.floor(min(r.lx0, r.rx0) - 5))); x1 = min(W, int(math.ceil(max(r.lx1, r.rx1) + 5)))
    y0 = max(0, int(math.floor(min(r.ly0, r.ry0) - 3))); y1 = min(H, int(math.ceil(max(r.ly1, r.ry1) + 3)))
    mask, thr = local_ink_mask(np.array(im.crop((x0, y0, x1, y1))), threshold_offset); hh = mask.shape[0]
    yy0, yy1 = int(round(.08 * hh)), int(round(.92 * hh)); col = mask[yy0:yy1, :].sum(axis=0); mid = (r.lx1 + r.rx0) / 2 - x0
    lo_, hi_ = max(1, int(math.floor(mid - 10))), min(mask.shape[1] - 2, int(math.ceil(mid + 10))); tol = max(0, int(round(.02 * (yy1 - yy0)))); ink = col > tol
    if lo_ > hi_: return dict(gap_px=np.nan, qc='bad_locator')
    cand = [(col[max(0, c - 1):min(len(col), c + 2)].sum(), abs(c - mid), c) for c in range(lo_, hi_ + 1)]; split = min(cand)[2]
    li = np.where(ink[:split + 1])[0]; ri = np.where(ink[split + 1:])[0]
    if not len(li) or not len(ri): return dict(gap_px=np.nan, qc='fail_no_ink')
    le = int(li.max()); re_ = int(split + 1 + ri.min())
    return dict(gap_px=max(0, re_ - le - 1), qc='ok' if split - le <= 15 and re_ - split <= 15 else 'review_far_edge', left=x0 + le, right=x0 + re_)
if __name__ == '__main__':
    D = 'ext3/voynichstats_spaces/'; G = json.load(open(D + 'space-gaps.json'))['folios']; B = json.load(open(D + 'voynichese-boxes.json'))['folios']
    REC = {'f79v': (313, 4564, 210, 'a21d35939f3e42a9e64ba89008b7a2e0'), 'f81r': (175, 2204, 123, '9df55a14f64d530ad639fb43899fbfa2'), 'f82v': (265, 3545, 165, 'e6719547115bdd6512a20b2778e0b6b6'), 'f106r': (374, 5559, 245, 'dd022e0344ee05e3c2e32318addd7fcb'), 'f107v': (405, 5985, 282, 'cc8c6e9eae23867a88cbb996523b7de2')}
    for f, (rn, rs, ra, rm) in REC.items():
        im = Image.open(f"ext3/yale_1700/{B[f]['service']}.jpg").convert('RGB'); w, h = im.size; vals = []; acc = 0
        for l, r, x, y, bw, bh, width, pct, band, mark in G[f]['gaps']:
            if width > 500: continue
            a, b = B[f]['boxes'][l], B[f]['boxes'][r]
            if a[4] != b[4]: continue
            lx0, ly0, lw, lh = (u * d / 10000 for u, d in zip(a[:4], (w, h, w, h))); rx0, ry0, rw, rh = (u * d / 10000 for u, d in zip(b[:4], (w, h, w, h)))
            lx1, rx1, ly1, ry1 = lx0 + lw, rx0 + rw, ly0 + lh, ry0 + rh
            if min(lh, rh) < 6 or lx0 + lw / 2 >= rx0 + rw / 2 or min(ly1, ry1) - max(ly0, ry0) < .15 * min(lh, rh): continue
            q = SimpleNamespace(lx0=lx0, ly0=ly0, lx1=lx1, ly1=ly1, rx0=rx0, ry0=ry0, rx1=rx1, ry1=ry1); ms = [measure(q, im, s) for s in (-8, 0, 8)]
            vals.append(ms[1]['gap_px']); acc += all(v['qc'] == 'ok' and max(abs(lx1 - v['left']), abs(rx0 - v['right'])) <= 10 for v in ms)
        s = ','.join('nan' if not np.isfinite(v) else str(int(v)) for v in vals); md = hashlib.md5(s.encode()).hexdigest()
        print(f, 'rows', len(vals), rn, '| sum', int(np.nansum(vals)), rs, '| accepted', acc, ra, '| digest equal', md == rm)
