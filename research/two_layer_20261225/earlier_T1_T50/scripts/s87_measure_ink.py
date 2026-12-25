"""T14 step 3: ink clearance at every break in the blind manifest.  Reads geometry and page images only; never opens the key.
Variants (same local threshold as the 12 December measure, computed on the crop of the two word boxes):
  E1  12 December method unchanged: columns over 8-92% of the crop height, split = emptiest column within 10 px of the midpoint between the boxes.
  E2  letter-body band only: the window 0.8 letter widths high with most ink near the break; split within 0.6 letter widths of the midpoint.
  E3  as E2, but the split is the middle of the widest empty run that overlaps that window.
  E4  as E2 after cleaning the band: pieces of ink under 35% of the band height are dropped if they touch its top or bottom edge
      (tails and plumes of the neighbouring lines) or are specks (under 0.04 square letter widths).
  E5  as E4 with E3's choice of split.
Options: SHIFTR / SHIFTL move the inner edge of the right / left box by that many px before measuring (box-placement control);
         CUT removes that many image columns at the split found by E2 and measures again (planted narrowing).
Usage: python3 -I s87_measure_ink.py OUTCSV [ids file or all] [shiftR] [shiftL] [cut] [threshold offset]"""
import sys, csv, math, json, collections
import numpy as np, cv2
from scipy import ndimage
OUT = sys.argv[1]; IDS = sys.argv[2] if len(sys.argv) > 2 else 'all'; SR, SL, CUT, TO = (float(x) for x in (sys.argv[3:7] + ['0'] * 4)[:4]); CUT = int(CUT); TO = int(TO)
def ink_mask(arr, off=0):
    """arr RGB uint8"""
    gray = np.rint(arr[..., 0] * .299 + arr[..., 1] * .587 + arr[..., 2] * .114).astype(np.uint8); vmax = arr.max(axis=2).astype(float); vmin = arr.min(axis=2)
    sat = np.divide(255 * (vmax - vmin), vmax, out=np.zeros_like(vmax), where=vmax != 0); hist = np.bincount(gray.ravel(), minlength=256); w = hist.cumsum(); wt = w[-1] - w; m = (np.arange(256) * hist).cumsum()
    num = (m[-1] * w - m * w[-1]).astype(float) ** 2; div = np.divide(num, w * wt, out=np.zeros(256), where=(w > 0) & (wt > 0)); base = min(170, max(105, int(div.argmax()))); thr = max(80, min(200, base + off))
    mask = (gray < thr) & (sat < 150); lab, n = ndimage.label(mask, structure=np.ones((3, 3))); good = np.bincount(lab.ravel()) >= 2; good[0] = False; return good[lab]
def walk(col, tol, mid, half, widest=False):
    """returns left ink edge, right ink edge (columns) around the split, or None"""
    n = len(col); lo, hi = max(1, int(math.floor(mid - half))), min(n - 2, int(math.ceil(mid + half)))
    if lo > hi: return None
    ink = col > tol
    if widest:
        best = None; x = 0
        while x < n:
            if ink[x]: x += 1; continue
            y = x
            while y + 1 < n and not ink[y + 1]: y += 1
            if x > 0 and y < n - 1 and x <= hi and y >= lo:
                c = (y - x + 1, -abs((x + y) / 2 - mid), (x + y) // 2)
                if best is None or c > best: best = c
            x = y + 1
        if best is None: split = min((col[max(0, c - 1):min(n, c + 2)].sum(), abs(c - mid), c) for c in range(lo, hi + 1))[2]
        else: split = best[2]
    else: split = min((col[max(0, c - 1):min(n, c + 2)].sum(), abs(c - mid), c) for c in range(lo, hi + 1))[2]
    li = np.where(ink[:split + 1])[0]; ri = np.where(ink[split + 1:])[0]
    if not len(li) or not len(ri): return None
    return int(li.max()), int(split + 1 + ri.min())
def band(mask, mid, cw, ya, yb):
    """top and bottom row of the letter-body band"""
    a, b = max(0, int(mid - 3 * cw)), min(mask.shape[1], int(mid + 3 * cw) + 1); R = mask[:, a:b].sum(axis=1).astype(float); h = max(4, int(round(0.8 * cw))); S = np.convolve(R, np.ones(h), 'valid')
    ctr = np.arange(len(S)) + h / 2; ok = (ctr >= ya) & (ctr <= yb); S = np.where(ok, S, -1) if ok.any() else S; t = int(np.argmax(S)); return t, t + h
def clean(bm, cw):
    lab, n = ndimage.label(bm, structure=np.ones((3, 3)))
    if not n: return bm
    h = bm.shape[0]; area = np.bincount(lab.ravel(), minlength=n + 1); drop = np.zeros(n + 1, bool)
    for k, sl in enumerate(ndimage.find_objects(lab), 1):
        rows = sl[0]; ht = rows.stop - rows.start
        if ht < 0.35 * h and (rows.start == 0 or rows.stop == h or area[k] < 0.04 * cw * cw): drop[k] = True
    return bm & ~drop[lab]
def measure(im, r, cut=0):
    H, W = im.shape[:2]; lx1, rx0, cw = r['lx1'] + SL, r['rx0'] + SR, r['cw']
    x0 = max(0, int(math.floor(min(r['lx0'], rx0) - 5))); x1 = min(W, int(math.ceil(max(lx1, r['rx1']) + 5))); y0 = max(0, int(math.floor(min(r['ly0'], r['ry0']) - 3))); y1 = min(H, int(math.ceil(max(r['ly1'], r['ry1']) + 3)))
    mask = ink_mask(im[y0:y1, x0:x1], TO); hh = mask.shape[0]; mid = (lx1 + rx0) / 2 - x0; out = {}
    ya, yb = max(r['ly0'], r['ry0']) - y0, min(r['ly1'], r['ry1']) - y0
    if yb - ya < 0.5 * cw: ya, yb = 0, hh
    t, b = band(mask, mid, cw, ya, yb); cb = mask[t:b].sum(axis=0); tb = max(0, int(round(.02 * (b - t))))
    if cut:
        e = walk(cb, tb, mid, 0.6 * cw)
        if e is None: return None
        c = (e[0] + e[1]) // 2; keep = np.ones(mask.shape[1], bool); keep[c - (cut - 1) // 2:c - (cut - 1) // 2 + cut] = False; mask = mask[:, keep]; cb = mask[t:b].sum(axis=0); mid = mid - cut / 2
    yy0, yy1 = int(round(.08 * hh)), int(round(.92 * hh)); cf = mask[yy0:yy1].sum(axis=0); tf = max(0, int(round(.02 * (yy1 - yy0))))
    cc = clean(mask[t:b], cw).sum(axis=0)
    for nm, e in (('E1', walk(cf, tf, mid, 10)), ('E2', walk(cb, tb, mid, 0.6 * cw)), ('E3', walk(cb, tb, mid, 0.6 * cw, True)), ('E4', walk(cc, tb, mid, 0.6 * cw)), ('E5', walk(cc, tb, mid, 0.6 * cw, True))):
        out[nm] = (max(0, e[1] - e[0] - 1), x0 + e[0], x0 + e[1]) if e else (float('nan'),) * 3
    out['band'] = (y0 + t, y0 + b); return out
if __name__ == '__main__':
    M = [{k: (int(v) if k in ('id', 'service') else float(v)) for k, v in r.items()} for r in csv.DictReader(open('work/T14_manifest_blind.csv'))]
    if IDS != 'all': want = set(json.load(open(IDS))); M = [r for r in M if r['id'] in want]
    by = collections.defaultdict(list); n = 0
    for r in M: by[r['service']].append(r)
    with open(OUT, 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['id'] + [f'{e}_{k}' for e in ('E1', 'E2', 'E3', 'E4', 'E5') for k in ('gap', 'left', 'right')] + ['band_top', 'band_bottom'])
        for s, rs in by.items():
            im = cv2.imread(f'ext3/yale_1700/{s}.jpg')[..., ::-1]
            for r in rs:
                o = measure(im, r, CUT)
                if o is None: continue
                w.writerow([r['id']] + [v for e in ('E1', 'E2', 'E3', 'E4', 'E5') for v in o[e]] + list(o['band'])); n += 1
    print('measured', n, 'of', len(M), '->', OUT)
