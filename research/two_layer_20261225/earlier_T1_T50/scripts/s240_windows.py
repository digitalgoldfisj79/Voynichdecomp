"""T35 step 1: the ink of every line, window by window.  Each vord box is cut into round(width / letter) equal windows; in each: mean red density (-ln I/I0) of the ink pixels in the letter band, log, and the number of ink pixels.  Images and boxes only.
Usage: python3 s240_windows.py -> work/T35/win.pkl   {id: (left vord, right vord)}, each a list of (log density, ink pixels, x centre, y centre)"""
import sys, csv, math, collections, pickle, numpy as np, cv2
G = {}; _a = sys.argv; sys.argv = ['x', 'none']; exec(compile(open('/home/claude/scripts/s217_darkness2.py').read().split("\nif __name__ ==", 1)[0], 's217', 'exec'), G); sys.argv = _a
def windows(im, x0, y0, x1, y1, cw):
    H, W = im.shape[:2]; a, b = max(0, int(x0) - 2), min(W, int(math.ceil(x1)) + 2); t, u = max(0, int(y0) - 3), min(H, int(math.ceil(y1)) + 3); C = im[t:u, a:b]
    if C.shape[0] < 8 or C.shape[1] < 6: return None
    O, L, _ = G['od'](C); D = 1 - L / np.median(L[L >= np.median(L)]); thr = .5 * np.percentile(D, 98); q = (y1 - y0) * .2; r0, r1 = G['band'](D, cw, y0 - t + q, y1 - t - q); m = D[r0:r1] > thr; E = O[r0:r1]; col = np.where(m.any(0))[0]
    if len(col) < 3: return None
    s, e = col.min(), col.max() + 1; n = max(1, int(round((e - s) / cw))); cut = np.linspace(s, e, n + 1); out = []
    for j in range(n): p, z = int(round(cut[j])), max(int(round(cut[j + 1])), int(round(cut[j])) + 2); k = m[:, p:z]; c = int(k.sum()); out.append((math.log(max(E[:, p:z][k][:, 2].mean(), 1e-3)) if c >= 6 else np.nan, c, a + (p + z) / 2, t + (r0 + r1) / 2))
    return out
if __name__ == '__main__':
    M = [{k: (int(v) if k in ('id', 'service') else float(v)) for k, v in r.items()} for r in csv.DictReader(open('work/T14_manifest_blind.csv'))]; by = collections.defaultdict(list); [by[r['service']].append(r) for r in M]; res = {}
    for s, rs in by.items():
        im = cv2.imread(f'ext3/yale_1700/{s}.jpg').astype(np.float32)
        for r in rs: res[r['id']] = (windows(im, r['lx0'], r['ly0'], r['lx1'], r['ly1'], r['cw']), windows(im, r['rx0'], r['ry0'], r['rx1'], r['ry1'], r['cw']))
    pickle.dump(res, open('work/T35/win.pkl', 'wb')); n = [len(b) for a, b in res.values() if b]; print('vords', len(n), 'windows a vord', np.mean(n), 'without ink', sum(1 for a, b in res.values() if not b))
