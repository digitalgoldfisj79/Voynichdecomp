"""T34 step 1, version 2: as s214, but density in each colour channel (optical density, -ln(I/I0)), several window widths.   Usage: python3 s217_darkness2.py OUT.pkl [first|second half of pages]"""
import sys, csv, math, collections, pickle, numpy as np, cv2
sys.argv = [sys.argv[0]] + sys.argv[1:]; OUT = sys.argv[1]
exec(compile(open('/home/claude/scripts/s214_darkness.py').read().split("\nif __name__ ==", 1)[0].replace("OUT = sys.argv[1] if len(sys.argv) > 1 else None; FAC = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0", ""), 's214', 'exec'), globals())
WIN = (1.0, 1.5, 2.2)
def od(C):
    """optical density per channel, parchment = median of the brighter half (by luminance)"""
    L = lum(C); br = L >= np.median(L); I0 = np.array([np.median(C[..., k][br]) for k in range(3)]); return -np.log(np.clip(C, 1, None) / np.maximum(I0, 1)), L, I0
def vord2(im, x0, y0, x1, y1, cw):
    H, W = im.shape[:2]; a, b = max(0, int(x0) - 2), min(W, int(math.ceil(x1)) + 2); t, u = max(0, int(y0) - 3), min(H, int(math.ceil(y1)) + 3); C = im[t:u, a:b]
    if C.shape[0] < 8 or C.shape[1] < 6: return None
    O, L, I0 = od(C); D = 1 - L / np.median(L[L >= np.median(L)]); thr = .5 * np.percentile(D, 98); q = (y1 - y0) * .2; r0, r1 = band(D, cw, y0 - t + q, y1 - t - q); m = D[r0:r1] > thr; E = O[r0:r1]; DD = D[r0:r1]; col = np.where(m.any(0))[0]
    if len(col) < 3: return None
    s, e = col.min(), col.max() + 1; out = {'width': (e - s) / cw}
    def meas(p, z, nm):
        k = m[:, p:z]; n = int(k.sum()); out[nm + '_n'] = n
        if n < 6: return
        d = DD[:, p:z][k]; o = E[:, p:z][k]; r = np.argsort(-d); top = r[:max(4, n // 3)]; out[nm + '_lum'] = math.log(max(d[top].mean(), 1e-3))
        for c, l in enumerate('bgr'): out[f'{nm}_{l}'] = math.log(max(o[top, c].mean(), 1e-3)); out[f'{nm}_{l}all'] = math.log(max(o[:, c].mean(), 1e-3))
        out[nm + '_rb'] = out[nm + '_r'] - out[nm + '_b']; out[nm + '_sum'] = math.log(max(o[:, 2].sum() / max(k.any(0).sum(), 1), 1e-3))
    for w in WIN: k = max(3, int(round(w * cw))); meas(s, min(e, s + k), f's{w}'); meas(max(s, e - k), e, f'e{w}')
    meas(s, e, 'a'); return out
if __name__ == '__main__':
    M = [{k: (int(v) if k in ('id', 'service') else float(v)) for k, v in r.items()} for r in csv.DictReader(open('work/T14_manifest_blind.csv'))]; by = collections.defaultdict(list); [by[r['service']].append(r) for r in M]; res = {}
    for s, rs in by.items():
        im = cv2.imread(f'ext3/yale_1700/{s}.jpg').astype(np.float32)
        for r in rs: a = vord2(im, r['lx0'], r['ly0'], r['lx1'], r['ly1'], r['cw']); b = vord2(im, r['rx0'], r['ry0'], r['rx1'], r['ry1'], r['cw']); res[r['id']] = (a, b)
    pickle.dump(res, open(OUT, 'wb')); print('measured', sum(1 for a, b in res.values() if a and b), 'of', len(M))
