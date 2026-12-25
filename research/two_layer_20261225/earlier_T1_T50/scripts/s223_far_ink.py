"""T34 bound 1: density of ink AWAY from the space.  Right vord: 1.2 to 3.4 letter widths after its start; left vord: the same before its end.  Same band, mask and red channel as the frozen measure.   Usage: python3 s223_far_ink.py OUT.pkl"""
import sys; OUT = sys.argv[1]; sys.argv = ['x', 'none']; src = open('/home/claude/scripts/s217_darkness2.py').read().split("\nif __name__ ==", 1)[0]; exec(compile(src, 's217', 'exec'), globals()); OUT = OUT if False else __import__('os').environ.get('FAROUT', 'work/T34/far.pkl')
def far(im, x0, y0, x1, y1, cw, side):
    H, W = im.shape[:2]; a, b = max(0, int(x0) - 2), min(W, int(math.ceil(x1)) + 2); t, u = max(0, int(y0) - 3), min(H, int(math.ceil(y1)) + 3); C = im[t:u, a:b]
    if C.shape[0] < 8 or C.shape[1] < 6: return None
    O, L, I0 = od(C); D = 1 - L / np.median(L[L >= np.median(L)]); thr = .5 * np.percentile(D, 98); q = (y1 - y0) * .2; r0, r1 = band(D, cw, y0 - t + q, y1 - t - q); m = D[r0:r1] > thr; E = O[r0:r1]; col = np.where(m.any(0))[0]
    if len(col) < 3: return None
    s, e = col.min(), col.max() + 1; i, j = int(round(1.2 * cw)), int(round(3.4 * cw)); p, z = (s + i, min(e, s + j)) if side else (max(s, e - j), e - i)
    if z - p < .6 * cw: return None
    k = m[:, p:z]; n = int(k.sum()); return (math.log(max(E[:, p:z][k][:, 2].mean(), 1e-3)), (z - p) / cw) if n >= 6 else None
if __name__ == '__main__':
    M = [{k: (int(v) if k in ('id', 'service') else float(v)) for k, v in r.items()} for r in csv.DictReader(open('work/T14_manifest_blind.csv'))]; by = collections.defaultdict(list); [by[r['service']].append(r) for r in M]; res = {}
    for s, rs in by.items():
        im = cv2.imread(f'ext3/yale_1700/{s}.jpg').astype(np.float32)
        for r in rs: res[r['id']] = (far(im, r['lx0'], r['ly0'], r['lx1'], r['ly1'], r['cw'], 0), far(im, r['rx0'], r['ry0'], r['rx1'], r['ry1'], r['cw'], 1))
    pickle.dump(res, open(OUT, 'wb')); print('left', sum(1 for a, b in res.values() if a), 'right', sum(1 for a, b in res.values() if b), 'both', sum(1 for a, b in res.values() if a and b), 'of', len(M))
