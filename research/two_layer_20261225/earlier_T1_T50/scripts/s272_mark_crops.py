"""T36 step 3: cut the strips.  Left piece = up to two vords before the space; right piece = from the tall sign of the vord after the space, up to one vord more.  What lies between (the space and the opening, qo- or o-) is what the page covers.
Usage: python3 s272_mark_crops.py  -> work/T36/crops.pkl and contact sheets with the cuts drawn"""
import sys; sys.argv = ['x']; exec(compile(open('/home/claude/scripts/s270_mark_select.py').read().rsplit("if __name__ ==", 1)[0], 's270', 'exec'), globals())
W = pickle.load(open('work/T35/win.pkl', 'rb')); IM = {}
def page(f):
    if f not in IM: IM[f] = cv2.imread(f"ext3/yale_1700/{P[f]['service']}.jpg")
    return IM[f]
def crop(i, a, z, cover=True):
    """picture of the line around space i, and the two columns between which the page covers it"""
    k = K[i]; f = k['f']; cw = P[f]['cw']; im = page(f); b = M[i]; l, r = W[i]
    if not l or not r: return None
    yc = (l[-1][3] + r[0][3]) / 2; st = stem(im, i, cw, r[min(1, len(r) - 1)][3])[0] if cover else int(b['rx0'])
    if st is None: return None
    x0 = max(M[a]['lx0'], b['lx1'] - 15 * cw) - 3; x1 = min(M[z]['rx1'], st + 15 * cw) + 3; cl = min(b['lx1'] + 1, b['rx0'] - 1); y0, y1 = int(yc - 3.3 * cw), int(yc + 2.5 * cw); H, V = im.shape[:2]; y0, y1, x0, x1 = max(0, y0), min(H, y1), int(max(0, x0)), int(min(V, x1)); return dict(img=im[y0:y1, x0:x1].copy(), cl=int(round(cl)) - x0, cr=st - 2 - x0, cw=cw, id=i, f=f)
if __name__ == '__main__':
    S = pickle.load(open('work/T36/pairs.pkl', 'rb')); R = random.Random(20261224); good = []; bad = collections.Counter()
    for q, o in S['pairs']:
        c = [crop(i, *S['rows'][i][4:]) for i in (q, o)]
        if None in c: bad['no tall sign found or no ink'] += 1; continue
        if any(not .35 * x['cw'] < x['cr'] - x['cl'] < 5.2 * x['cw'] or x['cl'] < 3.5 * x['cw'] or x['img'].shape[1] - x['cr'] < 3.5 * x['cw'] for x in c): bad['too tight, too wide or too little either side'] += 1; continue
        good.append((c[0], c[1]))
    R.shuffle(good); per = collections.Counter(); use = []
    for q, o in good:
        if per[q['f']] < 4 and len(use) < 60: per[q['f']] += 1; use.append((q, o))
    print(len(good), 'usable pairs;', dict(bad), '; kept', len(use), 'on', len(per), 'pages'); wq = [(q['cr'] - q['cl']) / q['cw'] for q, _ in use]; wo = [(o['cr'] - o['cl']) / o['cw'] for _, o in use]; print(f'hidden stretch in letters: qo- {np.median(wq):.1f}, o- {np.median(wo):.1f} (the page shows both as the same gap)'); pickle.dump(use, open('work/T36/crops.pkl', 'wb')); G = 2.0
    for s in range(0, len(use), 15):                                          # close-ups for my own check: seven letters each side, the cuts drawn
        rows = []
        for n, (q, o) in enumerate(use[s:s + 15]):
            t = []
            for c in (q, o): cw = c['cw']; a, b = max(0, int(c['cl'] - 6 * cw)), min(c['img'].shape[1], int(c['cr'] + 6 * cw)); v = cv2.resize(c['img'][:, a:b], None, fx=G, fy=G, interpolation=cv2.INTER_CUBIC); [cv2.line(v, (int((c[x] - a) * G), 0), (int((c[x] - a) * G), v.shape[0]), col, 1) for x, col in (('cl', (0, 0, 220)), ('cr', (0, 150, 0)))]; v = v[int(.5 * cw * G):]; v = cv2.copyMakeBorder(v, 0, max(0, 170 - v.shape[0]), 0, max(0, 620 - v.shape[1]), cv2.BORDER_CONSTANT, value=(255, 255, 255))[:170, :620]; t.append(v)
            r = np.hstack(t); cv2.putText(r, f"{s + n} {q['f']}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, .5, (200, 0, 0), 1); rows.append(r)
        cv2.imwrite(f'work/T36/sheet_{s // 15}.png', np.vstack(rows))
