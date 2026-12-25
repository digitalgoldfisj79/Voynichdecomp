"""T36 step 5: choose the 46 pairs, set the order, write the marking page and its key.   Usage: python3 s274_mark_page.py"""
import sys; sys.argv = ['x']; exec(compile(open('/home/claude/scripts/s272_mark_crops.py').read().rsplit("if __name__ ==", 1)[0], 's272', 'exec'), globals()); import base64, hashlib
BAD = {12, 15, 18, 24, 29, 30, 31, 53, 59}                          # cut in the wrong place (part of the opening left showing, or the tall sign cut away); judged on the cut alone
use = [p for n, p in enumerate(pickle.load(open('work/T36/crops.pkl', 'rb'))) if n not in BAD][:46]; CH = pickle.load(open('work/T35/chance.pkl', 'rb'))['T34']; R = random.Random(20261225)
def jpg(im): return base64.b64encode(cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 88, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])[1]).decode()
def rec(z_, **k): h, w = z_['img'].shape[:2]; return dict(b=jpg(z_['img']), w=w, h=h, cl=int(z_['cl']), cr=int(z_['cr']), cw=round(z_['cw'], 2), **k)
if __name__ == '__main__':
    s = {}; ids = []
    for n, (q, o) in enumerate(use):
        for c, kd in ((q, 'q'), (o, 'o')): k = K[c['id']]; s[f"s{len(s)}"] = rec(c, k=kd, p=n, f=c['f'], n=k['line'], L=k['L'], R=k['R'], c=round(float(CH.get(c['id'], .2)), 3)); ids.append(c['id'])
    keys = list(s); perm = list(range(len(keys))); names = list(keys)
    while True:                                                          # random order, no long runs of one kind, partners at least five apart
        R.shuffle(perm); seq = [names[i] for i in perm]; pos = {k: i for i, k in enumerate(seq)}; kinds = [s[k]['k'] for k in seq]
        if all(6 <= kinds[a:a + 18].count('q') <= 12 for a in range(0, len(seq) - 17, 6)) and all(abs(pos[f's{2 * n}'] - pos[f's{2 * n + 1}']) >= 5 for n in range(46)): break
    rep = R.sample([k for k in seq[:45] if s[k]['k'] == 'q'], 4) + R.sample([k for k in seq[:45] if s[k]['k'] == 'o'], 4); R.shuffle(rep); order = list(seq)
    for j, k in enumerate(rep): order.insert(62 + 5 * j - (j > 6), k)
    ren = {k: f's{i}' for i, k in enumerate(R.sample(names, len(names)))}; s = {ren[k]: v for k, v in s.items()}; order = [ren[k] for k in order]; idof = {ren[f's{i}']: x for i, x in enumerate(ids)}; s = dict(sorted(s.items(), key=lambda z: int(z[0][1:]))); ex = []
    for i in (14338, 1623): k = K[i]; ex.append(rec(crop(i, by[(k['f'], k['line'], k['i'] - 1)], by[(k['f'], k['line'], k['i'] + 1)], cover=False)))
    assert len(order) == 100 and len(set(order)) == 92 and not {14338, 1623} & set(ids); html = open('scripts/s274_mark_page.html').read().replace('/*DATA*/', json.dumps(dict(order=order, s=s, ex=ex), separators=(',', ':')).replace('</', '<\\/')); open('out/dip_marking/dip_marking_page.html', 'w').write(html)
    key = dict(order=order, strips={k: dict(space=idof[k], page=v['f'], line=v['n'], before=v['L'], after=v['R'], opening={'q': 'qo-', 'o': 'o-'}[v['k']], pair=v['p'], chance_T34=v['c']) for k, v in s.items()}); json.dump(key, open('out/dip_marking/key.json', 'w'), indent=1); print(len(html) / 1e6, 'MB;', 'pages', len({v['f'] for v in s.values()}), '; hands', collections.Counter(P[v['f']]['hand'] for v in s.values()), '; repeats at', [i + 1 for i, k in enumerate(order) if k in order[:i]]); print('key sha256', hashlib.sha256(open('out/dip_marking/key.json', 'rb').read()).hexdigest())
