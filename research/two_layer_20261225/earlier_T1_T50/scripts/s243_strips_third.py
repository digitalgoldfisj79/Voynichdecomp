"""T34 step 2: strips for labelling by eye.  Random pages (three of each hand), five neighbouring lines each, every space numbered; no darkness value is shown.   Usage: python3 s215_strips.py dev | heldout"""
import sys, csv, json, pickle, collections, random, numpy as np, cv2
SET = sys.argv[1]; K = pickle.load(open('work/T14_key.pkl', 'rb')); M = {int(r['id']): r for r in csv.DictReader(open('work/T14_manifest_blind.csv'))}; P = json.load(open('work/T14_pages_scale.json')); L = collections.defaultdict(lambda: collections.defaultdict(list)); [L[k['f']][k['line']].append(i) for i, k in K.items()]
R = random.Random(20260034); big = {h: sorted(f for f in L if P[f]['hand'] == h and len(L[f]) >= 30 and f not in ('f79v', 'f108v')) for h in '23'}; [R.shuffle(v) for v in big.values()]; pick = [f for h in '23' for f in {'dev': big[h][:3], 'heldout': big[h][3:6], 'third': big[h][6:9]}[SET]]; out = {}
for f in pick:
    lines = sorted(L[f]); a = R.randrange(len(lines) - 5) if SET == 'dev' else random.Random(f'{SET}{f}').randrange(len(lines) - 5); im = cv2.imread(f"ext3/yale_1700/{P[f]['service']}.jpg"); strips = []; n = 0; ids = []
    for ln in lines[a:a + 5]:
        g = sorted(L[f][ln], key=lambda i: float(M[i]['lx0'])); G = lambda i, k: float(M[i][k]); x0 = min(G(i, 'lx0') for i in g); x1 = max(G(i, 'rx1') for i in g); y0 = min(min(G(i, 'ly0'), G(i, 'ry0')) for i in g); y1 = max(max(G(i, 'ly1'), G(i, 'ry1')) for i in g); up = min(3.0, 2540 / (x1 - x0 + 20)); X, Y = max(0, int(x0) - 8), max(0, int(y0) - 4); c = im[Y:int(y1) + 5, X:int(x1) + 9]; c = cv2.resize(c, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC); c = cv2.copyMakeBorder(c, 30, 0, 0, 2560 - c.shape[1] if c.shape[1] < 2560 else 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        for i in g: n += 1; ids.append(i); m = int(((G(i, 'lx1') + G(i, 'rx0')) / 2 - X) * up); cv2.putText(c, str(n), (max(0, m - 14), 22), cv2.FONT_HERSHEY_SIMPLEX, .75, (0, 0, 200), 2); cv2.line(c, (m, 26), (m, 40), (0, 0, 200), 2)
        strips.append(c[:, :2560])
    W = 2560; cv2.imwrite(f'work/T35/eye_{SET}_{f}.png', np.vstack([cv2.copyMakeBorder(s, 0, 6, 0, W - s.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for s in strips])); out[f] = ids; print(SET, f, 'hand', P[f]['hand'], 'lines', lines[a:a + 5], 'spaces', n)
json.dump(out, open(f'work/T35/eye_{SET}.json', 'w'))
