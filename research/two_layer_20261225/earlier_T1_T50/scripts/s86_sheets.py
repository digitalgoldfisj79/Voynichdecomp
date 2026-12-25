"""T14: contact sheets of measured breaks for looking at by eye.  Usage: python3 -I s86_sheets.py OUTPNG N SEED [dev]  (dev = never the a/o contacts after -r or -s)"""
import sys, csv, pickle, random, json
import numpy as np, cv2
OUT, N, SEED = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
M = {int(r['id']): {k: (int(v) if k == 'service' else float(v)) for k, v in r.items() if k != 'id'} for r in csv.DictReader(open('work/T14_manifest_blind.csv'))}; K = pickle.load(open('work/T14_key.pkl', 'rb'))
def crop(r, pad=3.2, S=5):
    im = cv2.imread(f"ext3/yale_1700/{r['service']}.jpg"); cw = r['cw']; mid = (r['lx1'] + r['rx0']) / 2; yb = (max(r['ly0'], r['ry0']) + min(r['ly1'], r['ry1'])) / 2
    x0, x1 = int(mid - pad * cw), int(mid + pad * cw); y0, y1 = int(min(r['ly0'], r['ry0']) - 4), int(max(r['ly1'], r['ry1']) + 4); x0, y0 = max(0, x0), max(0, y0)
    c = im[y0:y1, x0:x1]; c = cv2.resize(c, None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC); return c, x0, y0, S
if __name__ == '__main__':
    ids = [i for i, k in K.items() if not (k['lg'] in 'rs' and k['fg'] in 'ao') and M[i]['cw'] >= 13]; ids = random.Random(SEED).sample(ids, N); tiles = []
    for i in ids:
        c, x0, y0, S = crop(M[i]); r = M[i]
        for x, col in ((r['lx1'], (0, 160, 0)), (r['rx0'], (0, 160, 0))): cv2.line(c, (int((x - x0) * S), 0), (int((x - x0) * S), c.shape[0]), col, 1)
        t = np.full((360, 620, 3), 255, np.uint8); c = c[:330, :610]; t[25:25 + c.shape[0], 5:5 + c.shape[1]] = c; cv2.putText(t, str(i), (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1); tiles.append(t)
    rows = [np.hstack(tiles[k:k + 3]) for k in range(0, len(tiles) - 2, 3)]; cv2.imwrite(OUT, np.vstack(rows)); print('sheet', OUT, len(ids))
