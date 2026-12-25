"""T14: sheet of measured TEST breaks (a after -r on the left, o after -r on the right), E4 edges, random sample of the primary pages.  Usage: python3 -I s92_test_sheet.py OUTPNG N SEED"""
import sys, csv, pickle, random, runpy, json
import numpy as np, cv2
OUT, N, SEED = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); sys.argv = ['s86', 'x', '0', '0']; g = runpy.run_path('scripts/s86_sheets.py'); M, K, crop = g['M'], g['K'], g['crop']
R = {int(r['id']): {k: float(v) for k, v in r.items() if k != 'id'} for r in csv.DictReader(open('work/T14_ink_v2.csv'))}; FIVE = {'f79v', 'f81r', 'f82v', 'f106r', 'f107v'}; rnd = random.Random(SEED); cols = []
for fg in 'ao':
    ids = rnd.sample(sorted(i for i, k in K.items() if k['lg'] == 'r' and k['fg'] == fg and M[i]['cw'] >= 13 and k['f'] not in FIVE and R[i]['E4_gap'] == R[i]['E4_gap']), N); tiles = []
    for i in ids:
        c, x0, y0, S = crop(M[i]); r, m = R[i], M[i]; X = lambda x: int((x - x0) * S); Y = lambda y: int((y - y0) * S); t0, b0 = Y(r['band_top']), Y(r['band_bottom'])
        cv2.line(c, (0, t0), (c.shape[1], t0), (200, 160, 0), 1); cv2.line(c, (0, b0), (c.shape[1], b0), (200, 160, 0), 1); cv2.line(c, (X(r['E4_left'] + 1), t0), (X(r['E4_left'] + 1), b0), (0, 0, 255), 2); cv2.line(c, (X(r['E4_right']), t0), (X(r['E4_right']), b0), (255, 0, 0), 2)
        ym = (t0 + b0) // 2; a, b = max(0, ym - 130), min(c.shape[0], ym + 110); c = c[a:b]; t = np.full((270, 620, 3), 255, np.uint8); c = c[:, :610]; t[25:25 + c.shape[0], 5:5 + c.shape[1]] = c
        cv2.putText(t, f"{K[i]['f']}.{K[i]['line']}  {K[i]['L']} | {K[i]['R']}   E4 {r['E4_gap']:.0f} px = {r['E4_gap'] / m['cw']:.2f}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1); tiles.append(t)
    cols.append(np.vstack(tiles))
cv2.imwrite(OUT, np.hstack(cols)); print(OUT)
