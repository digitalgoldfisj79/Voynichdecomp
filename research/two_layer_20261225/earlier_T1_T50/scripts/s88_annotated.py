"""T14: annotated sheets.  Grey: box edges; red/blue: left and right ink edges inside the letter-body band; green dots: E1 edges.
Usage: python3 -I s88_annotated.py INKCSV OUTPNG N SEED [filter: dev|narrow|disagree|wide] [variant, default E4]"""
import sys, csv, pickle, random, runpy
import numpy as np, cv2
CSV, OUT, N, SEED = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); FIL = sys.argv[5] if len(sys.argv) > 5 else 'dev'; VV = sys.argv[6] if len(sys.argv) > 6 else 'E4'
sys.argv = ['s86', 'x', '0', '0']; g = runpy.run_path('scripts/s86_sheets.py'); M, K, crop = g['M'], g['K'], g['crop']
R = {int(r['id']): {k: float(v) for k, v in r.items() if k != 'id'} for r in csv.DictReader(open(CSV))}
ids = [i for i, k in K.items() if not (k['lg'] in 'rs' and k['fg'] in 'ao') and M[i]['cw'] >= 13 and i in R and R[i]['E2_gap'] == R[i]['E2_gap']]
if FIL == 'narrow': ids = [i for i in ids if K[i]['mark'] == 2]
if FIL == 'disagree': ids = [i for i in ids if abs(R[i]['E2_gap'] - R[i]['E3_gap']) > 4]
if FIL == 'wide': ids = [i for i in ids if K[i]['mark'] == 1 and R[i]['E2_gap'] <= 4]
ids = random.Random(SEED).sample(sorted(ids), min(N, len(ids))); tiles = []
for i in ids:
    c, x0, y0, S = crop(M[i]); r, m = R[i], M[i]; X = lambda x: int((x - x0) * S); Y = lambda y: int((y - y0) * S); t0, b0 = Y(r['band_top']), Y(r['band_bottom'])
    for x in (m['lx1'], m['rx0']): cv2.line(c, (X(x), 0), (X(x), c.shape[0]), (170, 170, 170), 1)
    cv2.line(c, (0, t0), (c.shape[1], t0), (200, 160, 0), 1); cv2.line(c, (0, b0), (c.shape[1], b0), (200, 160, 0), 1)
    cv2.line(c, (X(r[VV + '_left'] + 1), t0), (X(r[VV + '_left'] + 1), b0), (0, 0, 255), 2); cv2.line(c, (X(r[VV + '_right']), t0), (X(r[VV + '_right']), b0), (255, 0, 0), 2)
    if r['E1_gap'] == r['E1_gap']:
        for x in (r['E1_left'] + 1, r['E1_right']): cv2.circle(c, (X(x), 8), 5, (0, 170, 0), -1)
    if FIL == 'disagree':
        for x in (r['E3_left'] + 1, r['E3_right']): cv2.circle(c, (X(x), c.shape[0] - 10), 5, (200, 0, 200), -1)
    t = np.full((330, 620, 3), 255, np.uint8); c = c[:300, :610]; t[25:25 + c.shape[0], 5:5 + c.shape[1]] = c; cv2.putText(t, f"{i}   E1 {r['E1_gap']:.0f}  E2 {r['E2_gap']:.0f}  E4 {r['E4_gap']:.0f}  E5 {r['E5_gap']:.0f} px   letter {m['cw']:.1f}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1); tiles.append(t)
while len(tiles) % 3: tiles.append(np.full((330, 620, 3), 255, np.uint8))
cv2.imwrite(OUT, np.vstack([np.hstack(tiles[k:k + 3]) for k in range(0, len(tiles), 3)])); print(OUT, len(ids), 'of pool')
