"""T36 step 4: candidates for the two worked examples (one clear dip, one plain run-on), from spaces I had labelled and that are not in the test; shown the way the page shows them."""
import sys; sys.argv = ['x']; exec(compile(open('/home/claude/scripts/s272_mark_crops.py').read().rsplit("if __name__ ==", 1)[0], 's272', 'exec'), globals())
T = {}; [T.update({int(k): v for k, v in json.load(open(f)).items()}) for f in ('work/T34/labels_dev.json', 'work/T34/labels_heldout.json', 'work/T35/labels_third.json')]; used = {c['id'] for p in pickle.load(open('work/T36/crops.pkl', 'rb')) for c in p}; R = random.Random(5); rows = []; ids = []
def shown(c, n=6, G=2.0, gap=1.7):
    cw = c['cw']; a = c['img'][:, max(0, int(c['cl'] - n * cw)):c['cl']]; b = c['img'][:, c['cr']:int(c['cr'] + n * cw)]; m = np.full((c['img'].shape[0], int(gap * cw), 3), 200, np.uint8); return cv2.resize(np.hstack([a, m, b]), None, fx=G, fy=G, interpolation=cv2.INTER_CUBIC)
if __name__ == '__main__':
    for want, n in ((2, 26), (0, 10)):
        L = [i for i, v in sorted(T.items()) if v == want and i not in used]; R.shuffle(L)
        for i in L:
            k = K[i]; a, z = by.get((k['f'], k['line'], k['i'] - 1)), by.get((k['f'], k['line'], k['i'] + 1))
            if a is None or z is None: continue
            c = crop(i, a, z, cover=False)
            if c is None or c['cl'] < 5 * c['cw'] or c['img'].shape[1] - c['cr'] < 5 * c['cw']: continue
            v = shown(c); v = cv2.copyMakeBorder(v[:, :500], 0, max(0, 200 - v.shape[0]), 0, max(0, 500 - v.shape[1]), cv2.BORDER_CONSTANT, value=(255, 255, 255))[:200]; cv2.putText(v, f'{len(ids)} {i} {k["f"]} label {want}', (4, 14), cv2.FONT_HERSHEY_SIMPLEX, .5, (200, 0, 0), 1); rows.append(v); ids.append(i)
            if sum(T[x] == want for x in ids) >= n: break
    while len(rows) % 3: rows.append(np.full_like(rows[0], 255))
    cv2.imwrite('work/T36/examples.png', np.vstack([np.hstack(rows[j:j + 3]) for j in range(0, len(rows), 3)])); print(ids)
