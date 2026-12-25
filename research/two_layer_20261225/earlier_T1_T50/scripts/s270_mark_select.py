"""T36 step 1: spaces for a second pair of eyes.  Vords that open qo- or o- before a plain k or t, after a vord ending in -n, -r or -s (there q- is the odd one out, so a dip should bring it in).
Every qo- space is paired with an o- space on the same page after the same last glyph with the same tall sign.  Chosen by TEXT AND PLACE ONLY: no ink value, no label is read.   Usage: python3 s270_mark_select.py"""
import csv, json, math, pickle, random, collections, re, numpy as np, cv2
U = re.compile(r'c[ktpf]h|ch|sh|[a-z]').findall; K = pickle.load(open('work/T33_inkkey_nodraw.pkl', 'rb')); P = json.load(open('work/T14_pages_scale.json')); M = {int(r['id']): {k: float(v) for k, v in r.items() if k not in ('id', 'service')} for r in csv.DictReader(open('work/T14_manifest_blind.csv'))}; by = {(k['f'], k['line'], k['i']): i for i, k in K.items()}
def stem(im, i, cw, yc):
    """left edge of the first tall stem of the right vord: the first column with an unbroken upright stroke ABOVE the letter band (q- has its long stroke below the line, so it is not taken for one)"""
    b = M[i]; x0, x1 = int(b['rx0']), int(b['rx1']); top, foot = int(yc - 2.6 * cw), int(yc + .1 * cw); g = im[max(0, top):foot, x0:x1].astype(np.float32).mean(2); bg = np.percentile(g, 85); ink = g < bg - .36 * (bg - np.percentile(g, 2)); z = ink[int(.75 * cw):int(2.15 * cw)]                         # from 1.85 to 0.45 letters above the middle of the band
    run = np.array([max((len(t) for t in ''.join('#' if v else ' ' for v in z[:, c]).split()), default=0) for c in range(z.shape[1])]); q = np.where(run >= .8 * cw)[0]; q = q[q > .5 * cw]
    if not len(q): return None, run
    e = int(q[0])
    while e > 0 and ink[int(1.0 * cw):int(2.6 * cw), e - 1].mean() > .45 and q[0] - e < .35 * cw: e -= 1
    return x0 + e, run
if __name__ == '__main__':
    C = collections.defaultdict(lambda: collections.defaultdict(list)); ims = {}; n = collections.Counter(); rows = {}
    for i, k in K.items():
        i = int(i); p = P[k['f']]
        if p['cw'] < 13 or not p.get('gaps') or k['mark'] != 1 or not (1 < k['i'] < k['n']): continue
        L, R = U(k['L']), U(k['R'])
        if not L or L[-1] not in 'nrs' or len(R) < 3: continue
        kind = 'q' if R[:2] == ['q', 'o'] and R[2] in 'kt' else ('o' if R[0] == 'o' and R[1] in 'kt' else None)
        if not kind: continue
        t = R[2] if kind == 'q' else R[1]; a, z = by.get((k['f'], k['line'], k['i'] - 1)), by.get((k['f'], k['line'], k['i'] + 1))
        if a is None or z is None or K[a]['mark'] == 3 or K[z]['mark'] == 3 or K[a]['R'] != k['L'] or K[z]['L'] != k['R']: n['no neighbours'] += 1; continue
        C[(k['f'], L[-1], t)][kind].append(i); rows[i] = (kind, k['f'], L[-1], t, int(a), int(z)); n[kind] += 1
    print(dict(n)); R = random.Random(20261223); pairs = []; keys = sorted(C, key=str); R.shuffle(keys)
    for key in keys:
        q, o = sorted(C[key]['q']), sorted(C[key]['o']); R.shuffle(q); R.shuffle(o); pairs += list(zip(q, o))
    per = collections.Counter(); use = []; R.shuffle(pairs)
    for q, o in pairs: per[rows[q][1]] += 1; use.append((q, o))
    print(len(pairs), 'pairs on', len(per), 'pages; most on one page', max(per.values())); print('last glyph and tall sign of the pairs:', collections.Counter(rows[q][2] + '|' + rows[q][3] for q, o in pairs)); print('hands', collections.Counter(K[q]['H'] for q, o in pairs)); pickle.dump(dict(pairs=pairs, rows=rows), open('work/T36/pairs.pkl', 'wb'))
