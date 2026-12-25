"""T12: is the space at a given contact doubtful more often than its two glyphs predict?  ZL3b paragraph loci; '.' certain space, ',' doubtful.
Per language/hand: doubtful share by (last glyph of left vord, first glyph of right vord), expectation from a main-effects logistic model, z.
Usage: python3 -I s75_doubtful_by_contact.py OUTJSON"""
import sys, json, re, math, collections, csv, os
import numpy as np
OUT = sys.argv[1]; Z = 'ext2/voynich-units/voynich_decipherment_repro_bundle/voynich_calibration_sources/ZL3b.txt'; LOC = re.compile(r'^<(f\w+?)\.(\w+),(.)(\w+)>\s*(.*)$'); HDR = re.compile(r'^<(f\w+)>\s+<!\s*(.*?)>')
UNIT = re.compile(r'c[ktpf]h|ch|sh|[a-z]'); gl = lambda w: tuple(UNIT.findall(w)); hdr = {}; S = collections.defaultdict(list)       # folio -> list of (left vord, right vord, doubtful)
for raw in open(Z, encoding='utf-8', errors='replace'):
    h = HDR.match(raw)
    if h: hdr[h.group(1)] = dict(x.split('=', 1) for x in h.group(2).split() if '=' in x); continue
    m = LOC.match(raw.rstrip('\n'))
    if not m or not m.group(4).startswith('P'): continue
    fol, body = m.group(1), m.group(5); body = re.sub(r'<![^>]*>', '', body).replace('<%>', '').replace('<$>', ''); body = re.sub(r'\[([^:\]]*):[^\]]*\]', r'\1', body); body = re.sub(r'\{([^}]*)\}', r'\1', body); body = re.sub(r'@\d+;', '?', body).replace('!', '').replace("'", '')
    for seg in re.split(r'<[^>]*>', body):
        seg = seg.strip().strip('.,'); parts = re.split(r'([.,]+)', seg)
        for i in range(1, len(parts) - 1, 2):
            a, sep, b = parts[i - 1], parts[i], parts[i + 1]
            if re.fullmatch(r'[a-z]+', a) and re.fullmatch(r'[a-z]+', b): S[fol].append((a, b, int(',' in sep)))
sel = lambda **w: [f for f in S if all(hdr.get(f, {}).get('$' + k) == v for k, v in w.items())]
GROUPS = {'B, hands 2 and 3': sel(L='B', H='2') + sel(L='B', H='3'), 'B, hand 2': sel(L='B', H='2'), 'B, hand 3': sel(L='B', H='3'), 'A, hand 1': sel(L='A', H='1')}
KEY = [('y', 'q'), ('r', 'a'), ('s', 'a'), ('y', 'l'), ('n', 'ch'), ('n', 'o'), ('n', 'sh'), ('l', 'k'), ('y', 'd'), ('l', 'd'), ('r', 'ch'), ('o', 'l'), ('o', 'r'), ('y', 'ch'), ('y', 'o'), ('r', 'o'), ('l', 'ch'), ('n', 'q'), ('n', 'd')]
def fit(rows, cols, y, it=60):
    R = sorted(set(rows)); C = sorted(set(cols)); ri = {x: i for i, x in enumerate(R)}; ci = {x: i for i, x in enumerate(C)}; n = len(y); X = np.zeros((n, 1 + len(R) - 1 + len(C) - 1)); X[:, 0] = 1
    for k in range(n):
        if ri[rows[k]] > 0: X[k, ri[rows[k]]] = 1
        if ci[cols[k]] > 0: X[k, len(R) - 1 + ci[cols[k]]] = 1
    b = np.zeros(X.shape[1]); yv = np.array(y, float)
    for _ in range(it):
        p = 1 / (1 + np.exp(-X @ b)); W = p * (1 - p) + 1e-9; H = X.T @ (X * W[:, None]) + 1e-3 * np.eye(X.shape[1]); b = b + np.linalg.solve(H, X.T @ (yv - p) - 1e-3 * b)
    return 1 / (1 + np.exp(-X @ b))
res = {}; os.makedirs('out/spaces', exist_ok=True); rowsout = []
for g, fs in GROUPS.items():
    D = [(gl(a)[-1], gl(b)[0], d) for f in fs for a, b, d in S[f] if gl(a) and gl(b)]; cr = collections.Counter(x[0] for x in D); cc = collections.Counter(x[1] for x in D); D = [(r if cr[r] >= 30 else 'other', c if cc[c] >= 30 else 'other', d) for r, c, d in D]
    rows, cols, y = [x[0] for x in D], [x[1] for x in D], [x[2] for x in D]; p = fit(rows, cols, y); n = len(y); overall = sum(y) / n; cell = collections.defaultdict(lambda: [0, 0, 0.0])
    for r, c, d, pe in zip(rows, cols, y, p): v = cell[(r, c)]; v[0] += 1; v[1] += d; v[2] += pe
    res[g] = dict(spaces=n, doubtful_share=round(overall, 4), cells={}); print(f"{g}: spaces {n}, doubtful {100 * overall:.1f}%")
    for (r, c), (N, d, e) in sorted(cell.items(), key=lambda kv: -kv[1][0]):
        var = sum(pe * (1 - pe) for rr, cc_, pe in zip(rows, cols, p) if rr == r and cc_ == c) if (r, c) in KEY else None
        if (r, c) in KEY and N >= 20:
            z = (d - e) / math.sqrt(var); ratio = d / e if e > 0 else float('nan'); read = 'WEAK BREAK' if ratio >= 2 and z >= 3 else 'FIRM BREAK' if ratio <= 0.5 and z <= -3 else 'ORDINARY'
            res[g]['cells'][f'{c} after -{r}'] = dict(n=N, doubtful=d, share=round(d / N, 4), expected_share=round(e / N, 4), ratio=round(ratio, 2), z=round(z, 1), reading=read); rowsout.append([g, f'{c} after -{r}', N, d, round(d / N, 4), round(e / N, 4), round(ratio, 2), round(z, 1), read])
    for k in [f'{c} after -{r}' for r, c in KEY[:9]]:
        if k in res[g]['cells']: v = res[g]['cells'][k]; print(f"   {k:14s} n {v['n']:5d} doubtful {100 * v['share']:5.1f}% expected {100 * v['expected_share']:5.1f}% ratio {v['ratio']:4.2f} z {v['z']:+5.1f} {v['reading']}")
    rm = collections.defaultdict(lambda: [0, 0]); cm = collections.defaultdict(lambda: [0, 0])
    for r, c, d in D: rm[r][0] += 1; rm[r][1] += d; cm[c][0] += 1; cm[c][1] += d
    res[g]['by_last_glyph'] = {r: round(v[1] / v[0], 4) for r, v in sorted(rm.items(), key=lambda kv: -kv[1][0])}; res[g]['by_first_glyph'] = {c: round(v[1] / v[0], 4) for c, v in sorted(cm.items(), key=lambda kv: -kv[1][0])}
    print('   doubtful share by last glyph of the left vord:', {r: f"{100 * v:.0f}%" for r, v in list(res[g]['by_last_glyph'].items())[:9]}); print('   doubtful share by first glyph of the right vord:', {c: f"{100 * v:.0f}%" for c, v in list(res[g]['by_first_glyph'].items())[:12]})
with open('out/spaces/T12_doubtful_by_contact.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['group', 'contact', 'spaces', 'doubtful', 'doubtful share', 'expected share', 'ratio', 'z', 'reading']); w.writerows(rowsout)
json.dump(res, open(OUT, 'w'), indent=1)
