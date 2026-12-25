"""T13-b: is the B excess at a after -r and a after -s a different division of the same glyph stream, or more of the sequence however it is divided?
ZL3b paragraph loci, glyph units.  For a pair (X, Y): within = X immediately followed by Y inside one vord; across = X ends a vord and Y starts the next
vord of the same line (plain or doubtful break; drawing gaps and unreadable vords break the stream).
P(Y next | X) = (within + across) / (X tokens that have a next glyph in the stream).  R = P in B (hands 2 and 3) / P in A (hand 1); SE of log R from resampling pages.
Reading: MORE OF IT if R >= 1.5 and log R >= 3 SE; LESS OF IT if R <= 0.67 and log R <= -3 SE; SAME STREAM if exp(|log R| + 2 SE) < 1.5; otherwise INCONCLUSIVE.
Usage: python3 -I s78_spaceblind.py OUTJSON"""
import sys, re, json, math, collections, csv, os
import numpy as np
OUT = sys.argv[1]; Z = 'ext2/voynich-units/voynich_decipherment_repro_bundle/voynich_calibration_sources/ZL3b.txt'; LOC = re.compile(r'^<(f\w+?)\.(\w+),(.)(\w+)>\s*(.*)$'); HDR = re.compile(r'^<(f\w+)>\s+<!\s*(.*?)>')
UNIT = re.compile(r'c[ktpf]h|ch|sh|[a-z]'); gl = lambda w: UNIT.findall(w); hdr = {}; PG = collections.defaultdict(list)   # folio -> list of (X, Y, where) with where 0 within, 1 across plain, 2 across doubtful
for raw in open(Z, encoding='utf-8', errors='replace'):
    h = HDR.match(raw)
    if h: hdr[h.group(1)] = dict(x.split('=', 1) for x in h.group(2).split() if '=' in x); continue
    m = LOC.match(raw.rstrip('\n'))
    if not m or not m.group(4).startswith('P'): continue
    fol, body = m.group(1), m.group(5); body = re.sub(r'<![^>]*>', '', body).replace('<%>', '').replace('<$>', ''); body = re.sub(r'\[([^:\]]*):[^\]]*\]', r'\1', body); body = re.sub(r'\{([^}]*)\}', r'\1', body); body = re.sub(r'@\d+;', '?', body).replace('!', '').replace("'", '')
    for seg in re.split(r'<[^>]*>', body):
        parts = re.split(r'([.,]+)', seg.strip().strip('.,')); ws = parts[0::2]; seps = parts[1::2]
        for i, w in enumerate(ws):
            if not re.fullmatch(r'[a-z]+', w): continue
            u = gl(w)
            for a, b in zip(u, u[1:]): PG[fol].append((a, b, 0))
            if i + 1 < len(ws) and re.fullmatch(r'[a-z]+', ws[i + 1]): PG[fol].append((u[-1], gl(ws[i + 1])[0], 2 if ',' in seps[i] else 1))
sel = lambda **w: [f for f in PG if all(hdr.get(f, {}).get('$' + k) == v for k, v in w.items())]
CELLS = {'A, hand 1': sel(L='A', H='1'), 'B, hands 2 and 3': sel(L='B', H='2') + sel(L='B', H='3'), 'B, hand 2': sel(L='B', H='2'), 'B, hand 3': sel(L='B', H='3')}
PAIRS = [('r', 'a'), ('s', 'a'), ('y', 'q'), ('y', 'l'), ('n', 'ch'), ('l', 'a'), ('r', 'o'), ('s', 'o')]
def counts(fs, X, Y):
    nX = w = ap = ad = 0
    for f in fs:
        for a, b, k in PG[f]:
            if a == X:
                nX += 1
                if b == Y: w += k == 0; ap += k == 1; ad += k == 2
    return nX, w, ap, ad
def stat(fs, X, Y):
    nX, w, ap, ad = counts(fs, X, Y); tot = w + ap + ad
    return dict(X_tokens=nX, within=w, across_plain=ap, across_doubtful=ad, P=round(tot / nX, 4) if nX else None, share_across=round((ap + ad) / tot, 3) if tot else None, share_of_across_doubtful=round(ad / (ap + ad), 3) if ap + ad else None)
res = {}; rowsout = []; rng = np.random.default_rng(31)
for X, Y in PAIRS:
    key = f'{Y} next after {X}'; res[key] = {c: stat(fs, X, Y) for c, fs in CELLS.items()}
    A, Bc = CELLS['A, hand 1'], CELLS['B, hands 2 and 3']; pa, pb = res[key]['A, hand 1']['P'], res[key]['B, hands 2 and 3']['P']
    per = {f: counts([f], X, Y) for f in A + Bc}; lr = []
    for _ in range(1000):
        ra = [A[i] for i in rng.integers(0, len(A), len(A))]; rb = [Bc[i] for i in rng.integers(0, len(Bc), len(Bc))]
        na = sum(per[f][0] for f in ra); ta = sum(sum(per[f][1:]) for f in ra); nb = sum(per[f][0] for f in rb); tb = sum(sum(per[f][1:]) for f in rb)
        if ta and tb and na and nb: lr.append(math.log((tb / nb) / (ta / na)))
    R = pb / pa if pa else float('inf'); se = float(np.std(lr)); L = math.log(R) if pa and pb else float('nan')
    read = 'MORE OF IT' if (R >= 1.5 and L >= 3 * se) else 'LESS OF IT' if (R <= 0.67 and L <= -3 * se) else 'SAME STREAM' if math.exp(abs(L) + 2 * se) < 1.5 else 'INCONCLUSIVE'
    res[key]['B against A'] = dict(R=round(R, 2), log_R=round(L, 3), se=round(se, 3), ratio=round(L / se, 1) if se else None, reading=read)
    for c in CELLS: v = res[key][c]; rowsout.append([key, c, v['X_tokens'], v['within'], v['across_plain'], v['across_doubtful'], v['P'], v['share_across'], v['share_of_across_doubtful']])
    print(f"{key:18s} A: P {100 * pa:5.2f}% (within {res[key]['A, hand 1']['within']}, across {res[key]['A, hand 1']['across_plain']}+{res[key]['A, hand 1']['across_doubtful']}) | B: P {100 * pb:5.2f}% (within {res[key]['B, hands 2 and 3']['within']}, across {res[key]['B, hands 2 and 3']['across_plain']}+{res[key]['B, hands 2 and 3']['across_doubtful']}) | R {R:.2f} (log {L:+.2f}, SE {se:.2f}) {read} | hand 2 P {100 * res[key]['B, hand 2']['P']:.2f}%, hand 3 P {100 * res[key]['B, hand 3']['P']:.2f}%")
os.makedirs('out/widths', exist_ok=True)
with open('out/widths/T13b_space_blind.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['pair', 'cell', 'X tokens with a next glyph', 'inside one vord', 'across a plain break', 'across a doubtful break', 'P(Y next | X)', 'share across a break', 'share of those breaks doubtful']); w.writerows(rowsout)
json.dump(res, open(OUT, 'w'), indent=1)
