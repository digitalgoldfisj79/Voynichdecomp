"""T28d: does the space or the content decide where a herbal A line stops?  Usage: python3 s163_who_stops.py   writes work/T28_who_stops.json"""
import json, re, sys, os, collections, difflib, numpy as np, statistics as st
os.chdir('/home/claude'); B = json.load(open('ext3/voynichstats_spaces/voynichese-boxes.json'))['folios']; rg = np.random.default_rng(2812)
src = open('scripts/s147_row_test.py').read().split("rg = np.random.default_rng(20262600")[0]; ns = {'__name__': 'R'}; sys.argv = ['x', 'real']; exec(compile(src, 's147', 'exec'), ns); U = ns['U']
def rows(layer):
    out = collections.OrderedDict(); [out.setdefault(pg, []).append((pf, ws)) for pg, pf, ws in ns['herbalA'](layer)]; return out
TT = rows('TTLI'); LINES = []; miss = 0
for pg, tl in TT.items():
    if pg not in B: miss += 1; continue
    bl = collections.OrderedDict()
    for x, y, w, h, ln, wd in B[pg]['boxes']: bl.setdefault(ln, []).append((x, w, y, h, wd))
    keys = list(bl); txt = [''.join(b[4] for b in sorted(bl[k])) for k in keys]; ref = [''.join(ws) for _, ws in tl]; last = {i for i in range(len(tl)) if i == len(tl) - 1 or tl[i + 1][0]}; j0 = 0
    for k, t in zip(keys, txt):                                                      # line up the box lines with the transcription lines, in order
        best = max(range(j0, min(len(ref), j0 + 4)), key=lambda j: difflib.SequenceMatcher(None, t, ref[j], autojunk=False).ratio(), default=None)
        if best is None or difflib.SequenceMatcher(None, t, ref[best], autojunk=False).ratio() < .5: continue
        j0 = best + 1; b = sorted(bl[k]); gaps = [b[i + 1][0] - (b[i][0] + b[i][1]) for i in range(len(b) - 1)]; LINES.append(dict(page=pg, line=k, last=best in last, n=len(b), L=b[0][0], R=b[-1][0] + b[-1][1], gaps=gaps, glyphs=sum(len(U(x[4])) for x in b)))
print('herbal A pages with boxes', len({l['page'] for l in LINES}), '| pages without', miss, '| lines', len(LINES), '| paragraph-last', sum(l['last'] for l in LINES))
norm = st.median(g for l in LINES for g in l['gaps'] if g > 0); CUT = 400
for l in LINES: l['G'] = sum(g - norm for g in l['gaps'] if g > CUT); l['T'] = l['R'] - l['L'] - l['G']
K = [l for l in LINES if not l['last'] and l['n'] >= 3]; pages = sorted({l['page'] for l in K}); print('ordinary gap', norm, '(page = 10,000) | lines used', len(K), '| with an interruption', sum(l['G'] > 0 for l in K), '| median interruption', st.median(l['G'] for l in K if l['G'] > 0))
P = {p: [l for l in K if l['page'] == p] for p in pages}
def slope(P, y, x='G'):
    sxy = sxx = 0.0
    for p, v in P.items() if isinstance(P, dict) else P:
        a = np.array([l[x] for l in v], float); b = np.array([l[y] for l in v], float); a = a - a.mean(); b = b - b.mean(); sxy += (a * b).sum(); sxx += (a * a).sum()
    return sxy / sxx if sxx else float('nan')
gw = st.median(l['T'] / l['glyphs'] for l in K if l['glyphs'])
for l in K: l['N'] = l['glyphs'] * gw
def boot(P, y, n=1000): ks = list(P.items()); return float(np.std([slope([ks[i] for i in rg.integers(0, len(ks), len(ks))], y) for _ in range(n)]))
OUT = {}
for y, nm in (('R', 'right end'), ('T', 'text width'), ('N', 'number of glyphs, as width'), ('L', 'left start')): OUT[nm] = (slope(P, y), boot(P, y)); print(f'slope of {nm:28s} on the interruption: {OUT[nm][0]:+.3f} (SE {OUT[nm][1]:.3f})')
def planted(kind):
    Q = {}
    for p, v in P.items():
        free = [l for l in v if l['G'] == 0]
        if not free or len(free) == len(v): continue
        Q[p] = []
        for l in v:
            m = dict(l)
            if l['G'] > 0: f = free[rg.integers(len(free))]; m['R'] = l['L'] + f['T'] + l['G'] if kind == 'content' else f['R']; m['T'] = m['R'] - m['L'] - m['G']
            Q[p].append(m)
    return slope(Q, 'R'), slope(Q, 'T'), len(Q)
for kind in ('content', 'space'): x = [planted(kind) for _ in range(200)]; OUT['planted ' + kind] = (float(np.mean([a[0] for a in x])), float(np.std([a[0] for a in x]))); print(f'planted "{kind} decides": right-end slope {np.mean([a[0] for a in x]):+.3f} (SD {np.std([a[0] for a in x]):.3f}), text-width slope {np.mean([a[1] for a in x]):+.3f}; pages used {x[0][2]}')
# evenness of the right edge
step = [abs(v[i]['R'] - v[i + 1]['R']) for v in P.values() for i in range(len(v) - 1)]; wid = st.median(l['R'] - l['L'] for l in K if l['G'] == 0); OUT['right-edge step'] = st.median(step) / wid; print(f'median step of the right edge between neighbouring lines {st.median(step):.0f} = {st.median(step) / wid:.1%} of a full line ({wid:.0f}); in uninterrupted neighbours {st.median(abs(v[i]["R"] - v[i + 1]["R"]) for v in P.values() for i in range(len(v) - 1) if v[i]["G"] == 0 and v[i + 1]["G"] == 0) / wid:.1%}')
print('by size of interruption: lines, right end minus the page mean of uninterrupted lines, glyphs as a share of the uninterrupted lines on the page')
for a, b in ((1, 800), (800, 1500), (1500, 2500), (2500, 9999)):
    d, r = [], []
    for v in P.values():
        fr = [l for l in v if l['G'] == 0]
        if len(fr) < 2: continue
        for l in v:
            if a <= l['G'] < b: d.append(l['R'] - np.mean([f['R'] for f in fr])); r.append(l['glyphs'] / np.mean([f['glyphs'] for f in fr]))
    if d: print(f'   {a / 100:.0f} to {b / 100:.0f}% of the page: {len(d):3d} lines, right end {np.mean(d) / 100:+.1f}% of the page, glyphs {np.mean(r):.2f}')
for cut in (300, 600):                                                               # threshold check
    for l in K: l['G2'] = sum(g - norm for g in l['gaps'] if g > cut)
    print(f'   threshold {cut / 100:.0f}% of the page: right-end slope {slope(P, "R", "G2"):+.3f}')
json.dump(OUT, open('work/T28_who_stops.json', 'w'), indent=1)
