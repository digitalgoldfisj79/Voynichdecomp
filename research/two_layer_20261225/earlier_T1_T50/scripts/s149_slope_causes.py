"""T26b (post hoc, descriptive): four counts that sort possible causes of the slope along herbal A's lines.   Usage: python3 -I s149_slope_causes.py"""
import sys, re, json, collections, importlib.util, numpy as np
src = open('scripts/s147_row_test.py').read().split("rg = np.random.default_rng(20262600")[0]; ns = {'__name__': 'R'}; sys.argv = ['x', 'real']; exec(compile(src, 's147', 'exec'), ns); herbalA, roles5, mi, U, measure, CODERS = ns['herbalA'], ns['roles5'], ns['mi'], ns['U'], ns['measure'], ns['CODERS']
rg = np.random.default_rng(20262670); A = [x for x in herbalA() if len(x[2]) >= 5]; NAMES = ['SECOND', 'EARLY', 'MIDDLE', 'LATE', 'PENULT']; OUT = {}
rows = [(li, roles5(len(ws))[i], len(U(ws[i])), U(ws[i])[0]) for li, (_, _, ws) in enumerate(A) for i in range(1, len(ws) - 1)]; line = np.array([r[0] for r in rows]); role = np.array([r[1] for r in rows]); ln = np.array([min(r[2], 7) for r in rows]); fl = {}; fg = np.array([fl.setdefault(r[3], len(fl)) for r in rows]); KF = len(fl)
order = np.argsort(line, kind='stable'); st = np.flatnonzero(np.r_[True, line[order][1:] != line[order][:-1]]); en = np.r_[st[1:], len(order)]
def shuf(v, within=None):
    o = v.copy()
    for a, b in zip(st, en):
        ix = order[a:b]
        if within is None: o[ix] = rg.permutation(o[ix])
        else:
            for g in np.unique(within[ix]): jx = ix[within[ix] == g]; o[jx] = rg.permutation(o[jx])
    return o
def z(obs, nl): return round(float(obs - np.mean(nl)), 5), round(float(np.std(nl, ddof=1)), 5), round(float((obs - np.mean(nl)) / np.std(nl, ddof=1)), 1)
# (a) length by role
a = z(mi(ln, role, 8, 5), [mi(shuf(ln), role, 8, 5) for _ in range(500)]); means = {NAMES[r]: round(float(np.mean([x[2] for x in rows if x[1] == r])), 2) for r in range(5)}; print('(a) vord length x role: %+.4f bits (null SD %.4f; %+.1f SD) | mean length by role' % a, means); OUT['a'] = dict(effect=a, means=means)
# (b) first glyph by role, vord length held
b0 = z(mi(fg, role, KF, 5), [mi(shuf(fg), role, KF, 5) for _ in range(500)]); b1 = z(mi(fg, role, KF, 5), [mi(shuf(fg, ln), role, KF, 5) for _ in range(500)]); print('(b) first glyph x role: %+.4f (%.4f; %+.1f SD) | with vord length held: %+.4f (%.4f; %+.1f SD)' % (b0 + b1)); OUT['b'] = dict(free=b0, length_held=b1)
# (c) anchoring
C = {}
for nm, lo, hi in (('lines of 5 to 7', 5, 7), ('lines of 8 or more', 8, 99)):
    sub = [ws for _, _, ws in A if lo <= len(ws) <= hi]; t = {}
    for lab, pick in (('from start, place 2..5', lambda ws, k: ws[k] if k < len(ws) - 1 else None), ('from end, place 2..5', lambda ws, k: ws[-1 - k] if k < len(ws) - 1 else None)):
        for g, test in (('ch/sh', lambda w: U(w)[0] in ('ch', 'sh')), ('d', lambda w: U(w)[0] == 'd')):
            t[f'{g} first, {lab}'] = [round(float(100 * np.mean([test(pick(ws, k)) for ws in sub if pick(ws, k) is not None])), 1) for k in (1, 2, 3, 4)]
    C[nm] = dict(lines=len(sub), **t); print('(c)', nm, len(sub), 'lines'); [print('     %-34s %s' % (k, v)) for k, v in t.items()]
OUT['c'] = C
# (d) doubtful spaces along the line (ZL3b: '.' certain, ',' doubtful), and R1 with doubtful spaces closed up
keep = sys.argv; sys.argv = ['x', 'none', '/dev/null', '400']; spec = importlib.util.spec_from_file_location('L', 'scripts/s26_order_ladder.py'); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L); hA = L.sections()['herbal A']; sys.argv = keep
LOC = re.compile(r'^<(f\w+?)\.(\w+),(.)(\w+)>\s*(.*)$'); lines = []
for raw in open('ext2/voynich-units/voynich_decipherment_repro_bundle/voynich_calibration_sources/ZL3b.txt', encoding='utf-8', errors='replace'):
    m = LOC.match(raw.rstrip('\n'))
    if not m or not m.group(4).startswith('P') or not re.match(r'f\d+[rv]', m.group(1)) or not hA(m.group(1)): continue
    body = re.sub(r'<![^>]*>', '', m.group(5)).replace('<%>', '').replace('<$>', ''); body = re.sub(r'\[([^:\]]*):[^\]]*\]', r'\1', body); body = re.sub(r'\{([^}]*)\}', r'\1', body); body = re.sub(r'@\d+;', '?', body).replace('!', '').replace("'", ''); body = re.sub(r'<[^>]*>', '.', body).strip('.,')
    parts = re.split(r'([.,]+)', body); ws = parts[0::2]; seps = [',' in s for s in parts[1::2]]
    if all(re.fullmatch(r'[a-z]+', w) for w in ws) and ws: lines.append((m.group(1), m.group(3) == '@', ws, seps))
print('(d) ZL3b herbal A lines read whole:', len(lines), '| spaces', sum(len(s) for _, _, _, s in lines), '| doubtful', sum(sum(s) for _, _, _, s in lines))
gap = collections.defaultdict(list)
for _, _, ws, seps in lines:
    n = len(ws)
    if n < 5: continue
    for i, d in enumerate(seps): gap['after the first vord' if i == 0 else 'before the last vord' if i == n - 2 else 'early' if (i - 1) / (n - 3) < 1 / 3 else 'middle' if (i - 1) / (n - 3) < 2 / 3 else 'late'].append(d)
D = {k: (round(100 * float(np.mean(v)), 1), len(v)) for k, v in gap.items()}; print('    doubtful share of spaces by place of the gap (%, n):', D)
plain = [(f, pf, ws) for f, pf, ws, _ in lines]; closed = []
for f, pf, ws, seps in lines:
    o = [ws[0]]
    for w, d in zip(ws[1:], seps):
        if d: o[-1] += w
        else: o.append(w)
    closed.append((f, pf, o))
r0 = measure(plain, CODERS['F'], rg, 300); r1 = measure(closed, CODERS['F'], rg, 300); print('    R1 first glyph, ZL3b all spaces kept: %+.4f (%.4f; %+.1f SD) | doubtful spaces closed up: %+.4f (%.4f; %+.1f SD)' % (r0['R1']['effect'], r0['R1']['null_sd'], r0['R1']['z'], r1['R1']['effect'], r1['R1']['null_sd'], r1['R1']['z']))
OUT['d'] = dict(share=D, kept=r0['R1'], closed=r1['R1'], lines=len(lines)); json.dump(OUT, open('work/s149_causes.json', 'w'), indent=1)
