"""T13 bounds (registered after the first phase2 results; order disclosed in the log).  Uses the frozen compare() of s77_widths.py unchanged.
A: minimal pairs ar/al against or/ol after the same last glyph.  B: box-source words with the file's local width and with a page-level width.
C: power extension.  Usage: python3 -I s79_width_bounds.py OUTJSON"""
import sys, re, json, pickle, collections, csv
import numpy as np
OUT = sys.argv[1]; src = open('scripts/s77_widths.py').read().split("\nif MODE == 'phase1':")[0].replace("MODE, OUT = sys.argv[1], sys.argv[2]", "MODE = 'bounds'")
exec(src)            # rows, ok, CELL, compare, show, P10, inner, gl, P
res = {}; MAIN = 'B, hands 2 and 3'
# ---------------- A: minimal pairs
print('A. minimal pairs (right-hand vord ar or al against or or ol)')
for cell in (MAIN, 'B, hand 2', 'B, hand 3', 'A, hand 1'):
    S = [r for r in ok if CELL[cell](r)]; res.setdefault('A', {})[cell] = {}
    for lg in ('r', 's', 'l', 'y', 'n', 'd', 'o', 'm'):
        for nm, cs, ms in (('ar or al against or or ol', ('ar', 'al'), ('or', 'ol')), ('ar against or', ('ar',), ('or',)), ('al against ol', ('al',), ('ol',))):
            c = [r for r in S if r['lg'] == lg and r['R'] in cs]; m = [r for r in S if r['lg'] == lg and r['R'] in ms]
            if len(c) < 20 or len(m) < 20: continue
            r = compare(c, m, 9); res['A'][cell][f'after -{lg}: {nm}'] = r
            if cell in (MAIN, 'A, hand 1') or lg == 'r': show(f'{cell} | after -{lg}: {nm}', r)
# ---------------- B: box-source words, local and page-level widths
D = 'ext3/voynichstats_spaces/'; G = json.load(open(D + 'space-gaps.json')); BX = json.load(open(D + 'voynichese-boxes.json')); SL = json.load(open('ext/Voynichdecomp/voynich_transcriptions_slim.json'))['pages']; hdr = P['hdr']
grow = []; chk = []
for f, pg in G['folios'].items():
    bx = BX['folios'][f]['boxes']; per = [b[2] / len(b[5]) for b in bx if re.fullmatch(r'[a-z]+', b[5] or '') and len(b[5]) >= 3 and b[4] > 0]
    if not per: continue
    cwp = float(np.median(per))
    for g in pg['gaps']:
        l, r_, x, y, w, h, w100, pct, band, mark = g; bl, br = bx[l], bx[r_]
        if not (re.fullmatch(r'[a-z]+', bl[5] or '') and re.fullmatch(r'[a-z]+', br[5] or '')): continue
        u = (SL.get(f, {}).get(str(bl[4])) or {}).get('u') or ''
        if 'P' not in u: continue
        gap = br[0] - (bl[0] + bl[2]); loc = (bl[2] / len(bl[5]) + br[2] / len(br[5])) / 2; chk.append(abs(100 * gap / loc - w100) <= 3)
        grow.append(dict(f=f, L=bl[5], R=br[5], lg=gl(bl[5])[-1], fg=gl(br[5])[0], kind=0, pct=pct, mark=mark, atlas_scribe=pg['scribe'], H=hdr.get(f, {}).get('$H'), Lang=hdr.get(f, {}).get('$L'), w_local=w100 / 100, w_page=gap / cwp))
print(f'B. box-source gaps in paragraph lines: {len(grow)}; file width reproduced from the boxes (within 0.03) in {100 * np.mean(chk):.1f}% of them')
res['B'] = {'gaps': len(grow), 'file_width_reproduced_share': round(float(np.mean(chk)), 4)}
for cell in (MAIN, 'A, hand 1'):
    S = [r for r in grow if CELL[cell](r)]
    for unit in ('w_local', 'w_page'):
        cut = float(np.quantile([r[unit] for r in S], 0.10))
        for r in S: r['v'] = r[unit]; r['tight'] = int(r[unit] < cut)
        for nm, lg, fg, comp in (('a after -r against o after -r', 'r', 'a', 'o'), ('a after -s against o after -s', 's', 'a', 'o')):
            c = [dict(r) for r in S if r['lg'] == lg and r['fg'] == fg]; m = [dict(r) for r in S if r['lg'] == lg and r['fg'] == comp]
            if len(c) < 20 or len(m) < 20: continue
            k = f"{cell} | {nm} | {'local character width' if unit == 'w_local' else 'page character width'}"; res['B'][k] = compare(c, m, 10); show(k, res['B'][k])
# ---------------- C: power extension
exec("TARGETS = [('a after -r', 'r', 'a', 'o'), ('a after -s', 's', 'a', 'o')]"); rng = np.random.default_rng(29); inn_all = np.array([x['w'] for x in inner]); res['C'] = {}
for name, lg, fg, comp in TARGETS:
    S = [r for r in ok if CELL[MAIN](r)]; c = [r for r in S if r['lg'] == lg and r['fg'] == fg]; m = [r for r in S if r['lg'] == lg and r['fg'] == comp]; n = len(c); res['C'][name] = {}
    for fr in (0.25, 0.30, 0.40, 0.50):
        fire = 0
        for d in range(60):
            smp = [dict(m[i]) for i in rng.integers(0, len(m), n)]
            for x in smp:
                if rng.random() < fr: x['v'] = float(rng.choice(inn_all)); x['tight'] = int(x['v'] < P10.get(x['atlas_scribe'] or 'all', P10['all']))
            fire += int(compare(smp, m, 200 + d, B=200)['reading'] == 'NARROW')
        res['C'][name][f'{int(100 * fr)}%'] = round(fire / 60, 2)
    print('C. power |', name, 'n', n, res['C'][name])
# ---------------- descriptive: a after -r by vord
S = [r for r in ok if CELL[MAIN](r) and r['lg'] == 'r']; res['descriptive'] = {}
for label, key, sel in (('a after -r by right-hand vord', 'R', lambda r: r['fg'] == 'a'), ('o after -r by right-hand vord', 'R', lambda r: r['fg'] == 'o'), ('a after -r by left-hand vord', 'L', lambda r: r['fg'] == 'a'), ('o after -r by left-hand vord', 'L', lambda r: r['fg'] == 'o')):
    t = collections.defaultdict(list)
    for r in S:
        if sel(r): t[r[key]].append(r['v'])
    res['descriptive'][label] = {k: dict(n=len(v), median=round(float(np.median(v)), 2)) for k, v in sorted(t.items(), key=lambda kv: -len(kv[1])) if len(v) >= 20}
    print(' ', label, {k: (v['n'], v['median']) for k, v in res['descriptive'][label].items()})
json.dump(res, open(OUT, 'w'), indent=1)
