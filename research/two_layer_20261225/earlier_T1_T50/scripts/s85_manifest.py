"""T14 step 2: blind manifest.  Every gap between two word boxes on one paragraph line of the 73 pages (space-gaps.json), geometry only, shuffled ids.
The key (vords, last/first glyph, ZL mark, hand, atlas width) is written to a separate file that the measuring script never opens.
Usage: python3 -I s85_manifest.py"""
import json, re, csv, random, pickle, collections
import numpy as np
D = 'ext3/voynichstats_spaces/'; G = json.load(open(D + 'space-gaps.json')); B = json.load(open(D + 'voynichese-boxes.json'))['folios']; PG = json.load(open('work/T14_pages.json'))
SL = json.load(open('ext/Voynichdecomp/voynich_transcriptions_slim.json'))['pages']; UNIT = re.compile(r'c[ktpf]h|ch|sh|[a-z]'); gl = lambda w: UNIT.findall(w)
from PIL import Image
rows = []; pages = {}
for f, p in PG.items():
    W, H = Image.open(f"ext3/yale_1700/{p['service']}.jpg").size; bx = B[f]['boxes']; per = [b[2] / len(b[5]) for b in bx if re.fullmatch(r'[a-z]+', b[5] or '') and len(b[5]) >= 3 and b[4] > 0]
    cw = float(np.median(per)) * W / 10000; pages[f] = dict(W=W, H=H, cw=round(cw, 3), hand=p['hand'], ill=p['ill'], service=p['service'])
    if f not in G['folios']: pages[f]['gaps'] = 0; pages[f]['ring'] = True; continue
    ngap = collections.Counter(bx[g[0]][4] for g in G['folios'][f]['gaps']); seen = collections.Counter()
    for g in G['folios'][f]['gaps']:
        l, r, x, y, w, h, w100, pct, band, mark = g; a, b = bx[l], bx[r]
        if a[4] != b[4] or a[4] <= 0: continue
        if 'P' not in ((SL.get(f, {}).get(str(a[4])) or {}).get('u') or ''): continue
        if not (re.fullmatch(r'[a-z]+', a[5] or '') and re.fullmatch(r'[a-z]+', b[5] or '')): continue
        s = lambda v, d: v * d / 10000; seen[a[4]] += 1
        rows.append(dict(geo=dict(service=p['service'], cw=round(cw, 3), lx0=s(a[0], W), ly0=s(a[1], H), lx1=s(a[0] + a[2], W), ly1=s(a[1] + a[3], H), rx0=s(b[0], W), ry0=s(b[1], H), rx1=s(b[0] + b[2], W), ry1=s(b[1] + b[3], H)),
                         key=dict(f=f, line=a[4], i=seen[a[4]], n=ngap[a[4]], L=a[5], R=b[5], lg=gl(a[5])[-1], fg=gl(b[5])[0], mark=mark, H=p['hand'], box_w=w100 / 100, pct=pct, box_page=(b[0] - a[0] - a[2]) * W / 10000 / cw)))
    pages[f]['gaps'] = sum(1 for r in rows if r['key']['f'] == f)
random.Random(20268801).shuffle(rows)
with open('work/T14_manifest_blind.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['id', 'service', 'cw', 'lx0', 'ly0', 'lx1', 'ly1', 'rx0', 'ry0', 'rx1', 'ry1'])
    for i, r in enumerate(rows): w.writerow([i] + [r['geo'][k] if k in ('service', 'cw') else round(r['geo'][k], 2) for k in ('service', 'cw', 'lx0', 'ly0', 'lx1', 'ly1', 'rx0', 'ry0', 'rx1', 'ry1')])
pickle.dump({i: r['key'] for i, r in enumerate(rows)}, open('work/T14_key.pkl', 'wb')); json.dump(pages, open('work/T14_pages_scale.json', 'w'), indent=0)
if __name__ == '__main__':
    K = [r['key'] for r in rows]; print('gaps in manifest', len(rows)); ct = collections.Counter((k['f'], k['fg']) for k in K if k['lg'] == 'r' and k['fg'] in 'ao')
    small = {f: (p['cw'], ct[(f, 'a')], ct[(f, 'o')]) for f, p in sorted(pages.items(), key=lambda kv: kv[1]['cw']) if p['cw'] < 13}; print('pages under 13 px a letter (px, a after -r, o after -r):', small)
    print('px a letter, all pages: min %.1f, quartiles %s, max %.1f' % (min(p['cw'] for p in pages.values()), [round(float(q), 1) for q in np.quantile([p['cw'] for p in pages.values()], [.25, .5, .75])], max(p['cw'] for p in pages.values())))
    print('a after -r', sum(k['lg'] == 'r' and k['fg'] == 'a' for k in K), '| o after -r', sum(k['lg'] == 'r' and k['fg'] == 'o' for k in K), '| a after -s', sum(k['lg'] == 's' and k['fg'] == 'a' for k in K), '| o after -s', sum(k['lg'] == 's' and k['fg'] == 'o' for k in K))
    print('marks', collections.Counter(k['mark'] for k in K), '| by hand', collections.Counter(k['H'] for k in K), '| pages with no straight gaps', [f for f, p in pages.items() if not p['gaps']])
    # the unit of the 12 December record: mean height of the two boxes.  Geometry only, no ink.
    for lg, lab in (('r', 'after -r'), ('s', 'after -s'), ('n', 'after -n')):
        o = {}
        for fg in 'ao': o[fg] = [((r['geo']['ly1'] - r['geo']['ly0']) + (r['geo']['ry1'] - r['geo']['ry0'])) / 2 / r['geo']['cw'] for r in rows if r['key']['lg'] == lg and r['key']['fg'] == fg]
        print(f"height unit of the record (mean of the two box heights, in page letter widths) {lab}: a- {np.median(o['a']):.2f}, o- {np.median(o['o']):.2f}, ratio {np.median(o['a']) / np.median(o['o']):.3f}")
