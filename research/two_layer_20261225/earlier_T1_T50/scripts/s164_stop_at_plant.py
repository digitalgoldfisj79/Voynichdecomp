"""T28d check of the design: on pages with interrupted lines, where do the uninterrupted neighbours stop?  Also the evenness of right edges in Nuremberg prose, measured from the page XML.  Usage: python3 s164_stop_at_plant.py"""
import collections, statistics as st, numpy as np, glob, re, os, json, math
src = open('/home/claude/scripts/s163_who_stops.py').read().split("OUT = {}")[0]; import contextlib, io
buf = io.StringIO()
with contextlib.redirect_stdout(buf): exec(compile(src, 's163', 'exec'), globals())
res = collections.Counter(); n = 0; glyph = collections.defaultdict(list)
for p, v in P.items():
    boxes = collections.defaultdict(list)
    for x, y, w, h, ln, wd in B[p]['boxes']: boxes[ln].append((x, w))
    full = [l for l in v if l['G'] == 0]
    for i, l in enumerate(v):
        if l['G'] > 0: continue
        nb = [v[j] for j in (i - 1, i + 1) if 0 <= j < len(v) and v[j]['G'] > 0]
        if not nb: continue
        b = sorted(boxes[nb[0]['line']]); g = max(((b[k + 1][0] - b[k][0] - b[k][1], b[k][0] + b[k][1], b[k + 1][0]) for k in range(len(b) - 1))); lo, hi = g[1], g[2]; n += 1
        k = 'stops before or at the plant' if l['R'] <= hi - 0.25 * (hi - lo) else 'runs on past where the plant is in the next line'; res[k] += 1; glyph[k].append(l['glyphs'] / nb[0]['glyphs'])
print('uninterrupted lines next to an interrupted one:', n, dict(res)); [print(f'   {k}: glyphs against the interrupted neighbour, median {st.median(x):.2f}') for k, x in glyph.items()]
# right-edge evenness: herbal A against Nuremberg prose (page XML, baselines or outlines of the lines)
from xml.etree import ElementTree as ET
NS = '{http://schema.primaresearch.org/PAGE/gts/pagecontent/2013-07-15}'; S = []; Lt = []
for band in ('Band2', 'Band3', 'Band4', 'Band5'):
    for f in sorted(glob.glob(f'/home/claude/dl_nlb/x/nuremberg_letterbooks/diplomatic-regularised/{band}/*.xml'))[:400]:
        for reg in ET.parse(f).getroot().iter(NS + 'TextRegion'):
            L = []
            for tl in reg.findall(NS + 'TextLine'):
                bl = tl.find(NS + 'Baseline'); co = tl.find(NS + 'Coords'); pts = (bl if bl is not None and bl.get('points') else co)
                te = tl.find(NS + 'TextEquiv'); t = ''.join(te.find(NS + 'Unicode').itertext()) if te is not None and te.find(NS + 'Unicode') is not None else ''
                if pts is None or not pts.get('points'): continue
                xs = [int(float(q.split(',')[0])) for q in pts.get('points').split()]; L.append((min(xs), max(xs), len(re.sub(r'\W', '', t))))
            L = [l for l in L if l[2] >= 8]
            if len(L) < 6: continue
            w = st.median(r - l for l, r, _ in L); body = L[1:-1]
            S += [abs(body[i][1] - body[i + 1][1]) / w for i in range(len(body) - 1)]; Lt += [math.exp(abs(math.log(body[i][2] / body[i + 1][2]))) - 1 for i in range(len(body) - 1)]
print(f'Nuremberg prose: neighbouring pairs {len(S)}; right edge step, median {st.median(S):.1%} of a line; letters per line step, median {st.median(Lt):.1%}')
step = [abs(v[i]['R'] - v[i + 1]['R']) for v in P.values() for i in range(len(v) - 1)]; wid = st.median(l['R'] - l['L'] for l in K if l['G'] == 0); g = [math.exp(abs(math.log(v[i]['glyphs'] / v[i + 1]['glyphs']))) - 1 for v in P.values() for i in range(len(v) - 1)]
pw = [abs(v[i]['R'] - v[i + 1]['R']) / st.median(l['R'] - l['L'] for l in v) for v in P.values() for i in range(len(v) - 1)]
print(f'herbal A: pairs {len(step)}; right edge step, median {st.median(pw):.1%} of the page\'s own line; glyphs per line step, median {st.median(g):.1%}')
far = {d: st.median(abs(v[i]['R'] - v[i + d]['R']) / st.median(l['R'] - l['L'] for l in v) for v in P.values() for i in range(len(v) - d)) for d in (1, 2, 3, 5)}; print('herbal A right-edge step by distance in lines:', {k: f'{x:.1%}' for k, x in far.items()})
