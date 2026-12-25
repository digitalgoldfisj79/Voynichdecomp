"""T13 step 0: tie every word break of the site's ZLZI text (slim JSON, t['ZLZI']) to its measured gap in the Voynich Stats space atlas
(space-text.json), with page hand / language from the ZL3b headers.  Also builds the inside-word gap table (space-inner.json + word boxes).
Writes work/s76_breaks.pkl.  Prints alignment counts only: no width by glyph contact is printed here.
Usage: python3 -I s76_atlas_join.py"""
import json, re, pickle, collections
D = 'ext3/voynichstats_spaces/'; Z = 'ext2/voynich-units/voynich_decipherment_repro_bundle/voynich_calibration_sources/ZL3b.txt'
T = json.load(open(D + 'space-text.json')); G = json.load(open(D + 'space-gaps.json')); I = json.load(open(D + 'space-inner.json')); B = json.load(open(D + 'voynichese-boxes.json'))
S = json.load(open('ext/Voynichdecomp/voynich_transcriptions_slim.json'))['pages']
HDR = re.compile(r'^<(f\w+)>\s+<!\s*(.*?)>'); hdr = {}
for raw in open(Z, encoding='utf-8', errors='replace'):
    h = HDR.match(raw)
    if h: hdr[h.group(1)] = dict(x.split('=', 1) for x in h.group(2).split() if '=' in x)
UNIT = re.compile(r'c[ktpf]h|ch|sh|[a-z]')
def words(f, ln, layer='ZLZI'):
    r = S.get(f, {}).get(ln); t = (r or {}).get('t', {}).get(layer)
    return (t.split() if t else None), (r or {}).get('u')
rows = []; stat = collections.Counter(); bad = []
for f, lines in T['folios'].items():
    for ln, ents in lines.items():
        w, u = words(f, ln)
        if w is None: stat['no ZLZI line'] += 1; continue
        if len(w) - 1 != len(ents): stat['count mismatch'] += 1; bad.append((f, ln, len(w), len(ents))); continue
        stat['lines ok'] += 1
        for i, e in enumerate(ents):
            kind, w100, pct, band, mark = e[:5]
            rows.append(dict(f=f, ln=int(ln), i=i, L=w[i], R=w[i + 1], kind=kind, w=w100 / 100, pct=pct, band=band, mark=mark, u=u or '',
                             atlas_scribe=(G['folios'].get(f) or {}).get('scribe'), H=hdr.get(f, {}).get('$H'), Lang=hdr.get(f, {}).get('$L'), Ill=hdr.get(f, {}).get('$I')))
print('lines', dict(stat), '| breaks', len(rows), '| first mismatches', bad[:5])
print('kinds', collections.Counter(r['kind'] for r in rows)); print('marks', collections.Counter(r['mark'] for r in rows))
print('unit types', collections.Counter((r['u'] or '?')[1:2] for r in rows).most_common(8))
print('hand x atlas scribe', collections.Counter((r['H'], r['atlas_scribe']) for r in rows).most_common(12))
print('language x hand (paragraph breaks, measured kinds 0-3)', collections.Counter((r['Lang'], r['H']) for r in rows if 'P' in r['u'] and r['kind'] < 4).most_common(12))
clean = sum(1 for r in rows if re.fullmatch(r'[a-z]+', r['L']) and re.fullmatch(r'[a-z]+', r['R'])); print('breaks with two plain-letter vords', clean)
# inside-word gaps: [box, after_glyph (character index in the box reading), x, y, w, h, width100]
inner = []; oob = 0; nb = 0
for f, ents in I['folios'].items():
    bx = B['folios'][f]['boxes']; seen = set()
    for e in ents:
        wd = bx[e[0]][5]; seen.add(e[0])
        if e[1] + 1 >= len(wd): oob += 1; continue
        inner.append(dict(f=f, box=e[0], word=wd, i=e[1], a=wd[e[1]], b=wd[e[1] + 1], w=e[6] / 100, line=bx[e[0]][4], H=hdr.get(f, {}).get('$H'), Lang=hdr.get(f, {}).get('$L'), atlas_scribe=(G['folios'].get(f) or {}).get('scribe')))
    nb += len(seen)
print('inside-word entries', len(inner), 'index beyond the box reading', oob, 'boxes with at least one entry', nb)
# does a ZL break that falls inside one box (kind 1) carry the same width as the inner entry at that character?  (checks the character indexing)
byline = collections.defaultdict(list)
for f, p in B['folios'].items():
    for bi, b in enumerate(p['boxes']): byline[(f, b[4])].append((bi, b[5]))
inn = {(r['f'], r['box'], r['i']): r['w'] for r in inner}; hit = miss = 0
for r in rows:
    if r['kind'] != 1: continue
    for bi, wd in byline.get((r['f'], r['ln']), []):
        if wd.startswith(r['L'] + r['R']) or (r['L'] + r['R']) in wd:
            k = wd.find(r['L'] + r['R']) + len(r['L']) - 1; v = inn.get((r['f'], bi, k))
            if v is not None and abs(v - r['w']) < 1e-9: hit += 1
            else: miss += 1
            break
print('kind-1 breaks whose width equals the inner entry at that character index:', hit, 'not equal or not found:', miss)
pickle.dump(dict(rows=rows, inner=inner, hdr=hdr, scribes=G['scribes'], cuts=G['cuts']), open('work/s76_breaks.pkl', 'wb'))
