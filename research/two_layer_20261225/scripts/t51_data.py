"""T51 data loader (fresh code, 23 Dec 2026). Reads Ed's slim transliteration file only."""
import json, re, collections
SLIM = '/home/claude/digitalgoldfisj79/voynichdecomp/voynich_transcriptions_slim.json'
# 27 language B herbal pages, as listed by sheet in the old log (T41). A page list, not a statistic.
HB = [f'f{n}{s}' for n in (26, 31, 33, 34, 39, 40, 41, 43, 46, 48, 50, 55) for s in 'rv'] + ['f57r', 'f66r', 'f66v']
BATH = [f'f{n}{s}' for n in range(75, 85) for s in 'rv']
def fkey(f):
    m = re.match(r'f(\d+)([rv])(\d*)', f); return (int(m.group(1)), m.group(2), int(m.group(3) or 0))
def herbal_all(pages):
    out = []
    for f in pages:
        m = re.match(r'f(\d+)([rv])$', f)
        if m and ((1 <= int(m.group(1)) <= 57 and f != 'f57v') or int(m.group(1)) in (65, 66)): out.append(f)
    return sorted(out, key=fkey)
GL = re.compile(r'cth|ckh|cph|cfh|ch|sh|.')
def glyphs(w): return GL.findall(w)
def load(reader='ZLZB', folios=HB, unit='char'):
    """-> list of pages; page = list of lines; line = list of vord lengths. Only [a-z]+ vords kept."""
    d = json.load(open(SLIM))['pages']; P = []
    for f in sorted([x for x in folios if x in d], key=fkey):
        pg = []
        for ln in sorted(d[f], key=lambda k: (int(re.sub(r'\D', '', k) or 0), k)):
            t = d[f][ln]['t'].get(reader, '')
            ws = [w for w in re.split(r'[.\s,]+', t) if re.fullmatch(r'[a-z]+', w)]
            if ws: pg.append([len(w) if unit == 'char' else len(glyphs(w)) for w in ws])
        if pg: P.append(pg)
    return P
if __name__ == '__main__':
    d = json.load(open(SLIM))['pages']
    for name, fol in (('HB', HB), ('herbal all', herbal_all(d)), ('herbal A = all minus HB', [f for f in herbal_all(d) if f not in HB]), ('bathing', BATH)):
        for r in ('ZLZB', 'TTLI'):
            P = load(r, fol); print(name, r, 'pages', len(P), 'lines', sum(len(p) for p in P), 'vords', sum(len(l) for p in P for l in p))
    f = 'f33r'; k = sorted(d[f], key=lambda k: int(re.sub(r'\D', '', k) or 0))[1]
    print('sample', f, k, d[f][k].get('u'), {r: d[f][k]['t'].get(r, '')[:70] for r in ('ZLZB', 'TTLI')})
    print('odd chars ZLZB on HB:', collections.Counter(c for f in HB for l in d[f].values() for c in l['t'].get('ZLZB', '') if not c.isalpha()).most_common(6))
