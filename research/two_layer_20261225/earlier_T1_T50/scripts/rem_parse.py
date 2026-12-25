"""ReM v2.1 TEI -> diplomatic word lines (primary line breaks ed=1), editorial <supplied> text dropped, t<N>_m<M> parts merged.
Selection by CorA-XML <time>. Usage: python3 -I rem_parse.py TEIDIR CORADIR TIMEPREFIX OUTPKL"""
import sys, os, re, glob, pickle
import xml.etree.ElementTree as ET
TEI = '{http://www.tei-c.org/ns/1.0}'
teidir, coradir, prefix, out = sys.argv[1:5]
def wtext(el):
    parts = [el.text or '']
    for ch in el:
        if ch.tag != TEI + 'supplied': parts.append(''.join(ch.itertext()))
        parts.append(ch.tail or '')
    return re.sub(r'\s+', '', ''.join(parts))
docs = []
for f in sorted(glob.glob(os.path.join(coradir, '*.xml'))):
    h = open(f, encoding='utf-8').read(6000); t = re.search(r'<time>([^<]*)</time>', h)
    if not t or not t.group(1).startswith(prefix): continue
    did = os.path.basename(f)[:-4]
    tree = ET.parse(os.path.join(teidir, did + '.xml')); body = tree.getroot().find(f'.//{TEI}body')
    lines, cur, last_tok = [], [], None
    for el in body.iter():
        if el.tag == TEI + 'lb' and el.get('ed') == '1':
            if cur: lines.append(cur); cur = []; last_tok = None
        elif el.tag == TEI + 'w':
            tok = re.match(r't(\d+)_m\d+', el.get('{http://www.w3.org/XML/1998/namespace}id', '') or '')
            tid = tok.group(1) if tok else None; s = wtext(el)
            if not s: continue
            if tid is not None and tid == last_tok and cur: cur[-1] += s
            else: cur.append(s)
            last_tok = tid
    if cur: lines.append(cur)
    g = re.search(r'<genre>([^<]*)</genre>', h); tt = re.search(r'<text-type>([^<]*)</text-type>', h)
    docs.append(dict(id=did, time=t.group(1), genre=g.group(1) if g else '', ttype=tt.group(1) if tt else '', lines=lines))
pickle.dump(docs, open(out, 'wb'))
print('docs', len(docs), 'lines', sum(len(d['lines']) for d in docs), 'raw tokens', sum(len(l) for d in docs for l in d['lines']))
