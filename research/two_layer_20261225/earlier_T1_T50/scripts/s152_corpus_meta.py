"""T28 catalogue: every German text on disk (ReF 1350-1650, ReM 1050-1350), with genre, date, medium and the manuscript's own lines; no slope figure is computed here.
Writes work/T28_ger_lines.pkl: {id: dict(meta, blocks=[[line, ...], ...])}, a line = list of graphical words (letters only kept), a block = one page or column in order.
Usage: python3 -I s152_corpus_meta.py"""
import re, os, glob, pickle, unicodedata, collections, sys
from xml.etree import ElementTree as ET
OUT = {}
def clean(w):
    """graphical word: lower case, marks above letters dropped, only letters kept; long s = s; empty if nothing but punctuation or figures"""
    w = w.replace('ſ', 's').replace('ʒ', 'z').replace('Ʒ', 'z').replace('ꝛ', 'r'); w = unicodedata.normalize('NFKD', w); return ''.join(c for c in w.lower() if c.isalpha())
def header(root):
    h = root.find('header'); d = {}
    if h is None: return d
    if len(h):
        for c in h: d[c.tag] = (c.text or '').strip()
    else:
        for l in (h.text or '').split('\n'):
            m = re.match(r'([a-z_\-]+): (.*)', l.strip())
            if m: d[m.group(1)] = m.group(2).strip()
    return d
def parse(path):
    root = ET.parse(path).getroot(); h = header(root); lay = root.find('layoutinfo'); pages, cols, lines = [], {}, {}
    for e in lay:
        if e.tag == 'page': pages.append((e.get('id'), e.get('range')))
        elif e.tag == 'column': cols[e.get('id')] = e.get('range')
        elif e.tag == 'line': lines[e.get('id')] = e.get('range')
    lid = list(lines); lix = {k: i for i, k in enumerate(lid)}; order, words = [], {}
    for tk in root.iter('token'):
        for d in tk.findall('tok_dipl'): order.append(d.get('id')); words[d.get('id')] = d.get('utf') or d.get('trans') or ''
    dix = {k: i for i, k in enumerate(order)}
    def span(r, ix):
        a, _, b = (r or '').partition('..'); b = b or a
        return (ix[a], ix[b]) if a in ix and b in ix else None
    blocks = []; cid = list(cols); cix = {k: i for i, k in enumerate(cid)}
    for pid, r in pages:
        s = span(r, cix)
        if s is None: continue
        for c in range(s[0], s[1] + 1):
            t = span(cols[cid[c]], lix)
            if t is None: continue
            blk = []
            for l in range(t[0], t[1] + 1):
                u = span(lines[lid[l]], dix)
                if u is None: continue
                ws = [clean(words[order[k]]) for k in range(u[0], u[1] + 1)]; ws = [w for w in ws if w]
                if ws: blk.append(ws)
            if blk: blocks.append(blk)
    return h, blocks
for corp, pat in (('ReF', 'dl_ref/ReF-v1.0.2/ref-mlu/*.xml'), ('ReF', 'dl_ref/ReF-v1.0.2/ref-rub/*.xml'), ('ReM', 'dl_rem/cx/ReM-v2.1_coraxml/cora-xml/*.xml')):
    for p in sorted(glob.glob(pat)):
        try: h, b = parse(p)
        except Exception as e: print('FAILED', p, repr(e)[:120]); continue
        k = os.path.basename(p)[:-4]; ch = ET.parse(p).getroot().find('cora-header'); name = h.get('title') or h.get('text') or (ch.get('name') if ch is not None else '')
        OUT[k] = dict(corpus=corp, name=name, genre=h.get('genre', ''), medium=h.get('medium', ''), time=h.get('time', ''), date=h.get('date', ''), texttype=h.get('text-type', ''), topic=h.get('topic', ''), area=h.get('language-area', ''), ref=h.get('reference', ''), edition=h.get('edition', '')[:120], blocks=b)
pickle.dump(OUT, open('work/T28_ger_lines.pkl', 'wb')); print('texts', len(OUT)); c = collections.Counter((v['corpus'], v['genre'], v['medium'], v['time']) for v in OUT.values())
for k, n in sorted(c.items()): print(k, n)
