"""T28b: which words are broken over a line end (ReF and ReM: two parts of one token on two lines).  Writes work/T28_broken.pkl: {text id: blocks of (words, last word runs on into the next line)}; the parts are rejoined on the upper line.
Usage: python3 -I s160_broken.py"""
import re, os, pickle, unicodedata, json
from xml.etree import ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
src = open('/home/claude/scripts/s152_corpus_meta.py').read(); ns = {}; exec(src.split("def header(root)")[0], ns); clean = ns['clean']; os.chdir('/home/claude')
def path(k):
    c, i = k.split(' ', 1)
    for p in ((f'dl_ref/ReF-v1.0.2/ref-mlu/{i}.xml', f'dl_ref/ReF-v1.0.2/ref-rub/{i}.xml') if c == 'ReF' else (f'dl_rem/cx/ReM-v2.1_coraxml/cora-xml/{i}.xml',)):
        if os.path.exists(p): return p
def one(k):
    root = ET.parse(path(k)).getroot(); lay = root.find('layoutinfo'); pages, cols, lines = [], {}, {}
    for e in lay:
        if e.tag == 'page': pages.append(e.get('range'))
        elif e.tag == 'column': cols[e.get('id')] = e.get('range')
        elif e.tag == 'line': lines[e.get('id')] = e.get('range')
    order, words, tok = [], {}, {}
    for t, tk in enumerate(root.iter('token')):
        for d in tk.findall('tok_dipl'): order.append(d.get('id')); words[d.get('id')] = d.get('utf') or d.get('trans') or ''; tok[d.get('id')] = t
    dix = {x: i for i, x in enumerate(order)}; lid = list(lines); lix = {x: i for i, x in enumerate(lid)}; cid = list(cols); cix = {x: i for i, x in enumerate(cid)}
    def span(r, ix):
        a, _, b = (r or '').partition('..'); b = b or a; return (ix[a], ix[b]) if a in ix and b in ix else None
    out = []
    for r in pages:
        s = span(r, cix)
        if s is None: continue
        for c in range(s[0], s[1] + 1):
            t = span(cols[cid[c]], lix)
            if t is None: continue
            blk = []
            for l in range(t[0], t[1] + 1):
                u = span(lines[lid[l]], dix)
                if u is None: continue
                ws = [(clean(words[order[i]]), tok[order[i]]) for i in range(u[0], u[1] + 1)]; ws = [w for w in ws if w[0]]
                if ws: blk.append(ws)
            for i in range(len(blk) - 1):                                         # rejoin a word broken over the line end
                if blk[i] and blk[i + 1] and blk[i][-1][1] == blk[i + 1][0][1]: blk[i][-1] = (blk[i][-1][0] + blk[i + 1][0][0], blk[i][-1][1]); blk[i + 1] = blk[i + 1][1:]
            blk = [[w for w, _ in ws] for ws in blk if ws]
            if blk: out.append(blk)
    return k, out
if __name__ == '__main__':
    R = json.load(open('work/T28_slopes.json')); ids = [o['text'] for o in R if o.get('corpus') in ('ReF', 'ReM') and '|' not in o['text']]
    with ProcessPoolExecutor(2) as ex: B = dict(ex.map(one, ids, chunksize=2))
    pickle.dump(B, open('work/T28_broken.pkl', 'wb')); print('texts', len(B))
