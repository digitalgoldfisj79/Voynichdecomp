"""T28 recipes one clause per line: medical, cookery and nature texts cut at the scribe's own points and strokes (layout only; no slope is computed here).
A mark next to a Roman numeral or a one-letter word is not a cut (points round figures and after abbreviations).  Usage: python3 -I s156_clauses.py"""
import re, pickle, statistics as st, unicodedata
from xml.etree import ElementTree as ET
SP = {'ꝯ': 'con', 'ꝑ': 'per', 'ꝓ': 'pro', 'ꝗ': 'quod', '⁊': 'et', 'ꝛ': 'r', 'ſ': 's', 'ʒ': 'z', 'Ʒ': 'z', 'ꝝ': 'rum', 'ꝫ': 'z', 'ꝰ': 'us', 'ı': 'i', 'þ': 'th'}
def clean(w):
    for a, b in SP.items(): w = w.replace(a, b)
    w = unicodedata.normalize('NFKD', w).lower(); return ''.join(c for c in w if c.isalpha())
MARK = set('./·,;:¶!?|∙•⸿'); num = lambda w: re.fullmatch(r'[ivxlcdmj]+', w) is not None or len(w) <= 1
def cut(stream):
    """stream of (word or '', has a mark after it): clauses between marks"""
    out, cur = [], []; n = len(stream)
    for i, (w, mk) in enumerate(stream):
        if w: cur.append(w)
        if mk and cur:
            nx = next((stream[k][0] for k in range(i + 1, min(n, i + 4)) if stream[k][0]), '')
            if not num(cur[-1]) and not num(nx or 'xx?'): out.append(cur); cur = []
    if cur: out.append(cur)
    return out
SRC = {'ReM M539': 'dl_rem/cx/ReM-v2.1_coraxml/cora-xml/M539.xml', 'ReM M302': 'dl_rem/cx/ReM-v2.1_coraxml/cora-xml/M302.xml', 'ReM M017': 'dl_rem/cx/ReM-v2.1_coraxml/cora-xml/M017.xml', 'ReF F120': 'dl_ref/ReF-v1.0.2/ref-mlu/F120.xml', 'ReF F137': 'dl_ref/ReF-v1.0.2/ref-mlu/F137.xml', 'ReF F116': 'dl_ref/ReF-v1.0.2/ref-mlu/F116.xml', 'ReF F001': 'dl_ref/ReF-v1.0.2/ref-mlu/F001.xml', 'ReF F088': 'dl_ref/ReF-v1.0.2/ref-rub/F088.xml'}
D = pickle.load(open('work/T28_texts.pkl', 'rb')); T, GR = D['T'], D['GEO_RAW']; OUT = {}
for k, p in SRC.items():
    stream = []
    for tk in ET.parse(p).getroot().iter('token'):
        for d in tk.findall('tok_dipl'):
            u = d.get('utf') or d.get('trans') or ''; w = clean(u); tail = re.sub(r'^.*[^\W\d_]', '', u.replace('=', ''), flags=re.S) if w else u; stream.append((w, any(c in MARK for c in tail)))
    OUT[k] = dict(title=T[k]['title'], date=T[k]['date'], lines=cut(stream))
def geo(pages):
    s = []
    for p, ls in pages:
        for l in ls:
            if l.startswith('Notes:'): break
            m = re.match(r'(\d+) (.*)$', l)
            if not m: continue
            t = re.sub(r'\|marg.*$', ' ', m.group(2)); t = re.sub(r'\[struck:[^\]]*\]|⟨[^⟩]*⟩', ' ', t); t = t.replace('(red ¶)', ' · '); t = re.sub(r'\([^)]*\)', ' ', t); t = re.sub(r'\[\?\]|\[\.\.\.\]', '', t).replace('[', '').replace(']', '').replace('°', '')
            for x in t.split(): w = clean(x); s.append((w, (not w and any(c in MARK for c in x)) or (bool(w) and x[-1] in MARK)))
    return s
OUT['GEO recipes, Latin'] = dict(title='Latin recipes, Georgenberg Hs. 150 ff. 164v-167v', date='15th c.', lines=cut(geo(GR['recipes']))); OUT['GEO treatise with recipes 1432'] = dict(title='De particularibus egritudinibus and medicines, Georgenberg Hs. 150 ff. 132r-163r', date='1432', lines=cut(geo(GR['treatise'])))
for k, v in OUT.items():
    L = v['lines']; n = [len(l) for l in L]; v['usable'] = sum(5 <= x <= 16 for x in n); print(f"{k:32s} clauses {len(L):5d} | median {st.median(n):4.1f} words | of 5 to 16 words {v['usable']:5d} | longer {sum(x > 16 for x in n):4d} | {v['title'][:50]}"); print('      e.g.', ' // '.join(' '.join(l) for l in L[60:66])[:230])
pickle.dump(OUT, open('work/T28_clauses.pkl', 'wb'))
