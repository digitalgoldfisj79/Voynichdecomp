"""T28 text loader and layout pass (no slope figure is computed here).
Texts: Georgenberg Hs. 150 (Ed's Drive; read by Claude from the images, not collated by a person), Enikel ONB Cod. 2921 of 1397, Middle Dutch verse witnesses, De Balneis (Ed's Supabase),
ReF and ReM (on disk), Nuremberg Letterbooks 2 to 5 (on disk).  Each text = blocks of lines of graphical words; letters only, lower case.
Rhyme index = share of neighbouring lines whose last words share their last two letters, minus the same share for lines paired at random in the text: high only when a line of the page is a line of verse.
Usage: python3 -I s153_texts.py   writes work/T28_texts.pkl and out/period_slope/T28_texts.csv"""
import re, json, pickle, glob, os, random, collections, statistics as st, unicodedata, csv
from xml.etree import ElementTree as ET
SPECIAL = {'ꝯ': 'con', 'ꝑ': 'per', 'ꝓ': 'pro', 'ꝗ': 'quod', '⁊': 'et', 'ꝛ': 'r', 'ſ': 's', 'ʒ': 'z', 'Ʒ': 'z', 'ꝝ': 'rum', 'ꝫ': 'z', 'ꝰ': 'us', 'ı': 'i', 'ƚ': 'l', 'ꝉ': 'l', 'ꝙ': 'quod', 'ꝭ': 'is', 'þ': 'th'}
def clean(w):
    for a, b in SPECIAL.items(): w = w.replace(a, b)
    w = unicodedata.normalize('NFKD', w).lower(); return ''.join(c for c in w if c.isalpha())
T = {}
def add(key, blocks, **meta):
    b2 = [[l for l in b if l] for b in blocks]; b2 = [b for b in b2 if b]; T[key] = dict(blocks=b2, **meta)
# ------------------------------------------------------------------ Georgenberg
raw = open('dl_lib/georgenberg_hs150.md', encoding='utf-8').read().split('\n'); pages = collections.OrderedDict(); cur = None
for l in raw:
    m = re.match(r'# (\d{3}[a-z]?[rv])\b', l)
    if m: cur = m.group(1); pages.setdefault(cur, []); continue
    if l.startswith('# '): cur = None
    if cur: pages[cur].append(l)
def g_line(t):
    t = re.sub(r'\|marg.*$', ' ', t); t = re.sub(r'\[struck:[^\]]*\]', ' ', t); t = re.sub(r'⟨[^⟩]*⟩', ' ', t); t = re.sub(r'\([^)]*\)', ' ', t); t = re.sub(r'\[\?\]|\[\.\.\.\]', '', t); t = t.replace('[', '').replace(']', '').replace('°', '')
    return [clean(x) for x in re.split(r'\s+', t) if clean(x)]
def g_page(p, start=None, stop=None):
    """numbered lines of a page, per column; start/stop = pick the part of the page after/before a marker pattern"""
    cols = [[]]; on = start is None
    for l in pages.get(p, []):
        if start and re.search(start, l): on = True; continue
        if stop and on and re.search(stop, l): break
        if re.match(r'Col\. [ab]', l): cols.append([]); continue
        if l.startswith('Notes:'): break
        m = re.match(r'(\d+) (.*)$', l)
        if m and on: cols[-1].append(g_line(m.group(2)))
    return [c for c in cols if c]
def rng(a, b): ks = list(pages); return ks[ks.index(a):ks.index(b) + 1]
macer = [c for p in rng('018r', '047v') for c in g_page(p)]; add('GEO Macer, verse herbal', macer, corpus='Georgenberg', kind='verse', layout='one verse per line', lang='Latin', date='1418', title='Macer floridus, Georgenberg Hs. 150 ff. 18r-47v, scribe Judocus')
pr1 = [c for p in rng('048v', '064v') for c in g_page(p)]; add('GEO Judocus prose 1418', [b for b in pr1], corpus='Georgenberg', kind='prose', layout='running prose', lang='Latin', date='1418', title='Dicta de herbis and Arnaldus Regimen sanitatis, Georgenberg Hs. 150 ff. 48v-64v')
pr2 = [c for p in rng('169r', '187v') for c in g_page(p)]; add('GEO Judocus prose 1425', pr2, corpus='Georgenberg', kind='prose', layout='running prose', lang='Latin', date='1425', title='Plague treatises, Georgenberg Hs. 150 ff. 169r-187v')
pr3 = [c for p in rng('067r', '163r') for c in g_page(p)]; add('GEO two-column prose 1432', pr3, corpus='Georgenberg', kind='prose', layout='running prose', lang='Latin', date='1432', title='Medical treatises in two columns, Georgenberg Hs. 150 ff. 67r-163r')
GEO_RAW = {'recipes': [(p, pages[p]) for p in rng('164v', '167v')], 'treatise': [(p, pages[p]) for p in rng('132r', '163r')]}
# ------------------------------------------------------------------ Supabase bundle
B = json.load(open('dl_lib/supabase_bundle.json'))
add('ENI Enikel Weltchronik 1397', [[[clean(w) for w in l.split() if clean(w)] for l in p['text'].split('\n')] for p in B['enikel']], corpus='Enikel', kind='verse', layout='', lang='German', date='1397', title='Jans Enikel, Weltchronik, ONB Cod. 2921, 1397')
add('BAL De Balneis', [[[clean(w) for w in re.sub(r'^\s*\d+\s+', '', l).split() if clean(w)] for l in s['text'].replace('\r', '').split('\n')] for s in B['balneis'] if s['text']], corpus='De Balneis', kind='verse', layout='one verse per line', lang='Latin', date='edition', title='Peter of Eboli, De Balneis Puteolanis (edited text, verse lines)')
for d in B['dutch']:
    L = []
    for l in (d['text'] or '').split('\n'):
        m = re.match(r'(\S+?_\S+)\s+(.*)$', l.strip())
        if m: L.append([clean(w) for w in m.group(2).split() if clean(w)])
    add(f"DUT {d['corpus']} {d['witness']}", [L], corpus='Dutch ' + d['corpus'], kind='verse', layout='', lang='Dutch', date='13th-15th c. witness', title=f"{d['corpus']}, witness {d['witness']}")
# ------------------------------------------------------------------ German corpora on disk
G = pickle.load(open('work/T28_ger_lines.pkl', 'rb'))
for k, v in G.items(): add(f"{v['corpus']} {k}", v['blocks'], corpus=v['corpus'], kind={'V': 'verse', 'P': 'prose', 'U': 'charter', 'PV': 'mixed'}.get(v['genre'], v['genre'] or '-'), layout='', lang='German', date=v['time'], title=v['name'], medium=v['medium'], texttype=v['texttype'], topic=v['topic'])
# ------------------------------------------------------------------ Nuremberg letterbooks (page XML, one file per letter; the scribe's own lines)
NS = '{http://schema.primaresearch.org/PAGE/gts/pagecontent/2013-07-15}'
for band in ('Band2', 'Band3', 'Band4', 'Band5'):
    blocks = []
    for p in sorted(glob.glob(f'dl_nlb/x/nuremberg_letterbooks/diplomatic-regularised/{band}/*.xml'), key=lambda x: int(re.sub(r'\D', '', os.path.basename(x)) or 0)):
        root = ET.parse(p).getroot()
        for reg in root.iter(NS + 'TextRegion'):
            blk = []
            for tl in reg.findall(NS + 'TextLine'):
                te = tl.find(NS + 'TextEquiv')
                if te is None: continue
                u = te.find(NS + 'Unicode'); s = ''.join(u.itertext()) if u is not None else ''; ws = [clean(w) for w in s.split()]; ws = [w for w in ws if w]
                if ws: blk.append(ws)
            if blk: blocks.append(blk)
    add(f'NUR Letterbook {band[-1]}', blocks, corpus='Nuremberg', kind='prose', layout='running prose', lang='German', date='1408-1423', title=f'Nuremberg letterbook {band[-1]}, council letters')
# ------------------------------------------------------------------ layout figures
rg = random.Random(28); e2 = lambda w: w.replace('v', 'u').replace('y', 'i').replace('j', 'i')[-2:]
def rhyme(blocks):
    prs = [(e2(b[i][-1]), e2(b[i + 1][-1])) for b in blocks for i in range(len(b) - 1) if b[i] and b[i + 1]]; ends = [e2(l[-1]) for b in blocks for l in b]
    if len(prs) < 50: return float('nan')
    c = collections.Counter(ends); n = sum(c.values()); return sum(a == b for a, b in prs) / len(prs) - sum(v * (v - 1) for v in c.values()) / (n * (n - 1))
rows = []
for k, v in T.items():
    L = [l for b in v['blocks'] for l in b]
    if not L: continue
    v['n_lines'] = len(L); v['n5'] = sum(len(l) >= 5 for l in L); v['words'] = sum(map(len, L)); v['wpl'] = v['words'] / len(L); ch = [sum(map(len, l)) + len(l) - 1 for l in L]; v['cv_chars'] = st.pstdev(ch) / st.mean(ch); v['rhyme'] = rhyme(v['blocks']); rows.append(k)
pickle.dump(dict(T=T, GEO_RAW=GEO_RAW), open('work/T28_texts.pkl', 'wb')); os.makedirs('out/period_slope', exist_ok=True); w = csv.writer(open('out/period_slope/T28_texts.csv', 'w', newline='')); w.writerow(['text', 'corpus', 'kind', 'date', 'medium', 'title', 'lines', 'lines of 5 or more words', 'words', 'words per line', 'spread of line width in letters', 'rhyme index'])
for k in rows: v = T[k]; w.writerow([k, v['corpus'], v['kind'], v['date'], v.get('medium', ''), v['title'], v['n_lines'], v['n5'], v['words'], round(v['wpl'], 2), round(v['cv_chars'], 3), round(v['rhyme'], 3)])
print('texts', len(rows)); print('non-German-corpus texts:'); [print(f"  {k:34s} lines {T[k]['n_lines']:6d} | 5+ {T[k]['n5']:6d} | words per line {T[k]['wpl']:5.2f} | width spread {T[k]['cv_chars']:.3f} | rhyme {T[k]['rhyme']:+.3f}") for k in rows if T[k]['corpus'] not in ('ReF', 'ReM')]
import math
print('rhyme index histogram, manuscripts with 300 or more lines of five words:'); 
for corp in ('ReF', 'ReM'):
    for kd in ('verse', 'prose'):
        x = [T[k]['rhyme'] for k in rows if T[k]['corpus'] == corp and T[k]['kind'] == kd and T[k]['n5'] >= 300 and 'Druck' not in (T[k].get('medium') or '') and not math.isnan(T[k]['rhyme'])]; h = collections.Counter(min(9, max(-1, int(v * 20))) for v in x); print('  ', corp, kd, len(x), {f'{b / 20:.2f}': h[b] for b in sorted(h)})
