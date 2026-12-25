"""s1: measure Voynichese glyph compounds by slot (ZLZB) and period Latin units (Georgenberg Hs.150).
Usage: python3 -I s1_measure.py <slim.json> <georgenberg.md> <outdir>
"""
import json, re, sys, collections, pickle, unicodedata
slim, gmd, out = sys.argv[1:4]

# ---------- Voynich ----------
d = json.load(open(slim))
def fnum(f):
    m = re.match(r'f(\d+)', f); return int(m.group(1)) if m else 999
tokens = []          # (folio, line, idx_in_line, word)
for fol, lines in d['pages'].items():
    for ln, rec in lines.items():
        t = rec.get('t', {}).get('ZLZB')
        if not t: continue
        ws = [w for w in re.split(r'[ .]+', t) if w and re.fullmatch(r'[a-z]+', w)]
        for i, w in enumerate(ws):
            tokens.append((fol, ln, i, w, len(ws)))
herbal = lambda f: (1 <= fnum(f) <= 57 and f != 'f57v') or fnum(f) in (65, 66)
H = [t for t in tokens if herbal(t[0])]

# glyph-unit tokenizer: benches and benched gallows are single glyphs; i-runs kept with n/r/l/m terminal
UNITS = ['cth','ckh','cph','cfh','ch','sh','iiin','iin','in','iiir','iir','ir','ee','eee']
UNITS = sorted(set(UNITS), key=len, reverse=True)
def glyphs(w):
    out=[]; i=0
    while i < len(w):
        for u in UNITS:
            if w.startswith(u, i): out.append(u); i += len(u); break
        else: out.append(w[i]); i += 1
    return out

FINALS = ['aiiin','aiin','ain','oiin','iin','in','eedy','edy','dy','eey','ey','y','ol','al','or','ar','am','l','r','m','s','o','d']
INITS  = ['qok','qot','qop','qof','qo','ok','ot','op','of','o','ch','sh','cth','ckh','cph','cfh','d','y','s','k','t','p','f','a','l','r','q']
def split_word(w):
    ini = next((p for p in INITS if w.startswith(p) and len(w) > len(p)), '')
    fin = next((s for s in FINALS if w.endswith(s) and len(w) - len(ini) >= len(s)), '')
    mid = w[len(ini):len(w)-len(fin)] if fin else w[len(ini):]
    return ini, mid, fin

def vstats(T, label):
    N = len(T)
    words = collections.Counter(t[3] for t in T)
    ini = collections.Counter(); fin = collections.Counter(); mid = collections.Counter()
    g_pos = collections.defaultdict(lambda: collections.Counter())
    for t in T:
        a, m, z = split_word(t[3]); ini[a] += 1; fin[z] += 1; mid[m] += 1
        gl = glyphs(t[3])
        for j, g in enumerate(gl):
            pos = 'only' if len(gl) == 1 else ('first' if j == 0 else ('last' if j == len(gl)-1 else 'mid'))
            g_pos[g][pos] += 1
    lens = collections.Counter(len(glyphs(t[3])) for t in T)
    return dict(label=label, N=N, V=len(words), words=words, ini=ini, fin=fin, mid=mid,
                g_pos={k: dict(v) for k, v in g_pos.items()}, glyph_len=lens)
VA = vstats(tokens, 'ZLZB all'); VH = vstats(H, 'ZLZB herbal f1-f57,f65-66')

# ---------- Georgenberg Latin ----------
txt = open(gmd, encoding='utf-8').read()
blocks = re.split(r'\n# (\d{3}[rv]\w*)\n', txt)
pages = {}
for i in range(1, len(blocks) - 1, 2):
    fol, body = blocks[i], blocks[i+1]
    lines = body.split('\n'); keep = []; started = False
    for L in lines:
        s = L.strip()
        if s.startswith('Confidence:') or s.startswith('Top:'): started = True; continue
        if not started: continue
        if s.startswith('Notes:') or s.startswith('Margins:'): break
        if not s or s.startswith('Content:') or s.startswith('Layout'): continue
        keep.append(s)
    pages[fol] = keep
def folnum(f): return int(f[:3])
HERB = [f for f in pages if 18 <= folnum(f) <= 44 or 48 <= folnum(f) <= 50 or 100 <= folnum(f) <= 126]
def clean_words(lines):
    ws = []
    for L in lines:
        L = re.sub(r'\([^)]*\)', ' ', L)           # drop editorial (red), (marg) notes
        L = re.sub(r'\[\?\]|\[|\]|\?', '', L)
        L = L.replace('...', ' ')
        for w in re.split(r"[\s·,.;:!\"“”/|=+]+", L):
            w = w.strip("'’-—–*").lower()
            if w and re.search(r'[a-zꝰꝫꝝꝑꝓ]', w) and not re.search(r'\d', w):
                ws.append(w)
    return ws
LH = clean_words([l for f in HERB for l in pages[f]])
LA = clean_words([l for f in pages for l in pages[f]])
def lstats(ws, label):
    W = collections.Counter(ws)
    plain = lambda w: unicodedata.normalize('NFD', w)
    ends = collections.Counter(); starts = collections.Counter(); abbr = collections.Counter()
    for w in ws:
        for k in (1, 2, 3): 
            if len(w) > k: ends[(k, w[-k:])] += 1; starts[(k, w[:k])] += 1
        for ch in w:
            if ch in 'ꝰꝫꝝꝑꝓ\u0304\u0303': abbr[ch] += 1
        if '\u0304' in plain(w): abbr['macron(any)'] += 1
    return dict(label=label, N=len(ws), V=len(W), words=W, ends=ends, starts=starts, abbr=abbr)
GL = lstats(LH, 'Georgenberg herbal ff18-44,48-50,100-126'); GA = lstats(LA, 'Georgenberg all')
GER = collections.Counter(w for w in LA if w in {'und','vnd','das','der','die','ist','wer','nym','nim','den','dem','mit','so','wann','wenn','ain','ein','vnnd','auch','gut','wol','vnd','czu','zu'})
pickle.dump(dict(VA=VA, VH=VH, GL=GL, GA=GA, GER=GER), open(f'{out}/s1_measure.pkl', 'wb'))

# ---------- print summary ----------
def top(c, n): return ', '.join(f'{k}:{v}' for k, v in c.most_common(n))
for V in (VA, VH):
    print(f"\n== {V['label']}  N={V['N']} V={V['V']}")
    print('top words:', top(V['words'], 30))
    print('initial compound:', top(V['ini'], 26))
    print('final compound:', top(V['fin'], 26))
    print('glyph length dist:', sorted(V['glyph_len'].items())[:12])
gp = VA['g_pos']
print('\nglyph position profile (all):')
for g in sorted(gp, key=lambda g: -sum(gp[g].values()))[:28]:
    tot = sum(gp[g].values()); print(f"  {g:5s} {tot:6d}  " + '  '.join(f"{p}:{gp[g].get(p,0)/tot:.2f}" for p in ('first','mid','last','only')))
for G in (GL, GA):
    print(f"\n== {G['label']}  N={G['N']} V={G['V']}")
    print('top words:', top(G['words'], 40))
    for k in (1,2,3):
        print(f'final{k}:', ', '.join(f"{kk[1]}:{v}" for kk, v in G['ends'].most_common() if kk[0]==k)[:400])
    for k in (1,2):
        print(f'initial{k}:', ', '.join(f"{kk[1]}:{v}" for kk, v in G['starts'].most_common() if kk[0]==k)[:300])
    print('abbreviation signs:', dict(G['abbr']))
print('\nGerman function-word hits (all Georgenberg):', dict(GER))
