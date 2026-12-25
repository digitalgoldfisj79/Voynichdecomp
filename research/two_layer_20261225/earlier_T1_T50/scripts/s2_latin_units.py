"""s2: period Latin plaintext units (Georgenberg Hs.150 herbal parts) grouped as a cipher clerk would see them.
Usage: python3 -I s2_latin_units.py <georgenberg.md> <outdir>"""
import re, sys, collections, pickle, json
gmd, out = sys.argv[1:3]
txt = open(gmd, encoding='utf-8').read()
blocks = re.split(r'\n# (\d{3}[rv]\w*)\n', txt)
pages = {}
for i in range(1, len(blocks)-1, 2):
    fol, body = blocks[i], blocks[i+1]; keep=[]; started=False
    for L in body.split('\n'):
        s=L.strip()
        if s.startswith(('Confidence:','Top:')): started=True; continue
        if not started: continue
        if s.startswith(('Notes:','Margins:','Right margin','Left margin','Upper margin','Lower margin')): break
        if not s or s.startswith(('Content:','Layout')): continue
        keep.append(s)
    pages[fol]=keep
fn=lambda f:int(f[:3])
HERB=[f for f in pages if 18<=fn(f)<=44 or 48<=fn(f)<=50 or 100<=fn(f)<=126]
JUNK={'marg','red','left','right','black','col','top','bottom','line','lines','interlinear','above','below','blue','erased','cancelled'}
def words(lines):
    ws=[]
    for L in lines:
        L=re.sub(r'\|[^|]*\|',' ',L)          # marginal notes |marg ...|
        L=re.sub(r'\([^)]*\)',' ',L)          # (red X) rubric markers
        L=re.sub(r'\[\?\]|[\[\]?]','',L).replace('...',' ')
        L=re.sub(r'^\d+\s+','',L)             # line numbers
        for w in re.split(r"[\s·,.;:!\"“”/=+]+",L):
            w=w.strip("'’-—–*").lower()
            if w and w not in JUNK and re.search(r'[a-zꝰꝫꝝꝑꝓꝯ⁊]',w) and not re.search(r'\d',w): ws.append(w)
    return ws
ws=words([l for f in HERB for l in pages[f]])
N=len(ws)
# ending families (abbreviation-aware): order = most specific first
FAM=[('-bus/-que/-et (ꝫ)',r'ꝫ$'),('-rum (ꝝ)',r'(ꝝ|rum)$'),('-tur (t̃)',r't̃$|tur$'),('-us (ꝰ)',r'(ꝰ|us)$'),
     ('-os/-is (final ꝯ)',r'ꝯ$'),('-um/-un/-m (macron or m)',r'(u̅|ū|um|\u0304|\u0305|\u0303|m)$'),('-is',r'is$'),('-es/-as/-os',r'(es|as|os)$'),
     ('-t (est,fit,valet…)',r't$'),('-e',r'(e|ē)$'),('-a',r'(a|ā)$'),('-i',r'(i|ī)$'),('-o',r'(o|ō)$'),
     ('-r',r'r$'),('-l',r'l$'),('-d',r'd$'),('-c',r'c$'),('-n',r'n$'),('-x',r'x$'),('-g/other',r'.')]
fam=collections.Counter()
famw=collections.defaultdict(collections.Counter)
for w in ws:
    for name,rx in FAM:
        if re.search(rx,w): fam[name]+=1; famw[name][w]+=1; break
INI=[('con-/com- (ꝯ)',r'^(ꝯ|con|com)'),('pro- (ꝓ)',r'^(ꝓ|pro)'),('per-/par- (ꝑ)',r'^(ꝑ|per|par)'),('qu-/q̄',r'^q'),
     ('s-',r'^s'),('c-',r'^c'),('a-',r'^a'),('v-/u-',r'^[vu]'),('d-',r'^d'),('m-',r'^m'),('p-',r'^p'),('e-',r'^e'),('f-',r'^f'),
     ('t-',r'^t'),('r-',r'^r'),('i-/j-',r'^[ij]'),('n-',r'^n'),('l-',r'^l'),('h-',r'^h'),('o-',r'^o'),('b-',r'^b'),('g-',r'^g'),('other',r'.')]
ini=collections.Counter(); iniw=collections.defaultdict(collections.Counter)
for w in ws:
    for name,rx in INI:
        if re.search(rx,w): ini[name]+=1; iniw[name][w]+=1; break
W=collections.Counter(ws)
pickle.dump(dict(N=N,ws=ws,W=W,fam=fam,famw=famw,ini=ini,iniw=iniw,pages={f:pages[f] for f in HERB}),open(f'{out}/s2_latin.pkl','wb'))
print('Georgenberg herbal tokens',N,'types',len(W))
print('\nTOP 45 WORDS:', ', '.join(f'{k}:{v}' for k,v in W.most_common(45)))
print('\nENDING FAMILIES (share, examples):')
for k,v in fam.most_common(): print(f'  {k:26s} {v:6d} {v/N:6.1%}  e.g. '+', '.join(x for x,_ in famw[k].most_common(6)))
print('\nINITIAL FAMILIES:')
for k,v in ini.most_common(): print(f'  {k:16s} {v:6d} {v/N:6.1%}  e.g. '+', '.join(x for x,_ in iniw[k].most_common(6)))
L=collections.Counter(len(re.sub(r'[\u0300-\u036f]','',w)) for w in ws)
print('\nword length (chars, diacritics stripped):',sorted(L.items())[:14])
