"""T92 step 2: every word counted, one dictionary word a line, nothing merged. Tagged texts use their own tags; untagged ones (full Gart, Ortolf, Admont, Breslau) take the commonest dictionary word for the spelling in ReF, medical texts weighted."""
import pickle, json, re, unicodedata, collections, importlib.util, csv, sys
B='/home/claude/fresh_20261223/'; DIC,_=pickle.load(open(B+'work/t92_dict.pkl','rb')); s=importlib.util.spec_from_file_location('t',B+'scripts/t78_tags.py'); T=importlib.util.module_from_spec(s); s.loader.exec_module(T)
def fold(w):
    w=unicodedata.normalize('NFKD',w.lower().replace('ß','sz').replace('ſ','s').replace('æ','ae')); w=re.sub(r'[^a-z]','',w)
    for a,b in (('y','i'),('j','i'),('v','u'),('w','u'),('cz','tz'),('ck','k'),('th','t'),('ff','f')): w=w.replace(a,b)
    return w
def cls(p):
    if p.startswith('FM'): return 'latin'
    if p.startswith('NE'): return 'name'
    if p.startswith(('NA','NN')): return 'noun'
    if p.startswith('VV'): return 'verb'
    if p.startswith('ADJ'): return 'adj'
    if p.startswith('CARD'): return 'number'
    return 'function' if p else ''
F=collections.defaultdict(collections.Counter)
for w,c in DIC.items():
    for (l,p),n in c.items():
        if l: F[fold(w)][(l,cls(p))]+=n
for k in T.BOOKS:
    for _,d,a,l,p in T.rows(k):
        if l and cls(p): F[fold(a or d)][(l,cls(p))]+=20
OV=json.load(open(B+'work/t92_override.json'))
def look(w):
    f=fold(w)
    if f in OV: return tuple(OV[f])
    c=F.get(f)
    if not c: return None
    (l,p),n=c.most_common(1)[0]; return (l,p)
def clean(t):
    t=t.replace('ſ','s').replace('ꝛ','r').replace('&',' et '); t=re.sub(r'[⸗¬-]\s*\n\s*','',t); t=re.sub(r'\[[^\]]*\]','',t); t=unicodedata.normalize('NFD',t); return re.sub('[\u0300-\u036f]','',t).lower()
LAT=set('et vel uel id est de circa instans siue siue ad cum per latine grece arabice capitulum capitulo serapio auicenna diascorides dyascorides galienus platearius plinius pandecta mesue paulus aggregatoris apio simplicium simpliciun viribus aut mulsa capitel'.split())
ALIAS={'bleider':'blatt','blayder':'blatt','bleyder':'blatt','arzenei':'arznei','geneessen':'genesen','geschwur':'geschwür','har':'haar','meist':'meister','gerauch':'geruch','wurtzählen':'wurzel','harmen':'harn','wehthum':'weh','schade':'schaden','dauen':'verdauen','gelassen':'lassen','menge':'mengen','eintrinken':'trinken','boemoley':'baumöl','dichte':'tuch','stadt':'statt','nutz':'nütze','thier':'tier'}      # one word under two headings in ReF, or a heading that is plainly wrong for the spelling (all read by eye)
FUNC={'viel','wenig','geleiche','gleich','selbig','davon','welch','der','oben','zuhand','nicht'}
SPFIX={('F167','gelegt'):('legen','verb'),('F167','macht'):('machen','verb'),('F167','weschet'):('wachsen','verb')}
PRE=re.compile(r'^(ein|aus|auf|an|ab|vor|zuo|zu|nieder|wi\(e\)der|um|für)(?=.{4})')
def fix(l,c,w,k=''):
    if (k,w.lower()) in SPFIX: return SPFIX[(k,w.lower())]
    if l=='<unknown>': r=look(w); return r if r and r[0]!='<unknown>' else ('~'+w,'?')
    m=PRE.match(l)
    if c=='verb' and m and l[m.end():] in BASE and not fold(w).startswith(fold(m.group(1))[:1]): l=l[m.end():]      # a split verb: count the plain verb, as in the untagged texts
    l=ALIAS.get(l,l)
    if l in FUNC: c='function'
    return l,c
def tagged(k):
    out=[]
    for _,d,a,l,p in T.rows(k):
        c=cls(p); w=a or d
        if c=='latin': out.append(('Latin','latin',w)); continue
        if l:
            if not c: r=F.get(fold(w)); c=next((q for (x,q),_ in r.most_common() if x==l and q),'?') if r else '?'
            out.append((l,c,w))
        else: r=look(w); out.append((r[0],r[1],w) if r else ('~'+w,'?',w))
    return out
def plain(ws):
    out=[]
    for w in ws:
        r=look(w)
        if r and r[1]=='latin': out.append(('Latin','latin',w))
        else: out.append((r[0],r[1],w) if r else ('~'+w,'?',w))
    return out
P=json.load(open(B+'ext_gart1487/pages.json')); GL=[re.findall('[a-z]+',l) for p in P for l in clean(p['expanded']).split('\n')]; GL=[l for l in GL if l]; GV=collections.Counter(w for l in GL for w in l); NRAW=sum(GV.values()); joined=0
bad=lambda w: (look(w) or ('','x'))[1]=='x'      # a scrap: unknown, or on the hand list of scraps
for a,b in zip(GL,GL[1:]):      # words broken at a line end without a hyphen
    if a and b and (bad(a[-1]) or bad(b[0])) and GV[a[-1]+b[0]]>=2: a[-1]+=b[0]; b.pop(0); joined+=1
gart=[w for l in GL for w in l]; print('full Gart: words as Ed counted them',NRAW,'| broken words rejoined',joined,'| now',len(gart))
V=importlib.util.spec_from_file_location('v',B+'scripts/t86_vocab.py'); v=importlib.util.module_from_spec(V); V.loader.exec_module(v)
def jo(k):
    t=open(v.D+v.F[k],encoding='utf8').read().lstrip('\ufeff'); t=re.sub(r'\((\w+)\)',r'\1',t)
    if k=='ortolf': t=t[re.search(r'Das\s+erst\s+blat',t).start():]; t=t[:re.search(r'Die\s+n\w+pt\s+eyn\s+end',t).start()]
    return re.findall(r'[a-z]+',clean(re.sub(r'[=]\s*\n\s*','',t).replace('ꝺ','d').replace('δ','d')))
X={'GART 1487 full':plain(gart),'Gart 1485 sample':tagged('F205'),'Herbal 1511':tagged('F167'),'Ortolf':plain(jo('ortolf')),'Admont':plain(jo('admont')),'Breslau':plain(jo('breslau')),'Ulm wounds':tagged('F120'),'Pfalzpaint':tagged('F292'),'Surgery 1497':tagged('F073'),'Health 1443':tagged('F116'),'Nature c1350':tagged('F001')}
CON=('noun','verb','adj')
X={k:[z for z in o if z[1]!='x'] for k,o in X.items()}
BASE={l for c in F.values() for (l,q) in c if q=='verb'}; ID={'Gart 1485 sample':'F205','Herbal 1511':'F167'}
X={k:[(*fix(l,p,w,ID.get(k,'')),w) for l,p,w in o] for k,o in X.items()}
pickle.dump(X,open(B+'work/t92_counts.pkl','wb'))      # saved only after the clean-up above
if __name__=='__main__':
    for k,o in X.items():
        N=len(o); c=collections.Counter((l,p) for l,p,_ in o); g=collections.Counter(p for _,p,_ in o); un=[w for l,p,w in o if l.startswith('~')]
        print(f'\n## {k}: {N} words | '+', '.join(f'{a or "?"} {b/N:.0%}' for a,b in g.most_common()),f'| spelling not in dictionary {len(un)/N:.1%}: ',collections.Counter(un).most_common(12))
        cc=[(l,p,n) for (l,p),n in c.most_common() if p in CON][:60 if 'GART' in k or '1511' in k or '1485' in k else 25]; print('  '+' | '.join(f'{l} {n}' for l,p,n in cc))
