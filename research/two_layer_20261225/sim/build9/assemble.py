"""T119: one data file for the page, Ed's nine sections. Nothing typed by hand but names, English and glosses."""
import json,re,collections,pickle,sys,os
B='/home/claude/fresh_20261223/'; sys.path.insert(0,B+'scripts'); SEC=['herbalA','herbalB','astro','text','zodiac','baths','rosettes','pharma','stars']; X={s:json.load(open(B+f'work/t119_{s}.json')) for s in SEC}; D=json.load(open(B+'work/t116_demo.json')); G=pickle.load(open(B+'work/t116_counts.pkl','rb'))
FX={'siech':('siech','adj'),'lewe':('löwe','noun')}; G['Nature c1350']=[(*FX[r.lower()],r) if r.lower() in FX else (l,p,r) for l,p,r in G['Nature c1350']]
src=open(B+'scripts/t116_make_sheet.py').read(); GL=dict(x.split('=') for x in re.search(r"GL=dict\(x\.split\('='\) for x in '''(.*?)'''",src,re.S)[1].split('|')); NOUN=set(re.search(r"NOUN=set\('(.*?)'\.split",src,re.S)[1].split()); ns={}; exec(src[src.index('EN={'):src.index("CSS='''")],ns)
GL.update(x.split('=') for x in 'vollmond=full moon|anfang=beginning|neigen=incline|theilen=divide|fangen=catch, begin|aspekt=aspect|element=element|rîches(en)en=rule|krankheit=illness|arm=arm|siechtag(e)=illness|gebären=bear, be born|setzen=set|trank=drink|schweisz=sweat|quintlein=quintlein (weight)|tier=animal|sehen=see|fisch=fish|herz=heart|kraft=power|leben=live|klein=small|bein=leg, bone|hirn=brain|fleisch=flesh|wort=word|hand=hand|stimme=voice|natürlich=natural|gang=passage|löwe=lion'.split('|'))
NOUN|=set('vollmond anfang aspekt element krankheit arm siechtag trank schweisz quintlein tier fisch herz kraft bein hirn fleisch wort hand stimme gang löwe'.split())
def ger(w): w=w.replace('rîches(en)en','richsen').replace('siechtag(e)','siechtag'); n=w in NOUN; w=w.replace('sz','ß'); return w[0].upper()+w[1:] if n or w.replace('ß','sz') in NOUN else w
ch=lambda i:chr(48+i); PL=['para','line','y','other']
def tab(h):
    fr={k:' '.join(x or '-' for x in v) for k,v in h['fronts'].items()}; ft={k:' '.join(v) for k,v in h['ft'].items()}; miss=[]
    for k in 'aeoy':
        for r in PL:
            if f'{r}|{k}' not in fr: fr[f'{r}|{k}']=fr.get(f'other|{k}') or fr[f'y|{k}']; miss.append(f'{r}|{k}')
    for r in PL:
        if r not in ft: ft[r]=ft['other']; miss.append(r)
    return dict(strip=h['strip'],fill=h['fillers'],bare=h['bare'],ft=ft,fr=fr,miss=miss)
OK=re.compile(r'[a-wyz]+')
RING=dict(astro=('f68v1',2),zodiac=('f71r',3))
def passage(s,b,i,j,name,en,need=None):
    x=X[s]; W=x['words']['0']; q=G[b][i:j]; tok=[[r.lower(),W.index(l) if l in W and p in('noun','verb','adj') else -1] for l,p,r in q if r]; k=sum(n>=0 for _,n in tok); need=k*2.6
    # laid out like the first real paragraph with room for it, on the half the tables were not counted on; rings and short pieces: the whole side
    best=None
    for f,g,ls,tx in x['halves'][0]['pages']:
        if s=='baths' and g!='0': continue
        for a in range(len(ls)):
            if ls[a][0] or a==0:
                e=a+1
                while e<len(ls) and not ls[e][0]: e+=1
                n=sum(v for _,v in ls[a:e])
                if n>=need and (best is None): best=(f,[v for _,v in ls[a:e]],tx[a:e])
        if best: break
    if not best: f,g,ls,tx=max(x['halves'][0]['pages'],key=lambda p:sum(v for _,v in p[2])); best=(f,[v for _,v in ls],tx)
    if s in RING: f,g,ls,tx=next(p for p in x['halves'][0]['pages'] if p[0]==RING[s][0]); m=RING[s][1]; return dict(name=name,tok=tok,en=en,folio=f,lay=[v for _,v in ls[:m]],real=tx[:m],k=k,ring=1)
    return dict(name=name,tok=tok,en=en,folio=best[0],lay=best[1],real=best[2],k=k)
SRC=ns['SRC']; EN=ns['EN']; P0={'herbalA':('GART 1487 full',28628,28666),'pharma':('Ortolf',23387,23425),'herbalB':('GART 1487 full',29474,29511),'stars':('Health 1443',6919,6958),'bathing':('Health 1443',17318,17347),'sky':('Mainau c1400',1342,1381)}
def at(b,first,last,near): 
    r=[x for _,_,x in G[b]]; i=next(i for i in range(near-60,near+200) if r[i]==first); j=next(j for j in range(i,i+140) if r[j]==last and (last!='asya' or True)); return i,j+1
zj=next(i for i in range(14420,14520) if G['Health 1443'][i][2]=='leuwe')+1; zi=max(i for i in range(14380,zj) if [G['Health 1443'][i+d][2] for d in range(4)]==['da','sind','vier','zaichen'])
ri=next(i for i in range(80,215) if G['Mainau c1400'][i][2]=='mer'); rj=[i for i in range(120,230) if G['Mainau c1400'][i][2]=='ertriche'][1]+1
ti=next(i for i in range(7540,7640) if G['Health 1443'][i][2]=='planeten' and G['Health 1443'][i-1][2]=='siben')-6; tj=[i for i in range(ti,ti+90) if G['Health 1443'][i][2]=='gestirne'][-1]+1
PASS={'herbalA':[('GART 1487 full',28628,28666,SRC['herbalA'],EN['herbalA'])],'herbalB':[('GART 1487 full',29474,29511,SRC['herbalB'],EN['herbalB'])],'pharma':[('Ortolf',23387,23425,SRC['pharma'],EN['pharma'])],'stars':[('Health 1443',6919,6958,SRC['stars'],EN['stars'])],'baths':[('Health 1443',17318,17347,SRC['bathing'],EN['bathing'])],'astro':[('Mainau c1400',1342,1381,SRC['sky'],EN['sky'])],
'zodiac':[('Health 1443',zi,zj,'Health book, 1443: the signs','There are four signs that are good for letting blood: the Ram, the Scales, the Archer and the Water-carrier. There are also four middling signs, neither good nor bad: the Crab, the Virgin, the Goat and the Fishes. And there are four signs that are bad: the Ox, the Scorpion, the Twins and the Lion.')],
'rosettes':[('Mainau c1400',ri-1,rj,'Mainau book of nature: the world','The sea has divided this world in three. The smallest is called Europe, the second Africa, the third Asia. Of the earth a philosopher, Alfraganus, says: the smallest star that man can see is greater than all the earth together, and a star is like a point against the sky. Now mark how great the sky is against the earth.')],
'text':[('Health 1443',ti,tj,'Health book, 1443: the planets','It is to be known of the seven planets that God, who is above the stars, has ordered it so: whichever planet goes nearest to a star, from that same star it receives its nature. Some stars are of cold nature, some wet, some dry, some hot. The same nature draws man from the stars.')]}
streams=[]; out={}
for s in SEC:
    x=X[s]; W=x['words']['0']; bk={}
    for g in x['groups']:
        ids=[]
        for q in x['seq'][g]:
            t=''.join(map(ch,q)); 
            if t not in streams: streams.append(t)
            ids.append(streams.index(t))
        bk[g]=ids
    pre=[passage(s,*p) for p in PASS[s]]
    for p in pre: print(s,p['folio'],p['k'],'notes, room',sum(p['lay']),'lines',len(p['lay']),'|',' '.join(f"[{r}]" if n>=0 else r for r,n in p['tok']))
    out[s]=dict(n=x['halves'][0]['cells'],c=x['halves'][0]['counted'],words=[ger(w) for w in W],gloss=[GL[w] for w in W],book=bk,t=[tab(h) for h in x['halves']],pages=[[[p[1],' '.join(('P' if a else '')+str(n) for a,n in p[2])] for p in h['pages']] for h in x['halves']],pre=[{k:v for k,v in p.items() if k!='k'} for p in pre])
# the film's page: its tables were counted without f65v; keep the film's first line only if these tables still give it
f=json.load(open('/home/claude/film/work/text.json')); p=f['pages']['f26v']; W=X['herbalB']['words']['0']; end=[i for i,r in enumerate(f['source']) if r=='magen'][0]; raw=f['source'][1:]; lem=f['lemma'][1:]; assert f['source'][0]=='uro'
tok=[[r,W.index(l) if l in W and q in('noun','verb','adj') else -1] for r,(l,q) in zip(raw,lem)][:end]; first=[e for e in p['log'] if e['line']==0]
old=re.search(r"EN='(Origanum.*?)'\n",open('../build/assemble.py').read(),re.S)[1]
out['herbalB']['pre'].insert(0,dict(name='Breslau medicine book, about 1300',tok=tok,en=old,folio='f26v',lay=[len(l) for l in p['real']],real=[' '.join(l) for l in p['real']],film=dict(own=p['own'],ownf=p['ownf'],v=[[e['a'],e['b'],e['A'],e['B'],int(e['closed'])] for e in first],line=p['lines'][0])))
U=sorted({w for s in SEC for w in X[s]['words']['0']}); C=collections.defaultdict(collections.Counter); nz=lambda r:re.sub('[^a-zäöüß]','',r.lower())
for b,q in G.items():
    for l,p_,r in q: 
        r=nz(r)
        if len(r)>1: C[r][(l,p_ in('noun','verb','adj'))]+=1
F=collections.defaultdict(list)
for r,c in C.items():
    (l,ok),k=c.most_common(1)[0]
    if ok and l in U and k>=.5*sum(c.values()) and sum(c.values())>=2: F[l].append(r)
for l in U:
    for v in {l,l.replace('sz','ß'),l.replace('sz','ss')}: 
        if v not in F[l]: F[l].append(v)
fm={ger(l):' '.join(sorted(F[l])) for l in U}
json.dump(dict(sec=out,streams=streams,forms=fm),open('data0.json','w'),ensure_ascii=False,separators=(',',':')); print(os.path.getsize('data0.json')//1024,'KB; words',len(U),'streams',[len(s) for s in streams])
