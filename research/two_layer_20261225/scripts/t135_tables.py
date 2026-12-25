"""T135: small sheets. Writes work/t135_SHAPE_SEC.json in the baseline's format; small blocks are written out to the 18 (fronts) and 12 (fillers) places the engine reads, so that the same dice find the same entry. python3 t135_tables.py"""
import os,json; os.environ['SECN']='stars'; NEWLISTS=True; PF_ROW='other'; BASE_='/home/claude/fresh_20261223/'
_s=open(BASE_+'scripts/t116_lib.py').read(); a="exec(_src)\n"; assert _s.count(a)==1
_s=_s.replace(a,"""pass
for x_,y_ in [("else list(range(18)); ps=","else list(range(NC(o))); ps="),("if ((a-1)//2)*6+b-1==t and","if IDX(a,b,o)==t and")]: assert _src.count(x_)==1,x_; _src=_src.replace(x_,y_)
exec(_src)
""")
def NC(o): return {'F':18,'F9':9,'F6':6}[o['grid']]
def IDX(a,b,o): return ((a-1)//2)*6+b-1 if o['grid']=='F' else ((a-1)//2)*3+(b-1)//2 if o['grid']=='F9' else b-1
exec(_s); KEYS_=KEYS
WK=BASE_+'work/'; NINE=['herbalA','herbalB','astro','text','zodiac','baths','rosettes','pharma','stars']; SHEET=dict(herbalA='A',text='A',pharma='A',astro='A',herbalB='B',baths='B',rosettes='B',stars='B',zodiac='B'); POOL={'A':['herbalA','text','pharma'],'B':['herbalB','baths','rosettes','stars'],'ONE':NINE}
DAT={s:json.load(open(WK+f't122_{s}_R4.json')) for s in NINE}; mm=lambda w:(lambda x:'?' if 'm' in x or 'g' in x else x)(re.sub('m$','r',w))
def pool(p): return [[(s+':'+f,[(bool(q),[mm(w) for w in t.split(' ')]) for (q,m),t in zip(ls,tx)]) for s in POOL[p] for f,g,ls,tx in DAT[s]['halves'][k]['pages']] for k in (0,1)]
PL={p:pool(p) for p in POOL}; base=dict(o,n=60,rows='R4',frows='R4')
def count(p,h,**k):
    global HL
    HL=PL[p]; CACHE.clear(); UU.clear(); res,strip,ft,bt,oj,cj,cells=tables(h,dict(base,**k)); return dict(res=list(res),strip=list(strip),ft={r:list(v) for r,v in ft.items()},fr={b:[d[t] for t in sorted(d)] for b,d in bt.items() if b[0]!='any'},bare=cj,cells=cells)
def endings(p,h):
    c=collections.Counter()
    for _,ls in PL[p][1-h]:
        for para,ln in ls:
            for i,w in enumerate(ln):
                if WOK.fullmatch(w) and (i==0 or WOK.fullmatch(ln[i-1])):
                    e=sp(w)[1]
                    if e!='-': c[cut(e)[0]]+=1
    return [e for e,_ in c.most_common()]
def out18(v): return [v[((a-1)//2)*6+b-1] if len(v)==18 else v[((a-1)//2)*3+(b-1)//2] if len(v)==9 else v[b-1] for a in (1,3,5) for b in range(1,7)]
def out12(v): return v if len(v)==12 else v+v
SHAPES=dict(a=dict(strip=60,own=0,grid='F6'),b=dict(strip=52,own=0,grid='F9',nv=1),c=dict(strip=48,own=1,grid='F6'),d=dict(strip=48,own=1,grid='F9',rows='R3'),e=dict(strip=60,own=0,grid='F9',rows='R3'),f=dict(strip=60,own=1,grid='F9',cols='K3',nv=1),g=dict(strip=60,own=1,grid='F6',nv=1),h=dict(strip=60,own=1,grid='F9',cols='K3',rows='R3'),i=dict(strip=60,own=1,grid='F6',rows='R3'),j=dict(strip=50,own=0,grid='F',nv=1,onefronts=1),ONE=dict(strip=60,own=0,grid='F',single=1),TWO=dict(strip=60,own=1,grid='F'))
def make(tag):
    S=dict(SHAPES[tag]); n=S.pop('strip'); own=S.pop('own'); onef=S.pop('onefronts',0); single=S.pop('single',0); kw=dict(S); kw.setdefault('rows','R4'); kw['frows']=kw['rows'] if kw['rows']!='R3' else 'same'; kw['n']=n; H=[]
    for h in (0,1):
        T={p:count('ONE' if single else p,h,**kw) for p in 'AB'}; bare=count('ONE',h,**kw)['bare']; ent=6
        if single: ent+=T['A']['cells']-6
        else:
            if own: ent+=2*n
            else:
                u=set(T['A']['res'])|set(T['B']['res']); st=[e for e in endings('ONE',h) if e not in u][:n]; ent+=len(st)
                for p in 'AB': T[p]['strip']=st
            if onef: J=count('ONE',h,**kw)['fr']; ent+=sum(map(len,J.values())); [T[p].update(fr=J) for p in 'AB']
            else: ent+=sum(len(v) for p in 'AB' for v in T[p]['fr'].values())
            ent+=sum(len(T[p]['res'])+sum(map(len,T[p]['ft'].values())) for p in 'AB')
        R={}
        for p in 'AB':
            t=T[p]; mid='mid' if kw['rows']=='R3' else None; ft={r:out12(t['ft'][mid if mid and r in('y','other') else r]) for r in('para','line','y','other')}; fr={}
            for r in('para','line','y','other'):
                rr=mid if mid and r in('y','other') else r
                for k in 'aeoy':
                    kk='o' if k=='y' and kw.get('cols')=='K3' else k; v=t['fr'].get((rr,kk)) or t['fr'].get(('other' if not mid else 'mid',kk)) or t['fr'].get(('y',kk)); fr[f'{r}|{k}']=out18(v)
            R[p]=dict(fillers=t['res'],strip=t['strip'],ft=ft,fronts=fr,bare=t['bare'] if tag=='TWO' else bare)   # one list of six bare vords for the book, so that every shape stays within 414
        if tag=='TWO': ent+=6
        H.append((R,ent))
    for s in NINE:
        d=json.loads(json.dumps(DAT[s])); m=min(d['n'],n); d['n']=m; d['words']={g:w[:m] for g,w in d['words'].items()}; d['seq']={g:[[i for i in q if i<m] for q in v] for g,v in d['seq'].items()}
        for k in (0,1): d['halves'][k].update(H[k][0][SHEET[s]],cells=H[k][1])
        json.dump(d,open(WK+f't135_{tag}_{s}.json','w'))
    json.dump([dict(entries=e,sheets=R) for R,e in H],open(WK+f't135_{tag}.json','w')); return [e for _,e in H]
for t in SHAPES:
    e=make(t); print(t,SHAPES[t],'entries for the book',e,'OVER' if max(e)>414 and t!='TWO' else '')
for t in ('ONE','TWO'):
    print(t,'same tables as T134:',all(json.load(open(WK+f't135_{t}_{s}.json'))['halves'][k][q]==json.load(open(WK+f't134_{t}_{s}.json'))['halves'][k][q] for s in NINE for k in (0,1) for q in('fillers','strip','ft','bare')))
