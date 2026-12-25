"""T115 generator 12 (T112 build plus four line rules after quimqu): REAL DICE, REAL RUN-ONS. Two dice, one light (A) one dark (B), thrown once a vord.
Before he throws he reads the dice as they lie from the last vord (kind='last'); they say what comes next:
  A 1        one of the folio's own favourite fillers (B 1-2, 3-4, 5-6: first, second, third)
  A 2        the ending of the vord right above, if that is a filler; if not, as A 3
  A 3 or 4   a filler ending off the filler table (row, B, and which of the two)
  A 5 or 6   the next note: its ending off the strip
(nv=3: notes on 4,5,6.) First vord of a paragraph: the dice are thrown twice.
Then he throws for the front: fronts table (what stands before; kind of ending; total). On a 7: the folio's own front for that kind of ending.
A double: keep only the last bench or tall sign and set an opener before it, off a list of six (by the number doubled) for tall, bench, bench-with-tall. qo only after y or at a line's start, else o.
Last vord of a line: always a filler.
Spacing habit, no dice, no meaning: beside a SHORT FILLER (three glyphs or fewer before; four or fewer after) he now and then leaves out the space.
  hs: the filler just written ends in o l r y and this vord starts with a bench or tall sign. ho: the vord just written ends in o (a, e) and this one is a short filler that does not start with a bench or tall. hb: the same after l or r."""
import os,sys; ARGV=list(sys.argv); sec=ARGV[1]; os.environ['SECN']=sec
_g=open('/home/claude/fresh_20261223/scripts/t112_gen4.py').read(); _g2=open('/home/claude/fresh_20261223/scripts/t112_gen2.py').read()
exec(_g2[_g2.index("exec(open("):_g2.index("DEF=dict(")]); exec(_g2[_g2.index("TH={"):_g2.index("CACHE={}")]); exec(_g[_g.index("def cut(e):"):_g.index("CACHE={}\nALT")]); exec(_g[_g.index("ALT='ckh"):_g.index("def tables(")])
DEF=dict(k=8,n=60,rows='R4',cols='K3',nv=2,above=1,favq=3,ffr=1,op=1,hs=.15,ho=.5,hb=.15,lastf=1,kind='last',loc=60,words='content',reps=3,save=0,seed=0,unit='folio',grid='T',m=0,sl=4,sa=5,cap=99,hr=-1.,lay='freq',rep=0,frows='same',fshare=6,ashare=6,usual=0,jq=1,cal=0,bare=1,nr=1,mseed=1,cl=0,clk='m',pf=0,noa=0,dis=0,cq=0,ca=0)
FTP={'T':[(t,(6-abs(t-7))/36) for t in range(2,13)]}
CLO=re.compile(r'[lrnmsyg]')
def cut(e):
    m=CLO.search(e); return (e,'') if not m else (e[:m.end()],e[m.end():])
def fr_(o,r): return r if o['frows']=='same' else ('para' if r=='para' else 'line' if r=='line' else 'last' if r=='last' else 'mid') if o['frows']=='R3' else ('y' if r=='y' else r if r in('para','line','last') else 'other')
def joint(blocks,ps_of):
    """round all blocks of a table together: what a block could not fit is carried to the next, so that the whole table has the right shares"""
    carry=collections.Counter(); out={}
    for b,c in sorted(blocks.items(),key=lambda x:-sum(x[1].values())):
        N_=sum(c.values()); d={k:v+carry[k] for k,v in c.items()}; ps=ps_of(b); q=[None]*len(ps)
        for i in sorted(range(len(ps)),key=lambda i:-ps[i]): k=max(d,key=lambda k:(d[k],k)); q[i]=k; d[k]-=ps[i]*N_
        for k,v in d.items(): carry[k]=v
        out[b]=q
    return out
FIX={}
KEYS=('mseed','cq','ca','cl','pf','nr','jq','bare','cal','hr','cap','sl','sa','lastf','above','ashare','favq','fshare','rep','k','n','rows','cols','ffr','nv','grid','op','m','lay','frows','usual')
CACHE={}; UU={}
def tables(h,o):
    key=(h,)+tuple(o[k] for k in KEYS)
    if key in CACHE: return CACHE[key]
    L=HL[1-h]; tk=[(rowf(o['rows'],ln[i-1] if i else None,i,len(ln),para),w) for _,ls in L for para,ln in ls for i,w in enumerate(ln) if WOK.fullmatch(w) and (i==0 or WOK.fullmatch(ln[i-1]))]
    BQ=collections.Counter(); ec=collections.Counter(); rest=collections.Counter(); O=collections.defaultdict(collections.Counter); F=collections.defaultdict(collections.Counter); B=collections.defaultdict(collections.Counter)
    for rr,w in tk:
        f,e=sp(w)
        if o['pf'] and rr!='para': f=f.replace('p','k').replace('f','t')
        if e=='-':
            if o['bare']: BQ[f]+=1
            continue
        if rr in('y','other','mid'):
            if o['cq'] and rr!='y' and f.startswith('q') and (f+e)[1:2]=='o': f=f[1:]
            if o['cq']>1 and rr!='other' and f[:3] in('qok','qot'): f=f[1:]
            if o['ca'] and f=='d' and e[0]=='a': f=''
        a,b=cut(e); ec[a]+=1
        if b: rest[b]+=1
        q=body(f)
        if q and q[0]: O[typ(q[1])][q[0]]+=1
        B[(rr,colf(o['cols'],a))][f]+=1; B[('any',colf(o['cols'],a))][f]+=1
    r=[e for e,_ in ec.most_common() if not(o['cl'] and e.endswith('m'))]; res=r[:o['k']]; res+=[e for e in ('am','om') if e not in res][:o['m']]; strip=[e for e in r if e not in res][:o['n']]; R=set(res)
    for rr,w in tk:
        e=sp(w)[1]
        if e=='-':
            if o['bare']: F[fr_(o,rr)]['-']+=1
        elif cut(e)[0] in R: F[fr_(o,rr)][cut(e)[0]]+=1
    for x,v in FIX.get(('e',h),{}).items():
        for c in F.values():
            if x in c: c[x]*=v
    for x,v in FIX.get(('f',h),{}).items():
        for c in B.values():
            if x in c: c[x]*=v
    ft=joint(F,lambda b:TH['F12' if o['nv']==2 else 'D6']) if o['jq'] else {rr:quant(c,TH['F12' if o['nv']==2 else 'D6']) for rr,c in F.items()}
    tot=[t for t in range(2,13) if not(t==7 and o['ffr'])] if o['grid']=='T' else list(range(18)); ps=[(6-abs(t-7))/36 for t in tot] if o['grid']=='T' else [sum(1 for a in range(1,7) for b in range(1,7) if ((a-1)//2)*6+b-1==t and not(o['ffr'] and a+b==7))/36 for t in tot]; z=sum(ps); ps=[p/z for p in ps]
    def lay(c):
        q=quant(c,ps)
        if o['lay']=='freq' or o['grid']!='F': return dict(zip(tot,q))
        # same entries, same shares: only which faces they sit on. cells of equal weight are swapped freely; light die 5-6 = cells 12-17
        d=dict(zip(tot,q)); full=[t for t in tot if ps[t]==max(ps)]; half=[t for t in tot if ps[t]!=max(ps)]
        for grp_ in (full,half):
            v=sorted((d[t] for t in grp_),key=lambda f:(len(gl(f)),f)); v=v if o['lay']=='long' else v[::-1]
            for t,x in zip(sorted(grp_,key=lambda t:(t//6,t)),v): d[t]=x
        return d
    bt={b:lay(c) for b,c in B.items()}
    if o['jq']:
        for b,q in joint({b:c for b,c in B.items() if b[0]!='any'},lambda b:ps).items():
            if o['lay']=='mix':
                # same entries, same shares, but on other faces in each block: cells of equal weight change places
                gg=random.Random(f"{o['mseed']} {b}"); q=list(q)
                for v in sorted(set(ps)): ii=[i for i,p in enumerate(ps) if p==v]; x=[q[i] for i in ii]; gg.shuffle(x); [q.__setitem__(i,y) for i,y in zip(ii,x)]
            bt[b]=dict(zip(tot,q))
    US=collections.defaultdict(collections.Counter)
    for rr,w in tk:
        f,e=sp(w)
        if e!='-' and rr!='para': US[(cut(e)[0],rr=='y')][f]+=1
    usual={x:c.most_common(1)[0][0] for x,c in US.items() if sum(c.values())>=5}; UU[key]=usual
    oj={t:quant(c,TH['D6']) for t,c in O.items()}; cj=quant(BQ,TH['D6']) if BQ else None
    cells=(len(usual) if o['usual'] else 0)+len(res)+len(strip)+sum(len(v) for b,v in bt.items() if b[0]!='any')+sum(map(len,ft.values()))+(18 if o['op'] else 0)+6*(1 if BQ else 0); CACHE[key]=(res,strip,ft,bt,oj,cj,cells); return CACHE[key]
def calibrate(o):
    """the table maker writes a trial on the folios he counted, sees which endings and fronts come out short, and gives them more cells. Never looks at the folios the test is written on."""
    FIX.clear()
    if not o['cal']: return
    fixes={('e',h):collections.defaultdict(lambda:1.) for h in (0,1)}; fixes.update({('f',h):collections.defaultdict(lambda:1.) for h in (0,1)}); rp=max(2,int(6000/sum(len(l) for pg in C.PG for l in pg)))
    for it_ in range(o['cal']):
        CACHE.clear(); UU.clear(); FIX.clear(); FIX.update(fixes); Ws=[dict(zip(C.names,build(dict(o,cal=-1),900+10*it_+i,own=True)[0])) for i in range(rp)]
        for h in (0,1):
            nm=[f for f,_ in HL[1-h]]; ms=[w for f in nm for l in C.PG[C.names.index(f)] for w in l if WOK.fullmatch(w)]; bw=[w for W in Ws for f in nm for l in W[f] for w in l]
            for t,fn in (('e',lambda w:cut(sp(w)[1])[0]),('f',lambda w:sp(w)[0])):
                a,b=cnt(map(fn,ms)),cnt(map(fn,bw))
                for x,v in a.most_common(60): fixes[t,h][x]=min(4.,max(.25,fixes[t,h][x]*((v/len(ms)+.002)/(b[x]/len(bw)+.002))**.7))
    CACHE.clear(); UU.clear(); FIX.clear(); FIX.update(fixes)
def build(o,seed,note=None,own=False):
    if o['hr']>=0: o=dict(o,hs=o['hr'],ho=o['hr'],hb=o['hr'])
    rng=random.Random(seed); SQ=seqs(o['words'],o['n']); tables(0,o); tables(1,o); kk=tuple(o[k] for k in KEYS); usual_=[UU[(z,)+kk] for z in (0,1)]; W={}; st=collections.Counter(); rs,cols=o['rows'],o['cols']; D=lambda:(rng.randint(1,6),rng.randint(1,6)); KEY={}
    for h in (0,1):
        res,strip,ft,bt,oj,cj,cells=tables(h,o); st['cells']=max(st['cells'],cells); favs={}; favF={}; Rk=set(res); mid='y' if 'y' in ft else 'mid' if 'mid' in ft else 'other'
        def cell(r,c_,a,b):
            t=a+b if o['grid']=='T' else ((a-1)//2)*6+b-1
            q=bt.get((r,c_)) or bt[('any',c_)]; return q[t]
        for f,ls in HL[1-h if own else h]:
            g=grp(f); need=sum(len(l) for _,l in ls); notes=[]
            while len(notes)<need:
                for b in rng.sample(SQ[g],len(SQ[g])): L_=need if o['loc']==0 else o['loc']; s=rng.randrange(max(1,len(b)-L_)); notes+=b[s:s+L_]
                if o['loc']==0: break
            notes=(notes*3)[:need]; rng.shuffle(notes); it=iter(notes*2); key=FOL(f) if o['unit']=='folio' else f; KEY[f]=[]
            if key not in favs:
                fv=[]
                for j in range(o['favq']): a,b=D(); z=ft[mid][((a-1)%2)*6+b-1 if len(ft[mid])==12 else b-1]; fv.append(z if z!='-' else next(x for x in ft[mid] if x!='-'))
                favs[key]=fv; favF[key]={}
                for c_ in sorted({b[1] for b in bt}):
                    a,b=D()
                    while a+b==7: a,b=D()
                    favF[key][c_]=cell('any',c_,a,b)
            pg=[]; dice=D()
            for para,ln in ls:
                out=[]; prev=None; up=pg[-1] if pg else []; n=len(ln); was=None; lastB=1; lineof=0 if para else 1
                while len(out)<n or (out and was and rng.random()<0):
                    i=len(out); r=rowf(rs,prev,i,n,para); st['throws']+=1
                    if o['kind']=='free' or (r=='para' and o['kind']=='last') or o['kind']=='same': dice=D()
                    a,b=dice; e=None; isnote=a>6-o['nv'] and not(o['lastf'] and i==n-1 and n>2)
                    if a>6-o['nv'] and not isnote: a=3+(a%2)
                    if isnote: x=next(it); e=strip[x%len(strip)]; st['note']+=1; KEY[f].append(x%len(strip))
                    else:
                        if a==1 and o['favq'] and r!='para' and b<=o['fshare']: e=favs[key][(b-1)*o['favq']//o['fshare']]
                        elif a==2 and o['above'] and up and r!='para' and b<=o['ashare']:
                            u=sp(up[min(i,len(up)-1)])[1]; u=cut(u)[0] if u!='-' else '-'; e=u if u in Rk else None
                        if e is None: e=ft[fr_(o,r)][(a%2)*6+b-1 if len(ft[fr_(o,r)])==12 else b-1]
                    new=dice if o['kind']=='same' else D(); A,B_=new
                    if e=='-':
                        w=cj[B_-1]; dice=new
                        if split(w)[1] is not None and sp(w)[1]!='-': pass
                        out.append(w); st['n']+=1; was=None; prev=w; continue
                    c_=colf(cols,e)
                    if A+B_==7 and o['ffr'] and r!='para': fr=favF[key][c_]
                    else:
                        if A+B_==7 and o['ffr']: A,B_=(3,3) if o['grid']=='T' else (A,7-B_)
                        fr=cell(r,c_,A,B_)
                    if o['op'] and A==B_ and r!='para':
                        q=body(fr)
                        if q:
                            z=oj[typ(q[1])][A-1]; st['open']+=1
                            if z[0]=='q' and not(prev is None or gl(prev)[-1]=='y'): z=z[1:]
                            z=z+q[1]+q[2]; fr=z if split(z+e)==(z,e) else fr
                    if o['usual'] and r!='para' and ((A==B_ and A>3) if o['usual']==1 else A+B_ in (4,10) if o['usual']==2 else A==6) and (e,r=='y') in usual_[h]: fr=usual_[h][(e,r=='y')]
                    if A==B_ and A<=o['rep'] and r!='para' and prev and not(o['nr'] and sp(prev)[0]+e==prev) and sp(prev)[1]!='-' and split(sp(prev)[0]+e)==(sp(prev)[0],e): fr=sp(prev)[0]; st['rep']+=1
                    if split(fr+e)!=(fr,e): fr=split(fr+e)[0]
                    if i==0 and not para and pg:
                        up1=gl(pg[-1][0])[0] if pg[-1] else None
                        if o['dis'] and gl(fr+e)[0]==up1 and (o['dis']==1 or B_%2==0):   # rule 4: one more throw for the front
                            A,B_=D(); st['extra']+=1; fr=favF[key][c_] if (A+B_==7 and o['ffr']) else cell(r,c_,A,B_); fr=fr if split(fr+e)==(fr,e) else split(fr+e)[0]
                        if o['noa'] and (fr+e)[0]=='a': fr='s' if B_==6 else 'd'; st['noa']+=1   # rule 3
                    if o['pf'] and lineof==0 and A<=o['pf']: fr=fr.replace('k','p').replace('t','f'); st['pf']+=1   # rule 2
                    if i>0 and out:   # contact: only the last glyph he wrote
                        p_=gl(out[-1])[-1]
                        if o['cq']:
                            if p_!='y' and fr.startswith('q') and (fr+e)[1:2]=='o': fr=fr[1:]; st['cq']+=1
                            elif o['cq']>1 and p_=='y' and fr[:2] in('ok','ot') and (o['cq']==2 or A%2==0): fr='q'+fr; st['cq']+=1
                        if o['ca'] and e[0]=='a' and fr in('','d'):
                            f2=fr
                            if p_ in 'yl' or (p_=='n' and o['ca']==1): f2='d'
                            elif p_ in 'rs' or (p_=='n' and o['ca']==2): f2=''
                            st['ca']+=(f2!=fr); fr=f2
                    w=fr+e; dice=new; lastB=B_; fits=bool(out) and len(gl(out[-1]+w))<=o['cap']; short=(not isnote) and len(gl(w)); joined=False
                    if fits and was and was[1] and was[1]<=o['sl'] and gl(was[0])[-1] in 'olry' and HI.match(w) and len(out)>1-(not para) and rng.random()<o['hs'] and split(out[-1]+w)[1]==e: joined=True
                    elif fits and short and short<=o['sa'] and not HI.match(w) and was:
                        z_=was[2][-1]; pj=o['ho'] if z_ in 'oae' else o['hb'] if z_ in 'lr' else 0; q=split(out[-1]+w)
                        if pj and rng.random()<pj and q[1] and cut(q[1])==(was[2],w): joined=True
                    if joined: out[-1]+=w; st['run']+=1; was=(out[-1],0,sp(out[-1])[1]); prev=out[-1]
                    else: out.append(w); st['n']+=1; was=(w,short or 0,e); prev=w
                if o['cl'] and n>2 and (o['cl']==1 or (o['cl']==2 and lastB%2==0) or (o['cl']==3 and lastB<=2)):   # rule 1
                    w=out[-1]; v=w[:-3]+'m' if w.endswith('iin') else w[:-2]+'m' if w.endswith('in') else w+'y' if o['clk']=='all' and w[-1] in 'lr' else w[:-1]+'m' if o['clk']=='lr' and w[-1] in 'lr' and len(gl(w))>1 and w[-2] in 'ao' else w
                    st['closed']+=(v!=w); out[-1]=v
                pg.append(out)
            W[f]=pg
    build.key=KEY; return [W[f] for f in C.names],st
from scipy.stats import skew as _sk
def lens(W):
    x=np.array([len(w) for pg in W for l in pg for w in l if WOK.fullmatch(w)],float); u=np.array([len(w) for w in {w for pg in W for l in pg for w in l if WOK.fullmatch(w)}],float); d=x-x.mean(); return np.array([_sk(x),_sk(u),(d[1:]*d[:-1]).sum()/(d*d).sum()*len(x)/(len(x)-1)])
LU=np.array([.3805,.3520,.0947]); LM=lens(C.PG)
exec(open(BASE+'scripts/t112_naive.py').read()); NV=Naive(C)
_r2=_g2[_g2.index("def parse(a):"):_g2.index("if __name__")].replace("Z.append(z);","Z.append(z); GL.append((lens(W)-LM)/LU); NZ.append(total(NV.z(W)));").replace("Z=[];R=[];","Z=[];R=[];GL=[];NZ=[];").replace("cells=S_[0]['cells'])","cells=S_[0]['cells'],guard=np.mean(GL,0)); res['naive']=float(np.mean(NZ)); res['J']=(res['score']+res['naive'])/2+.5*float(np.linalg.norm(res['guard']))").replace("notes {res['note']:.0%}","J {res['J']:.2f} naive {res['naive']:.2f} len {np.round(res['guard'],1)} notes {res['note']:.0%}"); _r2=_r2.replace("    Z=[];","    calibrate(o)\n    Z=[];",1); exec(_r2)
if __name__=='__main__':
    os.makedirs(BASE+'work/t115_res',exist_ok=True); serve=ARGV[2]=='serve'
    for line in (sys.stdin if ARGV[2] in('-','serve') else [' '.join(ARGV[2:])]):
        a=line.split()
        if a:
            r=run(a[0],parse(a[1:]),not serve); pickle.dump(r,open(BASE+f'work/t115_res/{sec}@{a[0]}.pkl','wb'))
            if serve: print(r['J'],r['cells'],r['within'],flush=True)
