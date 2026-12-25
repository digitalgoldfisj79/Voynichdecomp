"""T112 generator 5: REAL DICE. Two dice, one light (A) one dark (B), thrown once a vord.
Before he throws he reads the dice as they lie from the last vord (kind='last'); they say what comes next:
  A 1        one of the folio's own favourite fillers (B 1-2, 3-4, 5-6: first, second, third)
  A 2        the ending of the vord right above, if that is a filler; if not, as A 3
  A 3 or 4   a filler ending off the filler table (row, B, and which of the two)
  A 5 or 6   the next note: its ending off the strip
(nv=3: notes on 4,5,6.) First vord of a paragraph: the dice are thrown twice.
Then he throws for the front: fronts table (what stands before; kind of ending; total). On a 7: the folio's own front for that kind of ending.
A double: keep only the last bench or tall sign and set an opener before it, off a list of six (by the number doubled) for tall, bench, bench-with-tall. qo only after y or at a line's start, else o.
Last vord of a line: always a filler.
Spacing habit, no dice, no meaning: a short filler is now and then written straight on: before a vord that starts with a bench or tall sign (hs), after an o (ho), after an l or r (hb)."""
import os,sys; ARGV=list(sys.argv); sec=ARGV[1]; os.environ['SECN']=sec
_g=open('/home/claude/fresh_20261223/scripts/t112_gen4.py').read(); _g2=open('/home/claude/fresh_20261223/scripts/t112_gen2.py').read()
exec(_g2[_g2.index("exec(open("):_g2.index("DEF=dict(")]); exec(_g2[_g2.index("TH={"):_g2.index("CACHE={}")]); exec(_g[_g.index("def cut(e):"):_g.index("CACHE={}\nALT")]); exec(_g[_g.index("ALT='ckh"):_g.index("def tables(")])
DEF=dict(k=8,n=60,rows='R4',cols='K3',nv=2,above=1,favq=3,ffr=1,op=1,hs=.15,ho=.5,hb=.15,lastf=1,kind='last',loc=60,words='content',reps=3,save=0,seed=0,unit='folio',clos=6,two=0,ftab='AB',grid='T')
FTP={'T':[(t,(6-abs(t-7))/36) for t in range(2,13)]}
CACHE={}
def tables(h,o):
    key=(h,)+tuple(o[k] for k in('k','n','rows','cols','ffr','clos','nv','ftab','grid','op'))
    if key in CACHE: return CACHE[key]
    L=HL[1-h]; tk=[(rowf(o['rows'],ln[i-1] if i else None,i,len(ln),para),w) for _,ls in L for para,ln in ls for i,w in enumerate(ln) if WOK.fullmatch(w) and (i==0 or WOK.fullmatch(ln[i-1]))]
    ec=collections.Counter(); rest=collections.Counter(); O=collections.defaultdict(collections.Counter); F=collections.defaultdict(collections.Counter); B=collections.defaultdict(collections.Counter)
    for rr,w in tk:
        f,e=sp(w)
        if e=='-': continue
        a,b=cut(e); ec[a]+=1
        if b: rest[b]+=1
        q=body(f)
        if q and q[0]: O[typ(q[1])][q[0]]+=1
        B[(rr,colf(o['cols'],a))][f]+=1; B[('any',colf(o['cols'],a))][f]+=1
    r=[e for e,_ in ec.most_common()]; res=r[:o['k']]; strip=r[o['k']:o['k']+o['n']]; R=set(res)
    for rr,w in tk:
        e=sp(w)[1]
        if e!='-' and cut(e)[0] in R: F[rr][cut(e)[0]]+=1
    ft={rr:quant(c,TH['F12' if o['nv']==2 else 'D6']) for rr,c in F.items()}
    tot=[t for t in range(2,13) if not(t==7 and o['ffr'])] if o['grid']=='T' else list(range(18)); ps=[(6-abs(t-7))/36 for t in tot] if o['grid']=='T' else [1/18]*18; z=sum(ps); ps=[p/z for p in ps]
    bt={b:dict(zip(tot,quant(c,ps))) for b,c in B.items()}
    oj={t:quant(c,TH['D6']) for t,c in O.items()}; cj=quant(rest,TH['D6'])
    cells=len(res)+len(strip)+sum(len(v) for b,v in bt.items() if b[0]!='any')+sum(map(len,ft.values()))+(18 if o['op'] else 0)+6; CACHE[key]=(res,strip,ft,bt,oj,cj,cells); return CACHE[key]
def build(o,seed,note=None):
    rng=random.Random(seed); SQ=seqs(o['words'],o['n']); W={}; st=collections.Counter(); rs,cols=o['rows'],o['cols']; D=lambda:(rng.randint(1,6),rng.randint(1,6)); KEY={}
    for h in (0,1):
        res,strip,ft,bt,oj,cj,cells=tables(h,o); st['cells']=max(st['cells'],cells); favs={}; favF={}; Rk=set(res); mid='y' if 'y' in ft else 'mid'
        def cell(r,c_,a,b):
            t=a+b if o['grid']=='T' else ((a-1)//2)*6+b-1
            q=bt.get((r,c_)) or bt[('any',c_)]; return q[t]
        for f,ls in HL[h]:
            g=grp(f); need=sum(len(l) for _,l in ls); notes=[]
            while len(notes)<need:
                for b in rng.sample(SQ[g],len(SQ[g])): L_=need if o['loc']==0 else o['loc']; s=rng.randrange(max(1,len(b)-L_)); notes+=b[s:s+L_]
                if o['loc']==0: break
            notes=(notes*3)[:need]; rng.shuffle(notes); it=iter(notes*2); key=FOL(f) if o['unit']=='folio' else f; KEY[f]=[]
            if key not in favs:
                fv=[]
                for j in range(o['favq']): a,b=D(); fv.append(ft[mid][((a-1)%2)*6+b-1 if len(ft[mid])==12 else b-1])
                favs[key]=fv; favF[key]={}
                for c_ in sorted({b[1] for b in bt}):
                    a,b=D()
                    while a+b==7: a,b=D()
                    favF[key][c_]=cell('any',c_,a,b)
            pg=[]; dice=D()
            for para,ln in ls:
                out=[]; prev=None; up=pg[-1] if pg else []; n=len(ln)
                for i in range(n):
                    r=rowf(rs,prev,i,n,para); st['n']+=1
                    if o['kind']=='free': dice=D()
                    if r=='para' and o['kind']=='last': dice=D()
                    if o['kind']=='same': dice=D()
                    a,b=dice; e=None; isnote=a>6-o['nv'] and not(o['lastf'] and i==n-1 and n>2)
                    if a>6-o['nv'] and not isnote: a=3+(a%2)
                    if isnote: x=next(it); e=strip[x%len(strip)]; st['note']+=1; KEY[f].append(x%len(strip))
                    else:
                        if a==1 and o['favq'] and r!='para': e=favs[key][(b-1)*o['favq']//6]
                        elif a==2 and o['above'] and up and r!='para':
                            u=sp(up[min(i,len(up)-1)])[1]; u=cut(u)[0] if u!='-' else '-'; e=u if u in Rk else None
                        if e is None: e=ft[r][(a%2)*6+b-1 if len(ft[r])==12 else b-1]; st['ftab']+=1
                    new=dice if o['kind']=='same' else D(); A,B_=new; c_=colf(cols,e)
                    if o['grid']=='T' and A+B_==7 and o['ffr']: fr=favF[key][c_] if r!='para' else cell(r,c_,3,3)
                    else: fr=cell(r,c_,A,B_)
                    if o['op'] and A==B_ and r!='para':
                        q=body(fr)
                        if q:
                            z=oj[typ(q[1])][A-1]; st['open']+=1
                            if z[0]=='q' and not(prev is None or gl(prev)[-1]=='y'): z=z[1:]
                            z=z+q[1]+q[2]; fr=z if split(z+e)==(z,e) else fr
                    if split(fr+e)!=(fr,e): fr=split(fr+e)[0]
                    if o['hs'] and r!='para' and HI.match(fr) and rng.random()<o['hs']:
                        for _ in range(4):
                            e2=ft[r][rng.randrange(len(ft[r]))]; x2=cell(r,colf(cols,e2),*D() if o['grid']!='T' else (rng.randint(1,6),rng.choice([1,2,3]))) if 0 else rng.choice(list((bt.get((r,colf(cols,e2))) or bt[('any',colf(cols,e2))]).values()))
                            if e2[-1] in 'olry' and len(gl(x2+e2))<=3 and split(x2+e2+fr+e)[1]==e: fr=x2+e2+fr; st['run']+=1; break
                    w=fr+e; z_=e[-1]; pj=o['ho'] if z_ in 'oae' else o['hb'] if z_ in 'lr' else 0
                    if pj and rng.random()<pj:
                        z=cj[rng.randrange(6)]; q=split(w+z)
                        if q[0]==fr and q[1] and cut(q[1])==(e,z): w+=z; st['run']+=1
                    out.append(w); prev=w; dice=new
                pg.append(out)
            W[f]=pg
    build.key=KEY; return [W[f] for f in C.names],st
exec(_g2[_g2.index("def parse(a):"):_g2.index("if __name__")])
if __name__=='__main__':
    os.makedirs(BASE+'work/t112_res5',exist_ok=True); serve=ARGV[2]=='serve'
    for line in (sys.stdin if ARGV[2] in('-','serve') else [' '.join(ARGV[2:])]):
        a=line.split()
        if a:
            r=run(a[0],parse(a[1:]),not serve); pickle.dump(r,open(BASE+f'work/t112_res5/{sec}@{a[0]}.pkl','wb'))
            if serve: print(r['score'],r['cells'],r['within'],flush=True)
