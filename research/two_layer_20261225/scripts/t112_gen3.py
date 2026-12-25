"""T112 generator 3: endings are SIMPLE or run-ons.
cut(e): the reader's cut. A simple ending has one closing letter (l r n m s y g d); whatever follows it is a short filler run on. d straight after e goes with it (edy, eedy).
Strip holds simple endings only. FILLER = front + one of k reserved endings (by throw, own row). RUN-ON BEFORE (jf): a short filler written straight on to a vord that starts with a bench or tall sign.
RUN-ON AFTER (jb): a short filler written straight on after an ending."""
import os,sys; ARGV=list(sys.argv); sec=ARGV[1]; os.environ['SECN']=sec
_g=open('/home/claude/fresh_20261223/scripts/t112_gen2.py').read(); exec(_g[_g.index("exec(open("):_g.index("DEF=dict(")]); exec(_g[_g.index("TH={"):_g.index("CACHE={}")])
from bisect import bisect
DEF=dict(v=.5,k=6,fav=.2,nf=2,unit='folio',rw=0.,ra=0.,rf=0.,jf=.15,jb=.1,n=60,loc=60,words='content',rows='R5',cols='K2',th='T11',fth='T11',jth='T11',reps=2,save=0,seed=0,rp=0.,wh=0,frow=1,op=0.,m=0,lastf=0,jp=0,jrow=0,jw=1)
SIMP=re.compile(r'(e*(?:d(?=y$|$|[^y])y?)?|e*[ao]?e*(?:i+)?)([lrnmsyg]?)')
def cut(e):
    m=re.match(r'e+dy?(?=$|.)',e)
    if m and (len(m.group(0))==len(e) or e[m.end()-1]=='y'): return m.group(0),e[m.end():]
    m=re.match(r'(e*(?:[ao]e*)*(?:i+)?)([lrnmsyg])',e)
    if m and 'd' not in m.group(0): return m.group(0),e[m.end():]
    m=re.match(r'(e*(?:[ao]e*)*)(d.*)$',e)
    if m and m.group(1): return m.group(1),m.group(2)
    return e,''
CACHE={}
def tables(h,o):
    key=(h,)+tuple(o[k] for k in('k','n','rows','cols','th','fth','jth','wh','frow','m','jrow'))
    if key in CACHE: return CACHE[key]
    L=HL[1-h]; tk=[(rowf(o['rows'],ln[i-1] if i else None,i,len(ln),para),w) for _,ls in L for para,ln in ls for i,w in enumerate(ln) if WOK.fullmatch(w) and (i==0 or WOK.fullmatch(ln[i-1])) and not(o['wh'] and w in('daiin','s'))]
    ec=collections.Counter(); rest=collections.Counter(); O=collections.defaultdict(collections.Counter); F=collections.defaultdict(collections.Counter); B=collections.defaultdict(collections.Counter)
    for rr,w in tk:
        f,e=sp(w)
        if e=='-': continue
        a,b=cut(e); ec[a]+=1
        if b: rest[b]+=1
        m=HI.search(f); t=f
        if m and m.start(): O[rr if o['jrow'] else '*'][f[:m.start()]]+=1
        B[(rr,colf(o['cols'],a))][f]+=1; B[('any',colf(o['cols'],a))][f]+=1
    r=[e for e,_ in ec.most_common()]; res=r[:o['k']]; res+=[e for e in r if e in('am','om','an') and e not in res][:o['m']]; strip=[e for e in r if e not in res][:o['n']]; R=set(res)
    for rr,w in tk:
        e=sp(w)[1]
        if e!='-' and cut(e)[0] in R: F[rr if o['frow'] else '*'][cut(e)[0]]+=1
    ft={rr:quant(c,TH[o['fth']]) for rr,c in F.items()} if o['k'] else {}; bt={b:quant(c,TH[o['th']]) for b,c in B.items() if b[0]!='any'}; anyb={b[1]:quant(c,TH[o['th']]) for b,c in B.items() if b[0]=='any'}
    oj={rr:quant(c,TH[o['jth']]) for rr,c in O.items()}; cj=quant(rest,TH[o['jth']])
    cells=len(res)+len(strip)+sum(map(len,bt.values()))+(sum(map(len,ft.values())) if o['v']>0 else 0)+(sum(map(len,oj.values())) if o['jf'] else 0)+(len(cj) if o['jb'] else 0); CACHE[key]=(res,strip,ft,bt,anyb,oj,cj,cells); return CACHE[key]
def build(o,seed):
    rng=random.Random(seed); SQ=seqs(o['words'],o['n']+(o['k'] if o['words']=='every' else 0)); W={}; st=collections.Counter(); cum={k:list(np.cumsum(v)) for k,v in TH.items()}; ct,cf,cj_=cum[o['th']],cum[o['fth']],cum[o['jth']]; rs,cols=o['rows'],o['cols']; R_=lambda:rng.random()*.99999
    cw=cnt([w for pg in C.PG for l in pg for w in l]); NN=sum(cw.values()); pw=(cw['daiin']/NN,cw['s']/NN) if o['wh'] and sec in('herbalA','pharma') else (0,0)
    for h in (0,1):
        res,strip,ft,bt,anyb,oj,cj,cells=tables(h,o); st['cells']=max(st['cells'],cells); favs={}; ALL=res+strip if o['words']=='every' else strip; Rk=set(res)
        for f,ls in HL[h]:
            g=grp(f); need=sum(len(l) for _,l in ls); notes=[]
            while len(notes)<need:
                for b in rng.sample(SQ[g],len(SQ[g])): L_=need if o['loc']==0 else o['loc']; s=rng.randrange(max(1,len(b)-L_)); notes+=b[s:s+L_]
                if o['loc']==0: break
            notes=(notes*3)[:need]; rng.shuffle(notes); it=iter(notes*2); key=FOL(f) if o['unit']=='folio' else f
            if o['k'] and key not in favs: rr='y' if 'y' in ft else '*' if '*' in ft else 'mid'; favs[key]=[ft[rr][bisect(cf,R_())] for _ in range(o['nf'])]
            pg=[]; seen=[]
            for para,ln in ls:
                out=[]; prev=pf=None; up=pg[-1] if pg else []; n=len(ln)
                for i in range(n):
                    r=rowf(rs,prev,i,n,para); u=rng.random(); st['n']+=1; w=None
                    if i and u<pw[0]+pw[1]: w='daiin' if u<pw[0] else 's'; fr=''; st['fill']+=1
                    elif seen and rng.random()<o['rw']: w=rng.choice(seen); fr=sp(w)[0]; st['glance']+=1
                    elif up and rng.random()<o['ra']: w=rng.choice(up[max(0,i-1):i+2] or up); fr=sp(w)[0]; st['glance']+=1
                    else:
                        if rng.random()<o['v'] or (o['lastf'] and i==n-1 and n>2):
                            e=rng.choice(favs[key]) if rng.random()<o['fav'] and not(o['lastf'] and i==n-1) else ft[r if o['frow'] else '*'][bisect(cf,R_())]; st['fill']+=1
                        else: x=next(it); e=ALL[x%len(ALL)]; st['fill' if e in Rk else 'note']+=1
                        c_=colf(cols,e); fr=None
                        if seen and rng.random()<o['rf']: b=sp(rng.choice(seen))[0]; fr=b if split(b+e)==(b,e) else None
                        if fr is None and o['rp'] and pf is not None and rng.random()<o['rp'] and split(pf+e)==(pf,e): fr=pf
                        if fr is None: fr=(bt.get((r,c_)) or anyb[c_])[bisect(ct,R_())]
                        if o['jf'] and HI.match(fr) and (o['jp'] or r!='para') and rng.random()<o['jf']:
                            b=oj[r if o['jrow'] and r in oj else '*' if not o['jrow'] else 'other'][bisect(cj_,R_())]+fr; fr=b if split(b+e)==(b,e) else fr
                        w=fr+e
                        if o['jb'] and rng.random()<o['jb']:
                            z=cj[bisect(cj_,R_())]; q=split(w+z)
                            if q[0]==fr and q[1] and cut(q[1])==(e,z): w+=z; st['run']+=1
                    out.append(w); seen.append(w); prev,pf=w,fr
                pg.append(out)
            W[f]=pg
    return [W[f] for f in C.names],st
exec(_g[_g.index("def parse(a):"):_g.index("if __name__")])
if __name__=='__main__':
    for d in('work/t112_res3','work/t112_txt'): os.makedirs(BASE+d,exist_ok=True)
    if ARGV[2]=='cut':
        E=cnt(C.m['_E']); n=sum(E.values()); s=collections.Counter(); r=collections.Counter()
        for e,c in E.items():
            if e!='-': a,b=cut(e); s[a]+=c; r[b]+=c*(b!='')
        print(sec,'simple',len(s),[(k,round(100*v/n,1)) for k,v in s.most_common(40)]); print('run on after',round(sum(r.values())/n,3),[(k,v) for k,v in r.most_common(30)]); sys.exit()
    for line in (sys.stdin if ARGV[2]=='-' else [' '.join(ARGV[2:])]):
        a=line.split()
        if a: r=run(a[0],parse(a[1:])); pickle.dump(r,open(BASE+f'work/t112_res3/{sec}@{a[0]}.pkl','wb'))
