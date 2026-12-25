"""T112 generator 4. python3 t112_gen4.py SEC TAG key=value ...
NOTE   : next note -> its simple ending off the strip; front off the fronts table (row = what stands before, column = kind of ending, throw).
FILLER : one of k reserved endings (own table by row and throw), or a front standing bare (six of them); or (va) the ending of the vord right above if that is a filler; or (fav) one of the folio's own favourite filler vords.
GLANCE : (rw) copy a vord in sight, (ra) copy the vord above.
OPENER : (jf) keep only the last bench or tall sign of the front and set an opener before it, off a list for tall, bench and bench-with-tall; qo only after y or at a line's start (else o).
RUN-ON : (jo after o, jb after l r) a short filler written straight on; reader cuts the ending after its first closing letter."""
import os,sys; ARGV=list(sys.argv); sec=ARGV[1]; os.environ['SECN']=sec
_g=open('/home/claude/fresh_20261223/scripts/t112_gen2.py').read(); exec(_g[_g.index("exec(open("):_g.index("DEF=dict(")]); exec(_g[_g.index("TH={"):_g.index("CACHE={}")])
from bisect import bisect
DEF=dict(v=.65,k=8,m=2,bare=1,fav=.2,nf=2,favw=1,unit='folio',va=0.,rw=.05,ra=.02,rf=0.,jf=.15,jo=.4,jb=.12,jy=0.,n=40,loc=60,words='content',rows='R5',cols='K3',th='P21',fth='P21',jth='T11',reps=2,save=0,seed=0,lastf=1,wh=0,qy=1,rp=0.,js=0.,ffr=0.)
def cut(e):
    m=re.match(r'e+dy?(?=$|.)',e)
    if m and (len(m.group(0))==len(e) or e[m.end()-1]=='y'): return m.group(0),e[m.end():]
    m=re.match(r'(e*(?:[ao]e*)*(?:i+)?)([lrnmsyg])',e)
    if m and 'd' not in m.group(0): return m.group(0),e[m.end():]
    m=re.match(r'(e*(?:[ao]e*)*)(d.*)$',e)
    if m and m.group(1): return m.group(1),m.group(2)
    return e,''
CACHE={}
ALT='ckh|cth|cph|cfh'; LAST=re.compile(r'^(.*)(ckh|cth|cph|cfh|ch|sh|k|t|p|f)([^ktpf]*)$')
def typ(g): return 'both' if len(g)==3 else 'bench' if g in('ch','sh') else 'tall'
def body(f):
    m=LAST.match(f)
    if not m: return None
    a,b,c=m.groups()
    if b=='sh' or b=='ch' or len(b)==3 or b in 'ktpf': return a,b,c
def tables(h,o):
    key=(h,)+tuple(o[k] for k in('k','n','rows','cols','th','fth','jth','m','bare'))
    if key in CACHE: return CACHE[key]
    L=HL[1-h]; tk=[(rowf(o['rows'],ln[i-1] if i else None,i,len(ln),para),w) for _,ls in L for para,ln in ls for i,w in enumerate(ln) if WOK.fullmatch(w) and (i==0 or WOK.fullmatch(ln[i-1]))]
    ec=collections.Counter(); rest=collections.Counter(); O=collections.defaultdict(collections.Counter); F=collections.defaultdict(collections.Counter); B=collections.defaultdict(collections.Counter); bare=collections.Counter()
    for rr,w in tk:
        f,e=sp(w)
        if e=='-': bare[f]+=1; continue
        a,b=cut(e); ec[a]+=1
        if b: rest[b]+=1
        q=body(f)
        if q and q[0]: O[typ(q[1])][q[0]]+=1
        B[(rr,colf(o['cols'],a))][f]+=1; B[('any',colf(o['cols'],a))][f]+=1
    r=[e for e,_ in ec.most_common()]; res=r[:o['k']]; res+=[e for e in ('am','om','an') if e not in res][:o['m']]; strip=[e for e in r if e not in res][:o['n']]; R=set(res)
    for rr,w in tk:
        e=sp(w)[1]
        if e=='-':
            if o['bare']: F[rr]['-']+=1
        elif cut(e)[0] in R: F[rr][cut(e)[0]]+=1
    ft={rr:quant(c,TH[o['fth']]) for rr,c in F.items()}; bt={b:quant(c,TH[o['th']]) for b,c in B.items() if b[0]!='any'}; anyb={b[1]:quant(c,TH[o['th']]) for b,c in B.items() if b[0]=='any'}
    oj={t:quant(c,TH[o['jth']]) for t,c in O.items()}; cj=quant(rest,TH[o['jth']]); bq=quant(bare,TH['D6'])
    cells=len(res)+len(strip)+sum(map(len,bt.values()))+sum(map(len,ft.values()))+(sum(map(len,oj.values())) if o['jf'] else 0)+len(cj)+6*o['bare']; CACHE[key]=(res,strip,ft,bt,anyb,oj,cj,bq,cells); return CACHE[key]
def build(o,seed):
    rng=random.Random(seed); SQ=seqs(o['words'],o['n']+(o['k'] if o['words']=='every' else 0)); W={}; st=collections.Counter(); cum={k:list(np.cumsum(v)) for k,v in TH.items()}; ct,cf,cj_=cum[o['th']],cum[o['fth']],cum[o['jth']]; rs,cols=o['rows'],o['cols']; R_=lambda:rng.random()*.99999
    cw=cnt([w for pg in C.PG for l in pg for w in l]); NN=sum(cw.values()); pw=cw['daiin']/NN if o['wh'] and sec in('herbalA','pharma') else 0
    for h in (0,1):
        res,strip,ft,bt,anyb,oj,cj,bq,cells=tables(h,o); st['cells']=max(st['cells'],cells); favs={}; favF={}; ALL=res+strip if o['words']=='every' else strip; Rk=set(res); mid='y' if ('y' in ft) else 'mid'
        def front(r,e):
            c_=colf(cols,e); return (bt.get((r,c_)) or anyb[c_])[bisect(ct,R_())]
        for f,ls in HL[h]:
            g=grp(f); need=sum(len(l) for _,l in ls); notes=[]
            while len(notes)<need:
                for b in rng.sample(SQ[g],len(SQ[g])): L_=need if o['loc']==0 else o['loc']; s=rng.randrange(max(1,len(b)-L_)); notes+=b[s:s+L_]
                if o['loc']==0: break
            notes=(notes*3)[:need]; rng.shuffle(notes); it=iter(notes*2); key=FOL(f) if o['unit']=='folio' else f
            if key not in favs:
                fv=[]
                while len(fv)<o['nf']:
                    rr=mid if len(fv)%2==0 or 'other' not in ft else 'other'; e=ft[rr][bisect(cf,R_())]
                    if e!='-': fv.append(front(rr,e)+e if o['favw'] else e)
                favs[key]=fv; favF[key]={}
            pg=[]; seen=[]; notesset=set()
            for para,ln in ls:
                out=[]; prev=pf=None; up=pg[-1] if pg else []; n=len(ln)
                for i in range(n):
                    r=rowf(rs,prev,i,n,para); st['n']+=1; w=None; lastfill=o['lastf'] and i==n-1 and n>2
                    if i and rng.random()<pw: w='daiin'; fr='d'; st['fill']+=1
                    elif seen and not lastfill and r!='para' and rng.random()<o['rw']: w=rng.choice(seen); fr=sp(w)[0]; st['glance']+=1
                    elif up and not lastfill and r!='para' and rng.random()<o['ra']: w=up[min(i,len(up)-1)]; fr=sp(w)[0]; st['glance']+=1
                    else:
                        fr=None
                        if rng.random()<o['v'] or lastfill:
                            st['fill']+=1; e=None
                            if not lastfill and r!='para' and rng.random()<o['fav']: e=rng.choice(favs[key]); fr=sp(e)[0] if o['favw'] else None; e=sp(e)[1] if o['favw'] else e
                            elif up and not lastfill and rng.random()<o['va']: a=cut(sp(up[min(i,len(up)-1)])[1])[0]; e=a if a in Rk else None
                            if e is None: e=ft[r][bisect(cf,R_())]
                            if e=='-': w=bq[min(5,int(rng.random()*6))]; fr=w
                        else: x=next(it); e=ALL[x%len(ALL)]; st['fill' if e in Rk else 'note']+=1
                        if w is None:
                            if fr is None and seen and rng.random()<o['rf']: b=sp(rng.choice(seen))[0]; fr=b if split(b+e)==(b,e) else None
                            if fr is None and o['ffr'] and r!='para' and rng.random()<o['ffr']:
                                c_=colf(cols,e)
                                if c_ not in favF[key]: favF[key][c_]=anyb[c_][bisect(ct,R_())]
                                fr=favF[key][c_]; fr=fr if split(fr+e)==(fr,e) else None
                            if fr is None:
                                fr=front(r,e)
                                if o['jf'] and rng.random()<o['jf']:
                                    q=body(fr)
                                    if q:
                                        a=oj[typ(q[1])][bisect(cj_,R_())]
                                        if o['qy'] and a[0]=='q' and not(prev is None or gl(prev)[-1]=='y'): a=a[1:]
                                        if o['qy'] and r=='para': a=q[0]
                                        b=a+q[1]+q[2]; fr=b if split(b+e)==(b,e) else fr
                            if o['js'] and r!='para' and HI.match(fr) and rng.random()<o['js']:
                                for _ in range(4):
                                    e2=ft[r][bisect(cf,R_())]
                                    if e2=='-' or e2[-1] not in 'olry': continue
                                    x2=front(r,e2)+e2
                                    if len(gl(x2))<=3 and split(x2+fr+e)[1]==e: fr=x2+fr; st['run']+=1; break
                            w=fr+e; z_=e[-1]; pj=o['jo'] if z_ in 'oae' else o['jb'] if z_ in 'lr' else o['jy']
                            if pj and rng.random()<pj:
                                z=cj[bisect(cj_,R_())]; q=split(w+z)
                                if q[0]==fr and q[1] and cut(q[1])==(e,z): w+=z; st['run']+=1
                    out.append(w); seen.append(w); prev,pf=w,fr
                pg.append(out)
            W[f]=pg
    return [W[f] for f in C.names],st
exec(_g[_g.index("def parse(a):"):_g.index("if __name__")])
if __name__=='__main__':
    for d in('work/t112_res4','work/t112_txt'): os.makedirs(BASE+d,exist_ok=True)
    if ARGV[2]=='cut':
        E=cnt(C.m['_E']); n=sum(E.values()); s=collections.Counter(); r=collections.Counter()
        for e,c in E.items():
            if e!='-': a,b=cut(e); s[a]+=c; r[b]+=c*(b!='')
        print(sec,'simple',len(s),[(k,round(100*v/n,1)) for k,v in s.most_common(40)]); print('run on after',round(sum(r.values())/n,3),[(k,v) for k,v in r.most_common(30)]); sys.exit()
    if ARGV[2]=='serve':
        for line in sys.stdin:
            a=line.split(); r=run(a[0],parse(a[1:]),False); pickle.dump(r,open(BASE+f'work/t112_res4/{sec}@{a[0]}.pkl','wb')); print(r['score'],r['cells'],r['within'],flush=True)
        sys.exit()
    for line in (sys.stdin if ARGV[2]=='-' else [' '.join(ARGV[2:])]):
        a=line.split()
        if a: r=run(a[0],parse(a[1:])); pickle.dump(r,open(BASE+f'work/t112_res4/{sec}@{a[0]}.pkl','wb'))
