"""T112 generator. python3 t112_gen.py SEC TAG key=value ... ; writes nothing unless save=1; prints the card.
A vord = front + ending. What the ending is, in order of asking:
  VALUE  (share v): one of k reserved endings, the commonest ones; the folio has two favourites, used a share fav of the time
  REUSE  (share re): the ending of a vord he can see (above = the line above, any = anywhere on the side)
  NOTE   : next note from the list; its line on the strip gives the ending
The front: dice and fronts table as before, or (share rf) the front of a vord he can see; whole vord copied with share rw."""
import os,sys; ARGV=list(sys.argv); sec=ARGV[1]; os.environ['SECN']=sec
exec(open('/home/claude/fresh_20261223/scripts/t112_lib.py').read()); C=card(sec)
DEF=dict(v=0.,k=8,fav=0.,unit='folio',re=0.,rf=0.,rw=0.,see='any',n=78,loc=60,words='content',ft7=1,hv=5,tv=6,rep3=3,whole=1,line2=0,reps=3,save=0,seed=0,vflat=0.)
T9=pickle.load(open(BASE+'work/t105_counts.pkl','rb')); T9['women Bruges']=[(w,'noun','') for w in pickle.load(open(BASE+'work/t107_women.pkl','rb'))]
BOOK={'herbalA':{0:['GART 1487 full']},'herbalB':{0:['GART 1487 full']},'pharma':{0:['Breslau','Ortolf']},'stars':{0:['Health 1443','Mainau c1400','Practica 1496']},'sky':{0:['Health 1443','Mainau c1400','Practica 1496']},'bathing':{0:['bath Health 1443','bath Breslau','bath Ortolf'],1:['women Bruges'],2:['water Six Names c1400','water Prayer book 1400-50','water Gospel book 1402','water Sermons 14c']}}[sec]
GR={75:0,84:0,78:0,81:0,76:1,83:1,77:1,82:1,79:2,80:2}
def grp(f): return GR[int(FOL(f)[1:])] if sec=='bathing' else 0
def seqs(words,n):
    out={}
    for g,bs in BOOK.items():
        q={b:[l for l,p,_ in T9[b] if p in('noun','verb','adj') or (words=='every' and p in('function','noun','verb','adj','name'))] for b in bs}; c=collections.Counter(); [c.update({w:x/len(q[b])/len(bs) for w,x in cnt(q[b]).items()}) for b in bs]
        rk={w:i for i,(w,_) in enumerate(c.most_common(n))}; out[g]=[[rk[w] for w in q[b] if w in rk] for b in bs]
    return out
def half_layouts():
    fo=sorted({FOL(f) for f in C.names},key=lambda x:int(x[1:])); h={x:i%2 for i,x in enumerate(fo)}; return [[p for p in C.L if h[FOL(p[0])]==i] for i in (0,1)]
HL=half_layouts(); ROWK={}
def tabs(L,k,n,o):
    """tables counted on one half: reserved endings, strip, fronts table, usual fronts"""
    c=collections.Counter(sp(w)[1] for _,ls in L for _,l in ls for w in l if WOK.fullmatch(w) and sp(w)[1]!='-' and not(o['whole'] and sec in('herbalA','pharma') and w in('daiin','s'))); r=[e for e,_ in c.most_common()]
    val=r[:k]; strip=r[k:k+n]; vw=np.array([c[e] for e in val],float) if k else np.array([]); vw=vw/vw.sum() if k else vw; vw=(1-o['vflat'])*vw+o['vflat']/max(k,1) if k else vw
    pr=[f'p{i}' for i in range(len(r))]; nn=min(len(r),k+n); l1,l2,u2,_=leaves10(L,pr[:nn],o['hv'],o['tv'],2); return val,vw,strip,l2,u2
def build(o,seed):
    rng=random.Random(seed); nr=np.random.default_rng(seed); SQ=seqs(o['words'],o['n']); W={}; st=collections.Counter()
    A_=sec in('herbalA','pharma') and o['whole']; cw=cnt([w for pg in C.PG for l in pg for w in l]); NN=sum(cw.values()); pw={'daiin':cw['daiin']/NN,'s':cw['s']/NN} if A_ else {}
    for h in (0,1):
        val,vw,strip,l2,u2=tabs(HL[1-h],o['k'] if o['v']>0 else 0,o['n'],o); favs={}
        for f,ls in HL[h]:
            g=grp(f); need=sum(len(l) for _,l in ls); notes=[]
            while len(notes)<need:
                for b in rng.sample(SQ[g],len(SQ[g])): L_=need if o['loc']==0 else o['loc']; s=rng.randrange(max(1,len(b)-L_)); notes+=b[s:s+L_]
                if o['loc']==0: break
            notes=(notes*3)[:need]; rng.shuffle(notes); it=iter(notes*2); key=FOL(f) if o['unit']=='folio' else f
            if o['v']>0 and key not in favs: favs[key]=nr.choice(len(val),2,p=vw)
            pg=[]; seen=[]; owe=0
            for para,ln in ls:
                out=[]; prev=pf=None; up=pg[-1] if pg else []
                for i in range(len(ln)):
                    vis=(up[max(0,i-1):i+2] if o['see']=='above' else seen) ; r=row_of(prev,i==0,para); st['n']+=1; u=rng.random(); w=None
                    if pw and i and u<pw['daiin']+pw['s']: w='daiin' if u<pw['daiin'] else 's'; fr=None; st['note']+=1
                    if w is None and vis and rng.random()<o['rw']: w=rng.choice(vis); fr=sp(w)[0]; st['reuse']+=1
                    if w is None:
                        d=(rng.randint(1,6),rng.randint(1,6)); K_=kind(d,o['hv'],o['tv'])
                        if K_=='repeat' and d[0]>o['rep3']: K_='table'
                        if rng.random()<o['v']:
                            fa=favs[key]; e=val[fa[int(rng.random()<.5)]] if rng.random()<o['fav'] else val[nr.choice(len(val),p=vw)]; st['value']+=1
                        elif vis and rng.random()<o['re']:
                            e=sp(rng.choice(vis))[1]; e=e if e!='-' else strip[next(it)%len(strip)]; st['reuse']+=1
                        else: x=next(it); e=strip[x%len(strip)]; st['note']+=1; st['clash']+=x>=len(strip)
                        q=KIND['K2'](e); fr=None
                        if vis and rng.random()<o['rf']:
                            c=sp(rng.choice(vis))[0]; fr=c if split(c+e)==(c,e) else None
                        if fr is None:
                            if K_=='repeat' and pf is not None: fr=pf
                            elif K_=='head' and i>0 and (e,r=='y') in u2: fr=u2[(e,r=='y')]
                            else:
                                fr=l2[(r,q)].get((sum(d),)) or ''
                                if K_=='tail' and pf and split(fr+pf+e)==(fr+pf,e): fr=fr+pf
                        w=fr+e
                    out.append(w); seen.append(w); prev,pf=w,fr
                pg.append(out)
            W[f]=pg
    return [W[f] for f in C.names],st
def parse(a):
    o=dict(DEF)
    for x in a: k,v=x.split('='); o[k]=type(DEF[k])(float(v)) if not isinstance(DEF[k],str) else v
    return o
def run(tag,o,show=True):
    Z=[];R=[];S_=[]
    for i in range(o['reps']):
        W,st=build(o,112000+1000*o['seed']+i); z,r=C.z(W); Z.append(z); R.append(r); S_.append(st)
        if o['save']: open(BASE+f'work/t112_txt/{sec}@{tag} - {i:02d}.txt','w').write('\n'.join(' '.join(w for w in l if WOK.fullmatch(w)) for pg in W for l in pg)+'\n')
    t=[total(z) for z in Z]; m={k:float(np.mean([z[k] for z in Z])) for k in Z[0]}; res=dict(sec=sec,tag=tag,o=o,score=float(np.mean(t)),sd=float(np.std(t,ddof=1)) if len(t)>1 else 0,z=m,raw={k:float(np.mean([r[k] for r in R])) for k in R[0]},within=sum(abs(v)<=2 for v in m.values()),note=np.mean([s['note']/s['n'] for s in S_]),clash=np.mean([s['clash']/s['n'] for s in S_]))
    if show: print(f"{sec:8s} {tag:34s} {res['score']:.2f} ({res['sd']:.2f}) within2 {res['within']:2d} notes {res['note']:.0%} |",' '.join(f"{k.replace('bunch, ','b.').replace('lean of ','lean ')}:{v:+.1f}" for k,v in sorted(m.items(),key=lambda x:-abs(x[1]))[:9]),flush=True)
    return res
if __name__=='__main__':
    os.makedirs(BASE+'work/t112_txt',exist_ok=True); os.makedirs(BASE+'work/t112_res',exist_ok=True)
    for line in (sys.stdin if ARGV[2]=='-' else [' '.join(ARGV[2:])]):
        a=line.split()
        if a: r=run(a[0],parse(a[1:])); pickle.dump(r,open(BASE+f'work/t112_res/{sec}@{a[0]}.pkl','wb'))
