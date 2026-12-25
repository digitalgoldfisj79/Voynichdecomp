"""T112 generator 2. A vord is one of
 FILLER  (share v): a whole vord from the filler table (row, throw); its ending is one of the reserved endings. The folio's own two favourites are used a share fav of the time.
 GLANCE  (share rw): copy a whole vord he can see (any = this side so far, above = the line above).
 NOTE    : ending from the strip, front from the fronts table (row, kind of ending, throw).
Openers (share op): set an opener (six, second die) before the last vord's front, or before the front thrown.
Again (share rp): the last front again.
"""
import os,sys; ARGV=list(sys.argv); sec=ARGV[1]; os.environ['SECN']=sec
exec(open('/home/claude/fresh_20261223/scripts/t112_lib.py').read()); C=card(sec)
_s=open(BASE+'scripts/t112_gen.py').read(); exec(_s[_s.index("T9=pickle"):_s.index("def tabs(")])
DEF=dict(v=.6,k=8,m=0,fav=.2,nf=2,unit='folio',fm='w',rw=0.,ra=0.,re=0.,op=0.,opsrc='cell',rp=0.,n=78,loc=60,words='content',rows='R5',cols='K2',th='T11',fth='T11',reps=2,save=0,seed=0,wh=0,fop=0.,frp=0.,favr=0)
TH={'T11':[(6-abs(s-7))/36 for s in range(2,13)],'P21':[1/36]*6+[2/36]*15,'F18':[1/18]*18,'D6':[1/6]*6,'F12':[1/12]*12,'P36':[1/36]*36}
def rowf(s,prev,i,n,para):
    if s=='R12':
        if i==0: return 'para' if para else 'line'
        return 'y' if prev.endswith('dy') else 'n' if prev.endswith('n') else 'yo' if prev.endswith('y') else 'l' if prev.endswith('l') else 'rso' if prev[-1] in 'rso' else 'other'
    if s=='R13':
        if i==0: return 'para' if para else 'line'
        return 'y' if prev.endswith('dy') or prev.endswith('n') else 'lrso' if prev[-1] in 'lrso' else 'other'
    if s=='R11':
        if i==0: return 'para' if para else 'line'
        return 'y' if prev.endswith('dy') or prev.endswith('n') else 'other'
    if s=='R10':
        if i==0: return 'para' if para else 'line'
        return 'y' if prev.endswith('dy') else 'other'
    if s=='R9':
        if i==0: return 'para' if para else 'line'
        g=glyphs(prev); return 'y' if g[-1]=='y' and (len(g)<2 or g[-2] not in ('k','t','p','f')) else 'other'
    if s!='R7' and s!='R4':
        if i==0: return 'para' if para else 'line'
        if s in('R5','R6','R8') and i==n-1 and n>2: return 'last'
        e=glyphs(prev)[-1]
        if s=='R3' : return 'mid'
        if s=='R5': return 'y' if e=='y' else 'other'
        if s=='R6': return 'y' if e=='y' else 'lr' if e in('l','r') else 'other'
        if s=='R8': return e if e in('y','n','r','l') else 'other'
    if i==0: return 'para' if para else 'line'
    e=glyphs(prev)[-1]; return (e if e in('y','n','r','l') else 'other') if s=='R7' else ('y' if e=='y' else 'other')
def colf(s,e):
    if s=='K1': return '*'
    if s=='K2': return KIND['K2'](e)
    c=e[0] if e!='-' else '-'
    if s=='K3': return 'e' if c=='e' else 'a' if c=='a' else 'o'
    if s=='K4': return c if c in 'eay' else 'o'
    if s=='K5': return 'edy' if e in('edy','eedy') else c if c in 'eay' else 'o'
HI=re.compile(r'(ckh|cth|cph|cfh|ch|sh|k|t|p|f)')
def quant(c,ps):
    """give each outcome of the throw one entry so that the shares come as near as they can"""
    T=sum(c.values()); d={k:v/T for k,v in c.items()}; out=[None]*len(ps)
    for i in sorted(range(len(ps)),key=lambda i:-ps[i]):
        k=max(d,key=lambda k:(d[k],k)); out[i]=k; d[k]-=ps[i]
    return out
CACHE={}
def tables(h,o):
    key=(h,)+tuple(o[k] for k in('k','m','n','rows','cols','th','fth','fm','wh'))
    if key in CACHE: return CACHE[key]
    L=HL[1-h]; tk=[(rowf(o['rows'],ln[i-1] if i else None,i,len(ln),para),w) for _,ls in L for para,ln in ls for i,w in enumerate(ln) if WOK.fullmatch(w) and (i==0 or WOK.fullmatch(ln[i-1]))]
    ec=cnt(sp(w)[1] for _,w in tk); r=[e for e,_ in ec.most_common()]; res=[e for e in r if e!='-'][:o['k']]
    if o['m']: res+=[e for e in r if e.endswith('m') and e not in res][:o['m']]
    strip=[e for e in r if e not in res and e!='-'][:o['n']]; R=set(res)
    F=collections.defaultdict(collections.Counter); B=collections.defaultdict(collections.Counter); E_=collections.Counter(); O=collections.Counter()
    for rr,w in tk:
        f,e=sp(w)
        if e in R: F[rr][w]+=1; E_[e]+=1
        if e!='-': B[(rr,colf(o['cols'],e))][f]+=1; B[('any',colf(o['cols'],e))][f]+=1
        m=HI.search(f)
        if m and m.start(): O[f[:m.start()]]+=1
    ft={rr:quant(c,TH[o['fth']]) for rr,c in F.items()}; bt={b:quant(c,TH[o['th']]) for b,c in B.items() if b[0]!='any' }
    q=quant(O,TH['D6']); cells=len(res)+len(strip)+6*(o['op']>0 or o['fop']>0)+sum(map(len,bt.values()))+(sum(map(len,ft.values())) if o['v']>0 else 0)
    anyb={b[1]:quant(c,TH[o['th']]) for b,c in B.items() if b[0]=='any'}; CACHE[key]=(res,strip,ft,bt,q,cells,anyb); return CACHE[key]
def build(o,seed):
    rng=random.Random(seed); SQ=seqs(o['words'],o['n']); W={}; st=collections.Counter(); pt,pf_=TH[o['th']],TH[o['fth']]; rowsch,cols=o['rows'],o['cols']; nT,nF=range(len(pt)),range(len(pf_)); ct=list(np.cumsum(pt)); cf=list(np.cumsum(pf_))
    from bisect import bisect
    for h in (0,1):
        res,strip,ft,bt,opn,cells,anyb=tables(h,o); st['cells']=max(st['cells'],cells); favs={}; R=set(res); allf=[w for rr in ft for w in ft[rr]]
        for f,ls in HL[h]:
            g=grp(f); need=sum(len(l) for _,l in ls); notes=[]
            while len(notes)<need:
                for b in rng.sample(SQ[g],len(SQ[g])): L_=need if o['loc']==0 else o['loc']; s=rng.randrange(max(1,len(b)-L_)); notes+=b[s:s+L_]
                if o['loc']==0: break
            notes=(notes*3)[:need]; rng.shuffle(notes); it=iter(notes*2); key=FOL(f) if o['unit']=='folio' else f
            if o['v']>0 and key not in favs: rr='y' if 'y' in ft else 'mid' if 'mid' in ft else 'other'; favs[key]=[(ft[rr] if o['favr']==0 else ft['other'] if j%2 and 'other' in ft else ft[rr])[bisect(cf,rng.random()*.99999)] for j in range(o['nf'])]
            pg=[]; seen=[]; seenF=[]
            for para,ln in ls:
                out=[]; prev=pf=None; up=pg[-1] if pg else []; n=len(ln)
                for i in range(n):
                    r=rowf(rowsch,prev,i,n,para); u=rng.random(); st['n']+=1; w=None
                    if seen and u<o['rw']: w=rng.choice(seen); fr=sp(w)[0]; st['glance']+=1
                    elif up and u<o['rw']+o['ra']: w=rng.choice(up[max(0,i-1):i+2] or up); fr=sp(w)[0]; st['glance']+=1
                    else:
                        fill=rng.random()<o['v']
                        if fill and o['fm']=='w':
                            w=rng.choice(favs[key]) if (rng.random()<o['fav'] and r not in('para',)) else ft[r][bisect(cf,rng.random()*.99999)]; fr,e=sp(w); st['fill']+=1
                            if o['fop'] and rng.random()<o['fop']:
                                c=rng.choice(opn)+fr
                                if split(c+e)==(c,e) and HI.match(fr): fr=c; w=fr+e
                            elif o['frp'] and pf and rng.random()<o['frp'] and split(pf+e)==(pf,e): fr=pf; w=fr+e
                        else:
                            if fill: e=sp(ft[r][bisect(cf,rng.random()*.99999)])[1]; st['fill']+=1
                            elif seen and rng.random()<o['re']: e=sp(rng.choice(seen))[1]; e=e if e!='-' else strip[next(it)%len(strip)]; st['glance']+=1
                            else: x=next(it); e=strip[x%len(strip)]; st['note']+=1
                            c_=colf(cols,e); fr=(bt.get((r,c_)) or anyb[c_])[bisect(ct,rng.random()*.99999)]
                            if o['rp'] and pf is not None and rng.random()<o['rp'] and split(pf+e)[1]==e: fr=pf
                            elif o['op'] and rng.random()<o['op']:
                                b=pf if o['opsrc']=='last' and pf else fr
                                if HI.match(b): c=rng.choice(opn)+b; fr=c if split(c+e)==(c,e) else fr
                            w=fr+e
                    out.append(w); seen.append(w); prev,pf=w,fr
                pg.append(out)
            W[f]=pg
    return [W[f] for f in C.names],st
def parse(a):
    o=dict(DEF)
    for x in a: k,v=x.split('='); o[k]=v if isinstance(DEF[k],str) else type(DEF[k])(float(v))
    return o
def run(tag,o,show=True):
    Z=[];R=[];S_=[]
    for i in range(o['reps']):
        W,st=build(o,112000+1000*o['seed']+i); z,r=C.z(W); Z.append(z); R.append(r); S_.append(st)
        if o['save']: open(BASE+f'work/t112_txt/{sec}@{tag} - {i:02d}.txt','w').write('\n'.join(' '.join(w for w in l if WOK.fullmatch(w)) for pg in W for l in pg)+'\n')
    t=[total(z) for z in Z]; m={k:float(np.mean([z[k] for z in Z])) for k in Z[0]}; res=dict(sec=sec,tag=tag,o=o,score=float(np.mean(t)),sd=float(np.std(t,ddof=1)) if len(t)>1 else 0,z=m,raw={k:float(np.mean([r[k] for r in R])) for k in R[0]},within=sum(abs(v)<=2 for v in m.values()),note=np.mean([s['note']/s['n'] for s in S_]),cells=S_[0]['cells'])
    if show: print(f"{sec:8s} {tag:22s} {res['score']:.2f} ({res['sd']:.2f}) in2 {res['within']:2d} notes {res['note']:.0%} cells {res['cells']} |",' '.join(f"{k.replace('bunch, ','b.').replace('lean of ','lean ')}:{v:+.1f}" for k,v in sorted(m.items(),key=lambda x:-abs(x[1]))[:10]),flush=True)
    return res
if __name__=='__main__':
    os.makedirs(BASE+'work/t112_res2',exist_ok=True)
    for line in (sys.stdin if ARGV[2]=='-' else [' '.join(ARGV[2:])]):
        a=line.split()
        if a: r=run(a[0],parse(a[1:])); pickle.dump(r,open(BASE+f'work/t112_res2/{sec}@{a[0]}.pkl','wb'))
