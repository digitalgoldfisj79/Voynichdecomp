"""T116: the tables as printed, one file a section; and Q1/Q2: scribe.py fed the engine's own throws must write the engine's own pages. python3 t116_print_tables.py SEC"""
import sys,os,json,random as _rnd; sec=sys.argv[1]; os.environ['SECN']=sec; NEWLISTS=True; PF_ROW='other'; exec(open('/home/claude/fresh_20261223/scripts/t116_lib.py').read())
res,strip,ft,bt,oj,cj,cells=tables(0,o); WL={}
for g,bs in BOOK.items():
    c=collections.Counter(); q={b:[l for l,p,_ in T9[b] if p in('noun','verb','adj')] for b in bs}
    for b in bs: c.update({w:x/len(q[b])/len(bs) for w,x in cnt(q[b]).items()})
    WL[str(g)]=[w for w,_ in c.most_common(o['n'])]
def lines_of(L): return [(f,[(bool(p),l) for p,l in ls]) for f,ls in L]
T=dict(sec=sec,books={str(k):v for k,v in BOOK.items()},words=WL,strip=strip,fillers=res,ft=ft,bare=cj,cells=cells,fronts={f'{r}|{k}':[d[t] for t in range(18)] for (r,k),d in bt.items() if r!='any'},written=lines_of(HL[0]),counted=lines_of(HL[1]))
json.dump(T,open(BASE+f'work/t116_print_{sec}.json','w')); T=json.load(open(BASE+f'work/t116_print_{sec}.json'))
sys.path.insert(0,BASE+'scripts'); import t116_scribe as S
LOG=[]
class R(_rnd.Random):
    def getrandbits(s,k): return super().getrandbits(k)
    def randint(s,a,b): v=super().randint(a,b); LOG.append(('d',v)); return v
    def random(s): v=super().random(); LOG.append(('r',v)); return v
class M:   # stands in for the module inside build()
    Random=R
    def __getattr__(s,k): return getattr(_rnd,k)
random=M(); tot=bad=0; trip=pair=0; nn=ng=0; amb=0
for seed in range(5):
    LOG.clear(); W,st=build(o,7000+seed); dv=[v for t,v in LOG if t=='d']; rv=[v for t,v in LOG if t=='r']; di=iter(dv); ri=iter(rv); byname=dict(zip(C.names,W)); KEY=build.key
    throw=lambda:(next(di),next(di)); close=lambda:next(ri)<.67
    for h in (0,1):
        TT=T if h==0 else None
        if h==1: r_,s_,f_,b_,_,c_,_=tables(1,o); TT=dict(ft=f_,bare=c_,fillers=r_,strip=s_,fronts={f'{r}|{k}':[d[t] for t in range(18)] for (r,k),d in b_.items() if r!='any'})
        for f,ls in HL[h]:
            pass_=[(bool(p),len(l)) for p,l in ls]; notes=[TT['strip'][x] for x in KEY[f]]
            # the engine throws once more at the head of each page, after the seven or more for the page's own, and does not use it: skip it
            st_=dict(fill=0,front=0,idle=False)
            def th():
                if st_['front']==4 and not st_['idle']: st_['idle']=True; throw()
                v=throw()
                if st_['fill']<3: st_['fill']+=1
                elif st_['front']<4 and sum(v)!=7: st_['front']+=1
                return v
            lg=[]; out,own,ownf=S.page(TT,pass_,notes,th,close,lg,lambda:next(ri)); v_=[x for x in lg if x['what']=='vord']; pair+=sum(x['closed'] for x in v_); trip+=sum(x['closed'] and y['closed'] for x,y in zip(v_,v_[1:]))
            tot+=sum(map(len,out)); bad+=sum(a!=b for x,y in zip(out,byname[f]) for a,b in zip(x,y))+sum(len(x)!=len(y) for x,y in zip(out,byname[f]))
            back=S.readback(TT,out); nn+=len(notes); ng+=(back==notes)*len(notes); amb+=len(TT['strip'])!=len(set(TT['strip']))
    left=sum(1 for _ in di)+sum(1 for _ in ri)
print(f"{sec:8s} vords {tot} different {bad}  closed up {pair} of which behind a pair {trip}  throws left over {left}  notes {nn} read back in order {ng}  double endings on a strip {amb}  words {[len(v) for v in WL.values()]} endings {len(strip)} entries {cells}",flush=True)
