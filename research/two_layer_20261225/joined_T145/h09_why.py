"""T146 diagnostic: no word carried; same writer, same half-0 counts by section and place. What does front/ending dependence cost?"""
from h07_dice import *; import kp6
h=V.H[0]
def counts():
    P=collections.defaultdict(C); E1=collections.defaultdict(C); E2=collections.defaultdict(C); W_=collections.defaultdict(C)
    for i in h:
        s=SEC[i]
        for y,l in enumerate(V.MS[i]):
            for j,w in enumerate(l):
                f,e=kp6.cut(w)
                if not e: continue
                pl=kp6.place(l[j-1] if j else '',j==0,F.SIDES[i]['para'][y]); e=re.sub('m$','r',e) ; P[s,pl][f]+=1; E1[s,kp6.shp(f)][e]+=1; E2[s,f][e]+=1; W_[s,pl][(f,e)]+=1
    return P,E1,E2,W_
import re; P,E1,E2,W_=counts(); alls={}
def dr(c,R): return R.choices(list(c),weights=list(c.values()))[0]
def free(mode,seed):
    R=random.Random(seed); pages=[]
    for i,S in enumerate(F.SIDES):
        s=SEC[i]
        if i not in h: pages.append([[] for _ in S['para']]); continue
        out=[]
        for y,pa in enumerate(S['para']):
            o=[]; x=0.
            while True:
                pl=kp6.place(o[-1] if o else '',not o,pa); c=P[s,pl] or P[s,'o']
                if mode=='whole': f,e=dr(W_[s,pl] or W_[s,'o'],R)
                else: f=dr(c,R); e=dr(E1[s,kp6.shp(f)] if mode=='shape' else E2[s,f],R)
                t=f+e; w=kp6.wd(t)+(kp6.SP if o else 0)
                if x+w>kp.WD['free'][i][y] and o: break
                o.append(t); x+=w
            if len(o)>2 and o[-1][-2:] in('ar','or'): o[-1]=o[-1][:-1]+'m'
            out.append(o)
        pages.append(out)
    return pages
A={'free, ending by shape':'shape','free, ending by exact front':'exact','whole vords by place':'whole'}; B={k:[free(m,90+i) for i in range(3)] for k,m in A.items()}
a=json.load(open(F.B+'work/t134_books.json'))['S'][:3]; Rr=g42.raw(dict(B,ms=[V.MS]*6,**{'Baseline v1':a}),'h09',h); T=Rr['ms'].mean(0); D=g42.dist(Rr,T); json.dump({k:[[p for i,p in enumerate(b) if i in h] for b in v] for k,v in B.items()},open('/home/claude/gen2/work/h09.json','w'))
for k in list(B)+['Baseline v1']:
    g=Rr[k].mean(0)-T; p=V.plain((B.get(k) or a)[0]); print(f"{k:28s} 42: {D[k].mean():.2f} ({D[k].std(ddof=1):.2f}) types {p['types']} once {p['once']} len {p['length']} Hf {p['Hfront']} He {p['Hend']} |",' '.join(f'{g42.K[j]}{g[j]:+.1f}' for j in np.argsort(-abs(g))[:7]))
p=V.plain(V.MS); print('ms',p)
