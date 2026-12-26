"""T146: the joined card with a die. Row = what the front says, column = place; a box holds up to six cells of forms that mean the same. One throw a vord: light die -> front cell, dark die -> ending cell."""
import kp4; from kp4 import *; import random
def fill(target,forms,cells):
    """target: meaning -> share wanted (source). forms: list of (form, share in the manuscript). Every form goes to one meaning only: the one with most still to fill. Every meaning gets at least one form."""
    T=sum(target.values()); left={m:v/T for m,v in target.items()}; S=sum(v for _,v in forms) or 1; box={m:[] for m in target}; order=sorted(target,key=lambda m:-target[m]); fs=[(f,v/S) for f,v in forms]
    for i,(f,v) in enumerate(fs):
        empty=[m for m in order if not box[m]]
        m=max(left,key=lambda m:left[m]) if len(fs)-i>len(empty) or not empty else empty[0]
        if v==0 and not empty: break
        if v==0: m=empty[0]
        box[m].append((f,max(v,1e-5))); left[m]-=v
    if cells:
        for m in box:
            b=sorted(box[m],key=lambda x:-x[1])[:cells]; t=sum(v for _,v in b); q=[max(1,round(cells*v/t)) for _,v in b]
            while sum(q)>cells: j=max(range(len(q)),key=lambda j:q[j]-cells*b[j][1]/t if q[j]>1 else -9) if any(x>1 for x in q) else len(q)-1; q[j]-=1
            q=[x for x in q]; 
            while sum(q)<cells: j=max(range(len(q)),key=lambda j:cells*b[j][1]/t-q[j]); q[j]+=1
            box[m]=[(f,n_) for (f,_),n_ in zip(b,q) if n_>0]
    return box
class Dice(Sys):
    def __init__(s,streams,sides,rows=36,ne=36,places=36,secs=None,cells=6,nf=200,nend=200,rel=True):
        super().__init__(streams,sides,rows=rows,ne=ne,places=places,secs=secs); s.cells=cells
        fr=collections.defaultdict(C); en=collections.defaultdict(C)
        for i in sides:
            if secs and F.SIDES[i]['section'] not in secs: continue
            for y,l in enumerate(V.MS[i]):
                for j,w in enumerate(l):
                    f,e=cut(w); pl=place(l[j-1] if j else '',j==0,F.SIDES[i]['para'][y])
                    if e: fr[pl][f]+=1; en[shp(f)][re.sub('m$','r',e)]+=1
        tot=sum((fr[p] for p in fr),C()); stable=lambda f:all(cut(f+x)==(f,x) for x in('aiin','y','ol','edy'))
        cr=C(); ci=C()
        for k,v in streams.items():
            L=[(m if m in s.ix else (m[0],m[1],''),i) for m,i,_ in s.mean(v[:9000],k)]; n_=len(L) or 1
            for m,i in L: cr[m]+=1/n_; ci[i]+=1/n_
        s.F={}; s.G={}
        for p in 'PLyno':
            g=[(f,v) for f,v in fr[p].most_common() if stable(f) and (p=='P' or not re.search('[pf]',f))][:nf]; have={f for f,_ in g}; g+=[(f,0) for f,_ in tot.most_common() if f not in have and stable(f) and (p=='P' or not re.search('[pf]',f))][:80]; s.F[p]=fill({m:cr[m]+1e-6 for m in s.rows},g,cells)
        base=dict(bare='',tall='k',bench='ch',d='d')
        for h_ in('bare','tall','bench','d'):
            g=[(e,v) for e,v in en[h_].most_common() if cut(base[h_]+e)[1]==e][:nend]; have={e for e,_ in g}; g+=[(e,0) for e in s.E[h_] if e not in have]; s.G[h_]=fill({i:ci[i]+1e-6 for i in range(max(ne,len(s.rh)))},g,cells)
def pick(box,R): return R.choices([f for f,_ in box],weights=[v for _,v in box])[0]
def write5(items,sec,Y,para,free,ct,R,nodouble=True):
    out=[[] for _ in para]; y=0; x=0.; g=Y.mean(items,sec); it=None
    while y<len(para):
        if it is None: it=next(g,None); a,b=R.random(),R.random()
        if it is None: break
        m,i,rel=it; o=out[y]; pl=place(o[-1] if o else '',not o,para[y])
        if m not in Y.ix: ct['small word lost']+=1; m=(m[0],m[1],'')
        f=pick(Y.F[pl][m],R); e=pick(Y.G[shp(f)][i],R); t=f+e; w=wd(t)+(SP if o else 0)
        if x+w<=free[y] or not o: o.append(t); x+=w; it=None; ct['vords']+=1; ct[m[0]]+=1; continue
        if len(o)>2 and o[-1][-2:] in('ar','or'): o[-1]=o[-1][:-1]+'m'
        y+=1; x=0.
    return out
