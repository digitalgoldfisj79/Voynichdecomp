"""T146 step 2: a card for each section; boxes of six cells; a form goes only where one cell is about its true share. One throw a vord (light die: front, dark die: ending)."""
import kp5; from kp5 import *; import math
def cellfill(target,forms,cells=6,must=()):
    T=sum(target.values()); w={m:v/T/cells for m,v in target.items()}; free={m:cells for m in target}; box={m:[] for m in target}; S=sum(v for _,v in forms) or 1; fs=[(f,v/S) for f,v in forms if v>0]
    for f,v in fs:
        c=[(abs(math.log(k*w[m]/v)),-w[m],k,m) for m in free if free[m] for k in {max(1,min(free[m],round(v/w[m])))}]
        if not c: break
        d,_,k,m=min(c,key=lambda x:(round(x[0],1),x[1]))
        if d>1.1: continue
        box[m].append((f,k)); free[m]-=k
    spare=[f for f,v in forms if not any(f==g for b in box.values() for g,_ in b)]
    for m in sorted(target,key=lambda m:-target[m]):
        if not box[m]: box[m].append((spare.pop(0),cells)); free[m]=0
        while free[m]: # leftover cells go to the forms already in the box, in proportion
            j=min(range(len(box[m])),key=lambda j:box[m][j][1]/max(1e-9,dict(fs).get(box[m][j][0],1e-9))); box[m][j]=(box[m][j][0],box[m][j][1]+1); free[m]-=1
    return box
class Sec(Sys):
    """one section: its own word list, its own counts (half 0), its own boxes"""
    def __init__(s,sec,st,sides,rows=36,places=36,cells=6,own=0.75):
        super().__init__({sec:st[sec]},sides,rows=rows,ne=36,places=places); fr=collections.defaultdict(C); en=collections.defaultdict(C)
        lang=[k for k,v in LA.items() if F_NAME(sec) in v]; same=LA[lang[0]] if lang else None
        for i in sides:
            S=F.SIDES[i]; wgt=1. if SEC_[i]==sec else (0.15 if same is None or S['section'] in same else 0.)
            if not wgt: continue
            for y,l in enumerate(V.MS[i]):
                for j,w in enumerate(l):
                    f,e=cut(w)
                    if e: fr[place(l[j-1] if j else '',j==0,S['para'][y])][f]+=wgt; en[shp(f)][re.sub('m$','r',e)]+=wgt
        L=[(m if m in s.ix else (m[0],m[1],''),i) for m,i,_ in s.mean(st[sec][:12000],sec)]; cr=C(m for m,_ in L); ci=C(i for _,i in L); stable=lambda f:all(cut(f+x)==(f,x) for x in('aiin','y','ol','edy')); base=dict(bare='',tall='k',bench='ch',d='d'); s.F={}; s.G={}
        tot=sum(fr.values(),C())
        for p in 'PLyno':
            ok=lambda f:stable(f) and (p=='P' or not re.search('[pf]',f)); g=[(f,v) for f,v in fr[p].most_common() if ok(f)]; have={f for f,_ in g}; g+=[(f,0) for f,_ in tot.most_common() if f not in have and ok(f)]; g+=[(f,0) for f in s.R[p] if f not in {x for x,_ in g} and ok(f)]
            t={m:cr[m]+.5 for m in s.rows}; s.F[p]=cellfill(t,g,cells) if cells else kp5.fill(t,g,0)
        n=max([36,len(s.rh)]+[i+1 for i in ci])
        for h_ in base:
            g=[(e,v) for e,v in en[h_].most_common() if cut(base[h_]+e)[1]==e]; have={e for e,_ in g}; g+=[(e,0) for e in s.E[h_] if e not in have]; al=sum(en.values(),C()); have={e for e,_ in g}; g+=[(e,0) for e,_ in al.most_common() if e not in have and cut(base[h_]+e)[1]==e]
            t={i:ci[i]+.5 for i in range(n)}; s.G[h_]=cellfill(t,g,cells) if cells else kp5.fill(t,g,0)
LA=dict(A=('Herbal A','Pharmaceutical'),B=('Herbal B','Baths','Stars','Rosettes')); NM=dict(herbalA='Herbal A',herbalB='Herbal B',pharma='Pharmaceutical',baths='Baths',stars='Stars',rosettes='Rosettes')
F_NAME=lambda k:NM.get(k,'')
from g30_book import SEC as SEC_
