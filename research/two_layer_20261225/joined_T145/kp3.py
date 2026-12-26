"""T145: ONE CARD. Row = what the front says (from the source), column = where the vord stands (from the manuscript, order only). Ending = place on the list, or rhyme, or figure. No dice, no padding."""
import sys,re,collections,json; sys.path.insert(0,'/home/claude/gen2/scripts'); import kp; from kp import *; from g02_look import cut
import g12_dev as V, t136_fair as F
def place(prev,first,para): return 'P' if first and para else 'L' if first else 'y' if prev[-1]=='y' else 'n' if prev[-1] in 'nlrm' else 'o'
shp=lambda f: 'bare' if f=='' else 'tall' if re.search('(k|t|p|f)h?$',f) or re.search('[ktpf]ch$|c[ktpf]h$',f) else 'bench' if re.search('[cs]h$',f) else 'd'
GOODF=re.compile('^[a-z]*$')
def orders(sides,nf=60,ne=18,secs=None):
    """half 0 only: per place the fronts in order; per shape of front the endings in order"""
    fr=collections.defaultdict(C); en=collections.defaultdict(C)
    for i in sides:
        if secs and F.SIDES[i]['section'] not in secs: continue
        for y,l in enumerate(V.MS[i]):
            for j,w in enumerate(l):
                f,e=cut(w); pl=place(l[j-1] if j else '',j==0,F.SIDES[i]['para'][y])
                if e: fr[pl][f]+=1
                if e and f+e==w and cut(f+e)==(f,e): en[shp(f)][e]+=1
    ends={s:[e for e,_ in c.most_common(200) if e[-1]!='m' and cut({'bare':'','tall':'k','bench':'ch','d':'d'}[s]+e)[1]==e][:ne] for s,c in en.items()}
    tot=sum((fr[p] for p in fr),C()); R={}
    for p in 'PLyno':
        ok=lambda f: (p=='P' or not re.search('[pf]',f)) and cut(f+'aiin')==(f,'aiin') and cut(f+'y')==(f,'y') and cut(f+'ol')==(f,'ol')
        o=[f for f,_ in fr[p].most_common() if ok(f)]; o+=[f for f,_ in tot.most_common() if ok(f) and f not in o]; R[p]=o[:nf]
    return R,ends
class Card:
    def __init__(s,sheets,streams,R,E,n=40):
        """rows: commonest meanings of the sources taken together"""
        s.R=R; s.E=E; c=C(); s.n=n
        for k,v in streams.items():
            q=C(m[0] for m in meanings(v[:12000],sheets[k],None)); t=sum(q.values()); [c.update({a:b/t}) for a,b in q.items()]
        rows=[m for m,_ in c.most_common()]; must=[('K',g,'') for g in('k','kch','t','tch','ch','chd','sh','shd','d')]+[('S',x) for x in CON]+[('A',),('N',)]
        keep=[m for m in rows if m in must]+[m for m in rows if m not in must][:max(0,n-len(must))]; s.rows=sorted(keep,key=lambda m:-c[m]); s.ix={m:i for i,m in enumerate(s.rows)}; s.share=c
def meanings(items,S,card):
    """items -> (what the front says, place number, for 'said already' the full vord too)"""
    said={}; named={}; last=None; n_=0
    for k,l,rel,num in items:
        if (k,l)==last and k!='number': continue
        last=(k,l)
        if k=='number':
            for x in str(num): yield (('N',),int(x),None)
            continue
        m=KIND.get(k); p=S.no.get((m,l)) if m else None
        if p is None:
            if k not in SPELL: continue
            sy=syllables(l)[:2]
            if l in named: sy=sy[:1]
            named[l]=1
            for a,b,c in sy: yield (('S',con(a)),RHY.index(rhyme(b,c)),None)
            continue
        g,i=p
        if said.get(i)==p and rel!='not': yield (('A',),i,None); continue
        said[i]=p; yield (('K',g,rel),i,None)
def number(S):
    S.no={}
    for m in S.words:
        c=C()
        for w,g,e in S.words[m]: S.no[m,w]=(g,c[g]); c[g]+=1
    return S
def write_side3(items,S,card,para,free,ct,fig=None):
    out=[[] for _ in para]; y=0; x=0.; g=meanings(items,S,card); it=None
    while y<len(para):
        if it is None: it=next(g,None)
        if it is None: break
        m,i,_=it; o=out[y]; pl=place(o[-1] if o else '',not o,para[y])
        if m not in card.ix: ct['small word lost']+=1; m=(m[0],m[1],'')
        f=card.R[pl][card.ix[m]]; E_=card.E[shp(f)]; t=f+E_[i%len(E_)]
        if o and t==o[-1]: ct['same twice']+=1
        w=wd(t)+(SP if o else 0)
        if x+w<=free[y] or not o: o.append(t); x+=w; it=None; ct['vords']+=1; ct[m[0]]+=1; continue
        if len(o)>2 and o[-1][-2:] in('ar','or'): o[-1]=o[-1][:-1]+'m'
        y+=1; x=0.
    return out
