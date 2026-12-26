"""T147: THE JOINED CARD. The word sheet gives the ending (one list for all fronts). The card gives the front: row = what it says, column = place on the line, block = how the ending opens. Orders only, half 0. No dice, no padding."""
import kp4; from kp4 import *
def ekind(e,blocks): return '-' if blocks==1 else e[0] if blocks==4 else ('ao' if e[0] in 'ao' else 'ey')
FR=('','k','ch','d','t','sh','ok','qok','s')
class Joined(Sys):
    def __init__(s,streams,sides,rows=36,places=36,blocks=4,secs=None,deal=None):
        s.R={}; s.P={}; s.W={}; s.blocks=blocks; en=C(); fr=collections.defaultdict(C)
        for i in sides:
            if secs and F.SIDES[i]['section'] not in secs: continue
            for y,l in enumerate(V.MS[i]):
                for j,w in enumerate(l):
                    f,e=cut(w); pl=place(l[j-1] if j else '',j==0,F.SIDES[i]['para'][y])
                    if not e or e[0] not in 'aeoy': continue
                    e=re.sub('m$','r',e); en[e]+=1; fr[pl,ekind(e,blocks)][f]+=1
        for k,v in streams.items():
            c=collections.defaultdict(C); [c[KIND[x[0]]].update([x[1]]) for x in v if x[0] in KIND]; s.W[k]={m:[w for w,_ in c[m].most_common(places if m!='d' else 18)] for m in c}; s.P[k]={(m,w):i for m in c for i,w in enumerate(s.W[k][m])}
        r=C()
        for k,v in streams.items():
            q=C(fine(b,c) for x in v[:9000] if x[0] in SPELL and (KIND.get(x[0]),x[1]) not in s.P[k] for a,b,c in syllables(x[1])[:2]); t=sum(q.values()) or 1; [r.update({a:b/t}) for a,b in q.items()]
        s.rh={a:i for i,(a,_) in enumerate(r.most_common())}; ne=max(places,len(s.rh))
        s.E=[e for e,_ in en.most_common(400) if all(cut(f+e)==(f,e) for f in FR)][:ne]
        c=C(); byk=collections.defaultdict(C)
        for k,v in streams.items():
            L=[(m,i) for m,i,_ in s.mean(v[:9000],k)]; t=len(L)
            for m,i in L: c[m]+=1/t; byk[ekind(s.E[i],blocks)][m]+=1/t
        must=[('K',g,'') for g in('k','t','ch','sh','d')]+[('S',x) for x in CON]+[('A',),('N',)]; keep=must+[m for m,_ in c.most_common() if m not in must][:max(0,rows-len(must))]; s.rows=sorted(keep,key=lambda m:-c[m]); s.ix={m:i for i,m in enumerate(s.rows)}
        tot=sum(fr.values(),C()); rnd=random.Random(deal) if deal is not None else None
        for p in 'PLyno':
            for b in sorted({ekind(e,blocks) for e in s.E}):
                ok=lambda f:(p=='P' or not re.search('[pf]',f)) and all(cut(f+x)==(f,x) for x in s.E)
                o=[f for f,_ in fr[p,b].most_common() if ok(f)]; o+=[f for f,_ in tot.most_common() if ok(f) and f not in o]; o=o[:len(s.rows)]
                if rnd: rnd.shuffle(o)
                rk=sorted(s.rows,key=lambda m:(-byk[b][m],s.ix[m])); s.R[p,b]=dict(zip(rk,o)); assert len(set(o))==len(s.rows)
        s.cells=len(s.R)*len(s.rows)
import random
def write7(items,sec,Y,para,free,ct,keep=None):
    out=[[] for _ in para]; y=0; x=0.; g=Y.mean(items,sec); it=None
    while y<len(para):
        if it is None: it=next(g,None)
        if it is None: break
        m,i,rel=it; o=out[y]; pl=place(o[-1] if o else '',not o,para[y])
        if m not in Y.ix: ct['small word lost']+=1; m=(m[0],m[1],'')
        e=Y.E[i]; f=Y.R[pl,ekind(e,Y.blocks)][m]; t=f+e; w=wd(t)+(SP if o else 0)
        if x+w<=free[y] or not o:
            o.append(t); x+=w; it=None; ct['vords']+=1; ct[m[0]]+=1
            if keep is not None: keep.append((y,len(o)-1,m,i))
            continue
        if len(o)>2 and o[-1][-2:] in('ar','or'): o[-1]=o[-1][:-1]+'m'
        y+=1; x=0.
    if y<len(para) and False: pass
    return out
def read7(lines,Y,para):
    """from the written lines alone: (line, place, row, ending number)"""
    inv={k:{f:m for m,f in v.items()} for k,v in Y.R.items()}; ei={e:i for i,e in enumerate(Y.E)}; r=[]
    for y,l in enumerate(lines):
        for j,w in enumerate(l):
            w2=re.sub('m$','r',w) if j==len(l)-1 else w; pl=place(l[j-1] if j else '',j==0,para[y]); f,e=cut(w2)
            r.append((y,j,inv.get((pl,ekind(e,Y.blocks)),{}).get(f) if e in ei else None,ei.get(e)))
    return r
