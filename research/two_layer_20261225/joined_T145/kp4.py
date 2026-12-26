"""T145, third step: one card as kp3, but one page a kind with many endings, and finer rhymes ranked by how common they are. Card row = kind with small word, first sound, said already, number."""
import kp3; from kp3 import *; import re
VO=lambda v:'a' if v[0] in 'aäâ' and v[:2] not in('ai','ay','au') else 'i' if v[:2] in('ei','ai','ay','ie') or v[0] in 'iyî' else 'u' if v[0] in 'uüû' or v[:2] in('au','eu') else 'o' if v[0] in 'oöô' else 'e'
CO=lambda c:'' if not c else 'n' if c[0] in 'nm' else 'r' if c[0]=='r' else 'l' if c[0]=='l' else 's' if c[0] in 'szS' else 'h' if c[0] in 'Xhf' else 't' if c[0] in 'td' else 'k'
def fine(v,c): return VO(v)+CO(c)
class Sys:
    def __init__(s,streams,sides,rows=36,ne=36,places=54,secs=None,join=0):
        s.R,s.E=orders(sides,nf=80,ne=ne,secs=secs); s.join=join; s.P={}; s.W={}
        for k,v in streams.items():
            c=collections.defaultdict(C); [c[KIND[x[0]]].update([x[1]]) for x in v if x[0] in KIND]; s.W[k]={m:[w for w,_ in c[m].most_common(places if m!='d' else 18)] for m in c}; s.P[k]={(m,w):i for m in c for i,w in enumerate(s.W[k][m])}
        r=C()
        for k,v in streams.items():
            q=C(fine(b,c) for x in v[:9000] if x[0] in SPELL and (KIND.get(x[0]),x[1]) not in s.P[k] for a,b,c in syllables(x[1])[:2]); t=sum(q.values()) or 1; [r.update({a:b/t}) for a,b in q.items()]
        s.rh={a:i for i,(a,_) in enumerate(r.most_common())}
        c=C()
        for k,v in streams.items():
            q=C(m[0] for m in s.mean(v[:9000],k)); t=sum(q.values()); [c.update({a:b/t}) for a,b in q.items()]
        must=[('K',g,'') for g in('k','t','ch','sh','d')]+[('S',x) for x in CON]+[('A',),('N',)]; keep=must+[m for m,_ in c.most_common() if m not in must][:max(0,rows-len(must))]; s.rows=sorted(keep,key=lambda m:-c[m]); s.ix={m:i for i,m in enumerate(s.rows)}
    def mean(s,items,sec):
        said={}; named={}; last=None
        for k,l,rel,num in items:
            if (k,l)==last and k!='number': continue
            last=(k,l)
            if k=='number':
                for x in str(num): yield (('N',),int(x),rel)
                continue
            m=KIND.get(k); i=s.P[sec].get((m,l)) if m else None
            if i is None:
                if k not in SPELL: continue
                sy=syllables(l)[:2]; sy=sy[:1] if l in named else sy; named[l]=1
                for a,b,c in sy: yield (('S',con(a)),s.rh.get(fine(b,c),0),rel)
                continue
            if said.get(i)==(m,l) and rel!='not': yield (('A',),i,rel); continue
            said[i]=(m,l); yield (('K',m,rel),i,rel)
def write4(items,sec,Y,para,free,ct):
    out=[[] for _ in para]; y=0; x=0.; g=Y.mean(items,sec); it=None; lk=None
    while y<len(para):
        if it is None: it=next(g,None)
        if it is None: break
        m,i,rel=it; o=out[y]; pl=place(o[-1] if o else '',not o,para[y])
        if m not in Y.ix: ct['small word lost']+=1; m=(m[0],m[1],'')
        f=Y.R[pl][Y.ix[m]]; E_=Y.E[shp(f)]; t=f+E_[i%len(E_)]; ct['ending shared']+=i>=len(E_)
        w=wd(t)+(SP if o else 0)
        if x+w<=free[y] or not o: o.append(t); x+=w; it=None; ct['vords']+=1; ct[m[0]]+=1; continue
        if len(o)>2 and o[-1][-2:] in('ar','or'): o[-1]=o[-1][:-1]+'m'
        y+=1; x=0.
    return out
