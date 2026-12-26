"""T145: the two joined. Word -> ending and kind (Kinds and Places v1); place -> which form of the front says 'nothing', 'and', 'in' (the idea of Baseline v1's rows by place). No dice."""
import sys; sys.path.insert(0,'/home/claude/gen2/scripts'); import kp; from kp import *
# place: P first of a paragraph, L first of a line, y after a vord ending in y, n after n l r (m), o after anything else. Order: no small word, and, in
FORM={'k':dict(P=('','qo','o'),L=('qo','o',''),y=('qo','o',''),n=('o','qo',''),o=('o','','qo')),'t':dict(P=('','qo','o'),L=('','o','qo'),y=('o','qo',''),n=('o','qo',''),o=('o','','qo')),
      'c':dict(P=('','',''),L=('d','',''),y=('','',''),n=('','',''),o=('','','')),'s':dict(P=('','',''),L=('','d','d'),y=('','',''),n=('','',''),o=('','',''))}
REST={'of':'ol','for':'l','if':'y','not':'al','or':'or'}; IX={'':0,'and':1,'in':2}
def fam(g): return g[0] if g[0] in 'kt' else 'c' if g[:2]=='ch' else 's' if g[:2]=='sh' else None
def form(g,rel,pl,on=True):
    f=fam(g)
    if f is None: return {'of':'ol','if':'y','not':'al','or':'or'}.get(rel,'')
    if rel in REST: return REST[rel]
    if not on: return kp.HOOK['tall' if f in 'kt' else 'bench'].get(rel,'') if rel else ''
    return FORM[f][pl][IX[rel]]
def place(prev,first,para): return 'P' if first and para else 'L' if first else 'y' if prev[-1]=='y' else 'n' if prev[-1] in 'nlrm' else 'o'
def units2(items,S,ct,sw):
    """-> (kind, rel, [('w',sign,ending) or ('x',literal) or ('a',sign,ending,full?)])"""
    said={}; named={}; last=None
    for k,l,rel,num in items:
        if (k,l)==last and k!='number': continue
        last=(k,l); ct['decisions']+=1+(rel!='')
        if k=='number': ct['numbers']+=1; ct['items']+=1; yield 'number',rel,[('x','sdy' if num==0 else ''.join('s'+FIG[x] for x in str(num)))]; continue
        m=KIND.get(k); p=S.pl.get((m,l)) if m else None
        if p is None:
            if k not in SPELL: ct['dropped']+=1; continue
            ct['items']+=1; ct['exceptions']+=1; ct['decisions']+=1
            if l in named: ct['said again']+=1; yield 'spelled',rel,[('x',named[l])]; continue
            u=spelled(l,S.P); u[0]=kp.HOOK['bench'].get(rel,'')+u[0]; ct['syllables']+=len(u); ct['decisions']+=2*len(u); named[l]=u[0]; yield 'spelled',rel,[('x',x) for x in u]; continue
        g,e=p; ct['items']+=1; again=False
        if e[0] in 'ao': ct['decisions']+=1; again=said.get(e)==p and rel!='not'
        said[e]=p
        if again: yield 'again',rel,[('a',g,e,rel)]
        else: ct['lookups']+=1; yield k,rel,[('w',g,e,rel)]
def vords2(items,S,ct,sw,cap):
    """writing together; -> list of parts, only the first part takes a front by place"""
    v=None; vk=None; ln=0
    for k,rel,us in units2(items,S,ct,sw):
        for j,t in enumerate(us):
            plain=t[1] if t[0]=='x' else t[1]+t[2]
            if v is not None and j==0 and rel=='' and k not in('spelled','again') and vk not in('spelled','again') and not(k==vk=='number') and ln_end!='o':
                ct['decisions']+=1
                if ln+n(plain)<=cap: v.append(('x',plain)); ln+=n(plain); ln_end=plain[-1]; vk=k; ct['written together']+=1; continue
            if v is not None: yield v
            v=[t]; vk=k; ln=n(plain); ln_end=plain[-1]
    if v is not None: yield v
def say(v,pl,prev,sw,ct=None):
    t=v[0]; tail=''.join(x[1] for x in v[1:])
    if t[0]=='x': return t[1]+tail
    if t[0]=='a':
        if not(sw.get('lone') and pl in('P','L','y')) and prev!=t[2]:
            if ct is not None: ct['said again']+=1
            return t[2]+tail
        if ct is not None: ct['lookups']+=1
    return form(t[1],t[3],pl,sw.get('form',True))+t[1]+t[2]+tail
def write_side2(items,S,para,free,ct,sw={},cap=7):
    out=[[] for _ in para]; y=0; x=0.; g=vords2(items,S,ct,sw,cap); v=None
    while y<len(para):
        if v is None:
            v=next(g,None)
            if v is None: break
        o=out[y]; pl=place(o[-1] if o else '',not o,para[y]); t=say(v,pl,o[-1] if o else '',sw)
        if para[y]: h=head(t,not o); t=h
        w=wd(t)+(SP if o else 0)
        if x+w<=free[y] or not o:
            say(v,pl,o[-1] if o else '',sw,ct); ct['decisions']+=(1 if para[y] else 0)+(v[0][0]!='x' and fam(v[0][1]) is not None and sw.get('form',True)); ct['exceptions']+=bool(para[y] and t!=say(v,pl,o[-1] if o else '',sw)); o.append(t); x+=w; v=None; ct['vords']+=1; continue
        ct['decisions']+=1
        if len(o)>2 and o[-1][-2:] in('ar','or'): o[-1]=o[-1][:-1]+'m'; ct['exceptions']+=1
        y+=1; x=0.
    return out
