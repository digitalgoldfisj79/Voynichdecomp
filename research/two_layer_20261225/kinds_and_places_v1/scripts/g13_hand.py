"""T144: THE HAND. Five kinds of thing (five fingers), eighteen places (the joints), and small hooks that say how a thing hangs on the one before. No dice.
unit = [relation][kind][place]; a name is spelled; a thing said already in the paragraph is written by its place alone."""
import re,sys; sys.path.insert(0,'/home/claude/gen2/scripts'); import g11_engine as E; from g11_engine import *
KIND=dict(thing='k',body='t',trouble='t',doing='ch',quality='sh',number='d',measure='d',time='d')
CONS='- s w b h k r m l g d f n sch z st p t'.split()      # the eighteen first sounds, in the order of the eighteen places
RHY='en er es e et ol an el al ar at on as o or ot a os'.split()
def cons(o):
    o=o.replace('S','sch').replace('X','h').replace('v','f').replace('j','g').replace('c','k').replace('q','k')
    for x in('sch','st'):
        if o.startswith(x): return x
    return o[0] if o and o[0] in CONS else '-'
class HandLists:
    """the Hand's words: for each kind the 18 (or 36) commonest of the source book, commonest first. Numbers have fixed places at the head of 'how much'."""
    def __init__(s,stream,pages=dict(k=2,t=2,ch=2,sh=2,d=1)):
        c=collections.defaultdict(C); 
        for k,l,_,n in stream:
            if k=='name': continue
            c[KIND[k]][('#%d'%n) if k=='number' else l]+=1
        s.pl={}; s.words={}
        for k in c: s.words[k]=[l for l,_ in c[k].most_common(18*pages[k])]; [s.pl.__setitem__((k,l),(i//18,i%18)) for i,l in enumerate(s.words[k])]
P2=dict(k='kch',t='tch',ch='chd',sh='shd')
def rel_(m,rel,cfg):
    """the hook of relation, set before the sign of the kind"""
    if not cfg['op']: return m
    if m[0] in 'kt': return {'':'','and':'qo','of':'o','if':'l','not':'ol'}[rel]+m
    if m[0] in 'cs' : return {'if':'l','not':'ol'}.get(rel,'')+m
    return {'not':'ol'}.get(rel,'')+m
def hand(items,L,ct,cfg):
    said={}; run=None
    for k,l,rel,num in items:
        if k=='P': said={}; run=None; yield 'P'; continue
        if k=='number': l='#%d'%num
        m=KIND.get(k); p=L.pl.get((m,l)) if m else None; new=rel=='if'
        if p is None:
            if k not in cfg['spell']: ct['dropped']+=1; continue
            ct['items']+=1; ct['decisions']+=1+(rel!=''); ct['exceptions']+=1; ct['spelled']+=1; u=[]
            for i,(o,v,c) in enumerate(syl(l)[:cfg['nsyl']]):
                r=rhyme(v,c); r={'e':'e','a':'a','o':'o'}[r[0]]+{'':'','r':'r','l':'l','n':'n','s':'s','t':'t'}[r[1:]]
                u.append((({'and':'qo','of':'o'}.get(rel,'') if i==0 and cfg['op'] else '')+('cth' if i==0 else 'ckh'),END[CONS.index(cons(o))],False)); u.append(('',END[RHY.index(r)],cfg['nameone'])); ct['syllables']+=1
            yield ('N',new,u); continue
        ct['items']+=1; ct['decisions']+=1+(rel!='')
        e=END[p[1]]; key=(m,)+p
        if cfg['again'] and said.get(p[1])==key and not(rel=='not'): ct['decisions']+=1; ct['again']+=1; yield ('A',new,[(({'and':'q','of':''}.get(rel,'') if cfg['qbare'] and e[0]=='o' else ''),e,False)]); continue
        said[p[1]]=key; ct['lookups']+=1; f=rel_(P2[m] if p[0] else m,rel,cfg)
        if cfg['run'] and run and m in('sh','d') and p[0]==0 and rel in('','and'): ct['kept']+=1; yield ('R',new,[(run,e,False)]); continue
        if m in 'kt': run=f
        yield (k,new,[(f,e,False)])
def lay(system,streams,lists,seed=0,cfg={},pick=None,secmap=None):
    """units -> vords -> lines. Joins what belongs together (a quality or a number with the thing after it), elides y inside a vord, breaks lines by width"""
    cfg=dict(dict(op=True,again=True,run=False,qbare=False,spell=('thing','name'),nsyl=1,joinkinds=('quality','number','measure'),cap=7,elide=True,nameone=False,para=True,hook=True,fill=True,END=None),**cfg); R=random.Random(seed); ct=Count(); at={}; pages=[]; n=lambda v:len(GL.findall(v))
    for i,S in enumerate(F.SIDES):
        s=SEC[i]; para=S['para']; out=[[] for _ in para]; pages.append(out)
        if pick is not None and i not in pick: continue
        src=(secmap or {}).get(s,s); st=streams[src]
        if s not in at: at[s]=R.randrange(len(st))
        def feed():
            while True:
                if flag[0]: flag[0]=False; yield ('P','P','',None)
                yield st[at[s]%len(st)]; at[s]+=1
        flag=[False]; g=system(feed(),lists[src],ct,cfg)
        def vords():
            v=None; vk=None; vnew=True
            for u in g:
                if u=='P': continue
                k,new,us=u
                for j,(f,e,jn) in enumerate(us):
                    t=f+e; can=v is not None and v[-1]!='o' and (jn or (vk in cfg['joinkinds'] and k in KIND and j==0)) 
                    if can:
                        a=v[:-1] if cfg['elide'] and v[-1]=='y' and not jn and f and f[0] in 'kt' and len(v)>1 else v
                        if jn or n(a+t)<=cfg['cap']: v=a+t; vk=k if j==len(us)-1 else 'N'; ct['joined']+=not jn; continue
                    if v is not None: yield v,vnew
                    v=t; vk=k; vnew=new
        vg=vords(); y=0; x=0.; pend=None; free=FREE[i]
        while y<len(para):
            if pend is None: pend=next(vg)
            v,new=pend; o=out[y]
            if not o and para[y]:
                flag[0]=y>0
                if cfg['para']: ct['exceptions']+=1; ct['tall']+=1; v=re.sub('^(qo|ol|o|l)?([kt])(?!h)',lambda m:(m[1] or '')+{'k':'p','t':'f'}[m[2]],v) if re.match('(qo|ol|o|l)?[kt](?!h)',v) else 'p'+v
            elif not o and cfg['hook'] and not new: ct['exceptions']+=1; ct['hooks']+=1; v=('y' if re.match('[kt]',v) else 'd' if v[:2] in('ch','sh') else 's' if v[0] in 'ao' else '')+v
            w=wd(v)+(SP if o else 0)
            if x+w<=free[y] or not o: o.append(v); x+=w; pend=None; ct['vords']+=1; continue
            left=free[y]-x-SP
            if cfg['fill'] and left>=wd('am'): o.append('dam' if left>=wd('dam') else 'am'); ct['vords']+=1; ct['fillers']+=1; ct['exceptions']+=1
            y+=1; x=0.
    return pages,ct
if __name__=='__main__':
    import g12_dev as V, csv, time
    st=streams(); L={s:HandLists(v) for s,v in st.items()}
    for nm,c in [('names in two vords',{}),('no names',dict(spell=())),('no names cap8',dict(spell=(),cap=8)),('only true names',dict(spell=('name',))),('x',{})] if len(sys.argv)>1 else [('hand',{}),('run',dict(run=True)),('no again',dict(again=False)),('no join',dict(joinkinds=())),('join more',dict(joinkinds=('quality','number','measure','doing'))),('cap 8',dict(cap=8,joinkinds=('quality','number','measure','doing'))),('names 2 syl',dict(nsyl=2)),('no hooks/fill/tall',dict(hook=False,fill=False,para=False)),('qbare',dict(qbare=True))]:
        b,ct=lay(hand,st,L,0,c); V.show(nm,[b]); print('      ',{k:round(100*v/ct['vords']) for k,v in ct.items()}); 
        if nm in('hand','run'): print('      ',' / '.join(' '.join(l) for l in b[20][:4])); print('      ',' / '.join(' '.join(l) for l in b[-8][:3]))
