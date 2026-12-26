"""T144: the Hand, second form. END18 after tall and bench signs; CORE10 (no e) after d, chd, shd and alone. Names: cth/ckh + consonant, then ch + rhyme, then (longer names) the next consonant."""
import sys; sys.path.insert(0,'/home/claude/gen2/scripts'); import g13_hand as H1; from g13_hand import *
END18='y ol aiin edy or ar ey eey ain al eol eedy o ody air eody eor eeol'.split(); CORE='y ol aiin or ar ain al o air ody'.split()
P2=dict(k='kch',t='tch',ch='chd',sh='shd',d='s'); ROOM=dict(k=(18,18),t=(18,18),ch=(18,10),sh=(18,10),d=(10,10))
KIND2=dict(KIND)
class Lists2:
    def __init__(s,stream,room=ROOM,kind=KIND2):
        c=collections.defaultdict(C)
        for k,l,_,n in stream:
            if k!='name' and k in kind: c[kind[k]][('#%d'%n) if k=='number' else l]+=1
        s.pl={}; s.words={}
        for k in c:
            w=[l for l,_ in c[k].most_common(sum(room[k]))]; s.words[k]=w
            for i,l in enumerate(w): s.pl[k,l]=(0,i) if i<room[k][0] else (1,i-room[k][0])
DEF=dict(op=True,again=True,run=False,spell=('thing','name'),nsyl=2,joinkinds=('quality','number','measure'),cap=7,elide=True,para=True,hook='kt',fill=True,nameop=False,END18=END18,CORE=CORE,relbench=True,span=99,alter=False)
def rel2(m,rel,cfg):
    if not cfg['op'] or rel=='': return m
    if m[0] in 'kt': return {'and':'qo','of':'o','if':'l','not':'ol'}[rel]+m
    if m[0] in 'cs' and len(m)>1: return ({'if':'l','not':'ol'}.get(rel,'') if cfg['relbench'] else '')+m
    return {'not':'ol'}.get(rel,'')+m
def hand2(items,L,ct,cfg):
    said={}; n=0; E18=cfg['END18']; CO=cfg['CORE']; named={}
    for k,l,rel,num in items:
        if k=='P': said={}; named={}; continue
        if k=='number': l='#%d'%num
        m=KIND2.get(k); p=L.pl.get((m,l)) if m else None; new=rel=='if'
        if p is None:
            if k not in cfg['spell'] : ct['dropped']+=1; continue
            ct['items']+=1; ct['decisions']+=1+(cfg['nameop'] and rel!='')
            if l in named and cfg['again']: ct['again']+=1; ct['decisions']+=1; yield 'N',new,[(named[l],False)]; continue
            ct['exceptions']+=1; ct['spelled']+=1; S=syl(l); u=[]; q=lambda o:(lambda i:('cth','ckh')[i//9]+CO[i%9])(CONS.index(cons(o)))
            u.append((({'and':'qo','of':'o'}.get(rel,'') if cfg['nameop'] else '')+q(S[0][0]),False)); r=rhyme(S[0][1],S[0][2]); u.append(('ch'+E18[RHY.index(r)],False)); ct['syllables']+=1; named[l]=u[0][0]
            if len(S)>1 and cfg['nsyl']>1: u.append((q(S[1][0]),False)); ct['syllables']+=1
            yield 'N',new,u; continue
        ct['items']+=1; ct['decisions']+=1+(rel!=''); big=p[0]==0 and m!='d' or P2[m] in('kch','tch') and p[0]==1; e=(E18 if big else CO)[p[1]]; n+=1; key=(m,)+p
        if cfg['again'] and e[0] in 'ao' and said.get(e,(0,0))[0]==key and n-said[e][1]<=cfg['span'] and rel!='not': ct['decisions']+=1; ct['again']+=1; said[e]=(key,n); yield 'A',new,[(e,False)]; continue
        said[e]=(key,n); ct['lookups']+=1; yield k,new,[(rel2(P2[m] if p[0] else m,rel,cfg)+e,False)]
def lay2(system,streams,lists,seed=0,cfg={},pick=None,secmap=None,free=None,keep=None):
    cfg=dict(DEF,**cfg); R=random.Random(seed); ct=Count(); at={}; pages=[]; n=lambda v:len(GL.findall(v)); rec=[]
    for i,S in enumerate(F.SIDES):
        s=SEC[i]; para=S['para']; out=[[] for _ in para]; pages.append(out)
        if pick is not None and i not in pick: continue
        src=(secmap or {}).get(s,s); st=streams[src]
        if s not in at: at[s]=R.randrange(len(st))
        flag=[False]
        def feed():
            while True:
                if flag[0]: flag[0]=False; yield ('P','P','',None)
                yield st[at[s]%len(st)]; at[s]+=1
        g=system(feed(),lists[src],ct,cfg)
        def vords():
            v=None; vk=None; vnew=True
            for k,new,us in g:
                for j,(t,_) in enumerate(us):
                    if v is not None and v[-1]!='o' and vk in cfg['joinkinds'] and k!='N' and j==0 and not new:
                        a=v[:-1] if cfg['elide'] and v[-1]=='y' and re.match('[kt]',t) and len(v)>2 else v
                        if n(a+t)<=cfg['cap']: v=a+t; vk=k; ct['joined']+=1; continue
                    if v is not None: yield v,vnew
                    v=t; vk=k; vnew=new
        vg=vords(); y=0; x=0.; pend=None; fr=FREE[i]
        while y<len(para):
            if pend is None: pend=next(vg)
            v,new=pend; o=out[y]
            if not o and para[y]:
                flag[0]=y>0
                if cfg['para']: ct['exceptions']+=1; ct['tall']+=1; v=re.sub('^(qo|ol|o|l)?([kt])(?!h)',lambda m:(m[1] or '')+{'k':'p','t':'f'}[m[2]],v) if re.match('(qo|ol|o|l)?[kt](?!h)',v) else 'p'+v
            elif not o and cfg['hook'] and not new:
                if v[0] in cfg['hook'] or (cfg['hook']=='all' and v[:2] in('ch','sh')): ct['exceptions']+=1; ct['hooks']+=1; v=('d' if v[0] in 'cs' else 'y')+v
            w=wd(v)+(SP if o else 0)
            if x+w<=fr[y] or not o: o.append(v); x+=w; pend=None; ct['vords']+=1; continue
            left=fr[y]-x-SP
            if cfg['fill'] and left>=wd('am'): o.append('dam' if left>=wd('dam') else 'am'); ct['vords']+=1; ct['fillers']+=1; ct['exceptions']+=1
            y+=1; x=0.
    return pages,ct
if __name__=='__main__':
    import g12_dev as V; st=streams(); mk=lambda **k:{s:Lists2(v,**k) for s,v in st.items()}; L=mk()
    for nm,c in [('hand2',{}),('spell names only',dict(spell=('name',))),('no spelling',dict(spell=())),('cap 8',dict(cap=8)),('join doing too',dict(joinkinds=('quality','number','measure','doing'),cap=8)),('join all',dict(joinkinds=('quality','number','measure','doing','thing','body','trouble','time'),cap=8)),('no again',dict(again=False)),('hook all',dict(hook='all')),('no hook fill tall',dict(hook='',fill=False,para=False)),('one consonant',dict(nsyl=1))]:
        b,ct=lay2(hand2,st,L,0,c); V.show(nm,[b]); print('      ',{k:round(100*v/ct['vords']) for k,v in ct.items()})
        if nm in('hand2','join all'): print('      ',' / '.join(' '.join(l) for l in b[20][:4])); print('      ',' / '.join(' '.join(l) for l in b[-8][:3]))
