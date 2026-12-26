"""T144: the Hand, fourth form = third form + writing together what belongs together, y at the end becoming o inside. Own layer lay4 with counters."""
import sys; sys.path.insert(0,'/home/claude/gen2/scripts'); import g16_hand3 as H3; from g16_hand3 import *
D4=dict(op=True,again=True,spell=('thing','name'),nsyl=1,nameop=False,cap=7,together='qnd',para='first',hook='kt',fill=True,yo=True,END18=None,CORE=None)
def tog(a,ka,kb,rel,new,cfg):
    """do these two belong together? q quality+noun, n quantity after or before its thing, d doing+object with no small word between"""
    J=cfg['together']
    if new or ka is None: return False
    noun=('thing','body','trouble')
    if 'n' in J and kb in('number','measure') and ka in noun+('number','measure'): return True
    if 'n' in J and ka in('number','measure') and kb in noun+('measure',): return rel in('','of')
    if 'q' in J and ka=='quality' and kb in noun+('quality',): return rel=='' or rel=='and' and kb=='quality'
    if 'd' in J and ka=='doing' and kb in noun: return rel==''
    if 'v' in J and ka in noun and kb=='doing': return rel==''
    if 'a' in J: return kb!='name' and ka!='name'
    return False
def lay4(system,streams,lists,seed=0,cfg={},pick=None,secmap=None,trace=None,sides=None):
    cfg=dict(D4,**cfg); R=random.Random(seed); ct=Count(); at={}; pages=[]; n=lambda v:len(GL.findall(v)); rels=[None]
    for i,S in enumerate(F.SIDES if sides is None else sides[0]):
        s=SEC[i] if sides is None else sides[2]; para=S['para']; out=[[] for _ in para]; pages.append(out)
        if pick is not None and i not in pick: continue
        src=(secmap or {}).get(s,s); st=streams[src]
        if s not in at: at[s]=R.randrange(len(st)) if sides is None else 0
        flag=[False]; done=[False]
        def feed():
            while True:
                if flag[0]: flag[0]=False; yield ('P','P','',None)
                if sides is not None and at[s]>=len(st): return
                it=st[at[s]%len(st)]; rels.append(it[2]); yield it; at[s]+=1
        g=system(feed(),lists[src],ct,cfg)
        def vords():
            v=None; vk=None; vnew=True; wh=[]
            for k,new,us in g:
                rel=rels[-1]
                for j,(t,_) in enumerate(us):
                    kk='name' if k=='N' else k
                    if v is not None and j==0 and v[-1]!='o' and k!='N' and k!='A' and tog(v,vk,kk,rel,new,cfg) and (t[0] in cfg.get('onto',t[0])):
                        a=v[:-1]+'o' if cfg['yo'] and v[-1]=='y' and t[0] in 'ktdscl' else v
                        if n(a+t)<=cfg['cap']: v=a+t; vk=kk; ct['joined']+=1; wh+=[(k,t)]; continue
                    if v is not None: yield v,vnew,wh
                    v=t; vk=kk; vnew=new; wh=[(k,t)]
            if v is not None: yield v,vnew,wh
        vg=vords(); y=0; x=0.; pend=None; fr=FREE[i] if sides is None else sides[1][i]
        while y<len(para):
            if pend is None:
                pend=next(vg,None)
                if pend is None: break
            v,new,wh=pend; o=out[y]
            if not o and para[y]: flag[0]=y>0; ct['paragraphs']+=1
            if cfg['para'] and para_first(para,y):
                if not o and para[y]:
                    ct['tall']+=1; ct['exceptions']+=1; m=re.match('(qo|ol|al|or|o|l|y)?([kt])(?!h)',v); v=v[:m.start(2)]+{'k':'p','t':'f'}[m[2]]+v[m.end(2):] if m else 'p'+v
                elif cfg['para']=='head': v=re.sub('^k(?!h)','p',re.sub('^t(?!h)','f',v))
                elif cfg['para']=='head2': v=re.sub('^(qo|o)?k(?!h)',lambda m:(m[1] or '')+'p',re.sub('^(qo|o)?t(?!h)',lambda m:(m[1] or '')+'f',v)) if len(o)%2==0 else v
                elif cfg['para']=='line' : v=re.sub('(?<!c)k(?!h)','p',re.sub('(?<!c)t(?!h)','f',v)) if R.random()<1 else v
            if not o and not para[y] and cfg['hook'] and not new and v[0] in cfg['hook']: ct['exceptions']+=1; ct['hooks']+=1; v='y'+v
            w=wd(v)+(SP if o else 0)
            if x+w<=fr[y] or not o:
                o.append(v); x+=w; pend=None; ct['vords']+=1
                if trace is not None: trace.append((i,y,len(o)-1,v,wh))
                continue
            left=fr[y]-x-SP
            if cfg['fill']=='rm':
                if o[-1][-2:] in('ar','or') and len(o)>2: o[-1]=o[-1][:-1]+'m'; ct['m']+=1; ct['exceptions']+=1
            elif cfg['fill'] and left>=wd('am'): o.append('dam' if left>=wd('dam') else 'am'); ct['vords']+=1; ct['fillers']+=1; ct['exceptions']+=1
            y+=1; x=0.
    return pages,ct
def para_first(para,y): return para[y]
if __name__=='__main__':
    import g12_dev as V; st=streams(); L={s:Lists3(v) for s,v in st.items()}; L18={s:Lists3(v,order={k:v2[:18] for k,v2 in ORD['all'].items()}) for s,v in st.items()}
    for nm,c,l in [('hand4 qnd',{},L),('18 places',{},L18),('qn',dict(together='qn'),L),('qndv',dict(together='qndv'),L),('all',dict(together='a'),L),('cap 8',dict(cap=8),L),('y kept',dict(yo=False),L),('tall line',dict(para='line'),L),('names only',dict(spell=('name',)),L),('names only 18',dict(spell=('name',)),L18)]:
        b,ct=lay4(hand3,st,l,0,c); V.show(nm,[b]); print('      ',{k:round(100*v/ct['vords']) for k,v in ct.items()})
        if nm in('hand4 qnd','all'): print('      ',' / '.join(' '.join(l) for l in b[20][:4])); print('      ',' / '.join(' '.join(l) for l in b[-8][:3]))
