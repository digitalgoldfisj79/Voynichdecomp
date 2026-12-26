"""T144: the Hand, third form. Five kinds, each a list of ten rows by three columns; seven hooks for the small words; names spelled; no dice."""
import sys,json; sys.path.insert(0,'/home/claude/gen2/scripts'); import g14_hand2 as H2; from g14_hand2 import *
ORD=json.load(open('/home/claude/gen2/work/orders.json')); CORES='y dy ol or o ody ar al ain aiin'.split()
SIGNS=dict(k=('k','kch'),t=('t','tch'),ch=('ch',),sh=('sh',),d=('d','s'))
HOOK=dict(tall={'and':'qo','in':'o','of':'ol','for':'l','if':'y','not':'al','or':'or'},bench={'and':'','in':'','of':'ol','for':'l','if':'y','not':'al','or':'or'},d={'and':'','in':'o','of':'ol','for':'','if':'y','not':'al','or':'or'})
def shape(m): return 'tall' if m[0] in 'kt' else 'bench' if m[:2] in('ch','sh') else 'd'
class Lists3:
    """the section's word lists. Room: 30 places a sign (10 for d and s)."""
    def __init__(s,stream,signs=SIGNS,kind=KIND,order=ORD['all']):
        c=collections.defaultdict(C); s.signs=signs; s.kind=kind; s.pl={}; s.words={}; s.order=order
        for k,l,_,n in stream:
            if k!='name' and k in kind: c[kind[k]][('#%d'%n) if k=='number' else l]+=1
        for m in c:
            sl=[(g,e) for g in signs[m] for e in (order['d'] if shape(g)=='d' else order[shape(g)])]; w=[l for l,_ in c[m].most_common(len(sl))]; s.words[m]=list(zip(w,sl))
            for l,x in zip(w,sl): s.pl[m,l]=x
CON14='- s w b h k r m l g d f n st'.split(); MERGE={'z':'s','p':'b','t':'d','sch':'st'}
def sylv(x,order):
    c=cons(x[0]); c=MERGE.get(c,c); i=CON14.index(c); return ('cho','sho')[i//7]+('k','t','d','kch','tch','ckh','cth')[i%7]+order[RHY.index(rhyme(x[1],x[2]))]
FIG=dict(zip('1234567890',ORD['all']['d']))
def figures(n):
    """a number, figure by figure, each s + its place; a half is sdy alone"""
    return 'sdy' if n==0 else ''.join('s'+FIG[c] for c in str(n))
D3=dict(DEF,cap=7,head='',nameop=False,again=True)
def hand3(items,L,ct,cfg):
    said={}; named={}; last=[None,'']; hk=lambda sh,rel: HOOK[sh].get(rel,'') if cfg['op'] and rel else ''
    for k,l,rel,num in items:
        if k=='P': said={}; named={}; continue
        if cfg.get('noecho',True) and (k,l)==last[0]: ct['echo']+=1; continue
        last[0]=(k,l)
        if k=='number': l='#%d'%num
        m=L.kind.get(k); p=L.pl.get((m,l)) if m else None; new=rel=='if'
        if cfg.get('digits') and k=='number':
            ct['items']+=1; ct['decisions']+=1; ct['numbers']+=1; t=figures(num); last[1]=t; said['sign']=None; yield 'number',new,[(t,False)]; continue
        if p is None:
            if k not in cfg['spell']: ct['dropped']+=1; continue
            ct['items']+=1; ct['decisions']+=1+(rel!='' and cfg['nameop'])
            if l in named and cfg['again']: ct['again']+=1; ct['decisions']+=1; last[1]=named[l]; yield 'N',new,[(named[l],False)]; continue
            said['sign']=None; ct['exceptions']+=1; ct['spelled']+=1; S=syl(l); q=lambda o:(lambda i:('cth','ckh')[i//9]+CORE[i%9])(CONS.index(cons(o)))
            if cfg.get('spelling')=='cho':
                u=[((hk('bench',rel) if j==0 and cfg.get('hooknames') else '')+sylv(x,L.order['bench']),False) for j,x in enumerate(S[:cfg['nsyl']])]; named[l]=u[0][0]; ct['syllables']+=len(u); last[1]=u[-1][0]
                yield 'N',new,u; continue
            r=rhyme(S[0][1],S[0][2]); u=[((hk('tall',rel) if cfg['nameop'] else '')+q(S[0][0]),False),('ch'+L.order['bench'][RHY.index(r)],False)]; named[l]=u[0][0]; ct['syllables']+=1
            if len(S)>1 and cfg['nsyl']>1: u.append((q(S[1][0]),False)); ct['syllables']+=1
            yield 'N',new,u; continue
        ct['items']+=1; ct['decisions']+=1+(rel!=''); g,e=p; key=(g,e)
        if cfg['again'] and e[0] in 'ao' and said.get(e)==key and rel!='not' and last[1]!=e: ct['decisions']+=1; ct['again']+=1; last[1]=e; yield 'A',new,[(e,False)]; continue
        if cfg.get('once') and g==said.get('sign') and rel in('','and') and e[0] in cfg.get('alone','ao') and last[1]!=e: ct['decisions']+=1; ct['lookups']+=1; ct['same kind']+=1; last[1]=e; said[e]=key; yield cfg.get('bk',k) or k,new,[(e,False)]; continue
        said['sign']=g; said[e]=key; ct['lookups']+=1; last[1]=hk(shape(g),rel)+g+e; yield k,new,[(last[1],False)]
def spell_units(): pass
if __name__=='__main__':
    import g12_dev as V; st=streams(); L={s:Lists3(v) for s,v in st.items()}
    for nm,c in [('hand3',{}),('name hooks',dict(nameop=True)),('one consonant',dict(nsyl=1)),('names only',dict(spell=('name',))),('no spelling',dict(spell=())),('join doing',dict(joinkinds=('quality','number','measure','doing'),cap=7)),('no hook fill tall',dict(hook='',fill=False,para=False)),('no again',dict(again=False)),('no join',dict(joinkinds=()))]:
        cc=dict(D3,**c); b,ct=lay2(hand3,st,L,0,cc); V.show(nm,[b]); print('      ',{k:round(100*v/ct['vords']) for k,v in ct.items()})
        if nm=='hand3': print('      ',' / '.join(' '.join(l) for l in b[20][:4])); print('      ',' / '.join(' '.join(l) for l in b[-8][:3]))
