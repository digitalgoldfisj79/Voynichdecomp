from g19_r6 import *
KD={k:v for k,v in KIND.items() if k!='number'}; TWO=dict(k=('k','kch'),t=('t','tch'),ch=('ch',),sh=('sh',),d=('d',)); TWOc=dict(TWO,ch=('ch','chd'),sh=('sh','shd'))
class ListsD(Lists3):
    """numbers have their own figures; second pages chd and shd use the ten places without e"""
    def __init__(s,stream,signs,order):
        st=[x for x in stream if x[0]!='number']; c=collections.defaultdict(C); s.signs=signs; s.kind=dict(KD,number='s'); s.pl={}; s.words={}; s.order=order
        for k,l,_,n in st:
            if k!='name' and k in KD: c[KD[k]][l]+=1
        for m in c:
            sl=[(g,e) for g in signs[m] for e in (order['d'] if g in('d','chd','shd') else order['tall' if g[0] in 'kt' else 'bench'])]; w=[l for l,_ in c[m].most_common(len(sl))]; s.words[m]=list(zip(w,sl))
            for l,x in zip(w,sl): s.pl[m,l]=x
def dl(st,signs=TWO,n=18,ab=False): return {s:ListsD(v,signs,cut(ORD[LANG[s] if ab else 'all'],n)) for s,v in st.items()}
FINAL=dict(together='a',nameop=False,hooknames=True,digits=True,fill='rm',para='head',spelling='cho',yo=False,spell=('name','thing'),nsyl=2,hook='',cap=6)
if __name__=='__main__':
    from g20_len import st
    L=lists(st); A=dl(st); Bc=dl(st,TWOc); ALL=('name','thing','body','trouble','quality','doing','time','measure')
    H=lambda l,sysm=hand3,**c:(lambda i:lay4(sysm,st,l,i+20,dict(FINAL,**c)))
    panel('r12',{'as in round 11':H(L,digits=False,hooknames=False),'figures':H(A,hooknames=False),'figures, hooks on spelled':H(A),'+ chd shd pages':H(Bc),'+ chd shd, spell all':H(Bc,spell=ALL),'spell all':H(A,spell=ALL),'+ chd shd, spell body':H(Bc,spell=('name','thing','body','trouble')),'chd shd cap 7':H(Bc,cap=7)},nb=3)
