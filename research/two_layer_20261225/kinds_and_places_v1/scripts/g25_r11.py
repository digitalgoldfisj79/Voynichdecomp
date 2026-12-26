from g19_r6 import *
if __name__=='__main__':
    from g20_len import st,L,ac
    ONE=dict(k=('k',),t=('t',),ch=('ch',),sh=('sh',),d=('d',)); ONEs=dict(ONE,d=('d','s')); L30=lists(st,30); O30=lists(st,30,signs=ONEs); O24=lists(st,24,signs=ONEs); O18=lists(st,18,signs=ONEs); O30d=lists(st,30,signs=ONE)
    B=dict(together='a',nameop=False,fill='rm',para='head',spelling='cho',yo=False,spell=('name','thing'),nsyl=2,hook='',cap=6)
    H=lambda l=L30,sysm=hand3,**c:(lambda i:lay4(sysm,st,l,i+10,dict(B,**c)))
    o=panel('r11',{'18, two pages k t':H(L),'30, two pages k t':H(),'30 one page':H(O30),'24 one page':H(O24),'18 one page':H(O18),'30 one page, no s':H(O30d),'30 one, no hook on names':H(O30,nameop=True),'30 one, A and B cards':H(lists(st,30,True,signs=ONEs)),'30 one, spell all kinds':H(O30,spell=('name','thing','body','trouble','quality','doing'))},nb=2)
    for k,l in(('30 two',L30),('30 one',O30),('24 one',O24),('18 two',L),('18 one',O18)): print(k,'words on the sheet by section',{s:sum(len(v) for v in l[s].words.values()) for s in l})
