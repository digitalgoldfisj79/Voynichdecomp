from g19_r6 import *; from g20_len import ac
if __name__=='__main__':
    from g20_len import st,L,ac
    B=dict(spell=('name',),together='a',nameop=True)
    H=lambda l=L,sysm=hand3,**c:(lambda i:lay4(sysm,st,l,i,dict(B,**c)))
    o=panel('r7',{'base':H(),'kind once':H(once=True,again=False),'kind once + again':H(once=True),'kind once, bare apart':H(once=True,again=False,bk='A'),'kind once, qnd':H(once=True,again=False,together='qnd'),'kind once, qndv 8':H(once=True,again=False,together='qndv',cap=8),'kind once, bare apart 8':H(once=True,again=False,bk='A',cap=8),'kind once, none joined':H(once=True,again=False,together=''),'kind once, things spelled':H(once=True,again=False,bk='A',spell=('name','thing'))})
    for k in o: print(f'{k:26s}',ac(o[k][0][0]))
