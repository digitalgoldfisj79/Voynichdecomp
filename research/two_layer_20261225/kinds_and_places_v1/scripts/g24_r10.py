from g19_r6 import *
if __name__=='__main__':
    from g20_len import st,L,ac
    L30=lists(st,30); B=dict(together='a',nameop=False,fill='rm',para='head',spelling='cho',yo=False,spell=('name','thing'),nsyl=2)
    H=lambda l=L30,sysm=hand3,**c:(lambda i:lay4(sysm,st,l,i+5,dict(B,**c)))
    o=panel('r10',{'base':H(),'cap 6':H(cap=6),'nothing joined':H(together=''),'no said-again':H(again=False),'no line hook':H(hook=''),'no head line':H(para=''),'only first vord tall':H(para='first'),'no m':H(fill=False),'no small words':H(op=False),'none of the line rules':H(hook='',para='',fill=False)})
