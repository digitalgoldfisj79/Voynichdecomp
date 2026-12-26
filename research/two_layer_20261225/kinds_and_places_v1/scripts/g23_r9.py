from g19_r6 import *
if __name__=='__main__':
    from g20_len import st,L,ac
    L30=lists(st,30); B=dict(together='a',nameop=False,fill='rm',para='head',spelling='cho',yo=False)
    H=lambda l=L,sysm=hand3,**c:(lambda i:lay4(sysm,st,l,i,dict(B,**c)))
    T=('name','thing')
    o=panel('r9',{'cho names':H(spell=('name',)),'cho things':H(spell=T),'cho things 2 syl':H(spell=T,nsyl=2),'cho things 30':H(L30,spell=T),'cho things 30 2syl':H(L30,spell=T,nsyl=2),'cho 30 cap 8':H(L30,spell=T,cap=8),'cho all kinds 30':H(L30,spell=('name','thing','body','trouble','quality','doing','time','measure','number')),'old spelling 30':H(L30,spell=T,spelling='',yo=True,nameop=True),'cho things yo':H(spell=T,yo=True)})
    print(' / '.join(' '.join(l) for l in o['cho things 30 2syl'][0][0][20][:5])); print(' / '.join(' '.join(l) for l in o['cho things 30 2syl'][0][0][-8][:4]))
