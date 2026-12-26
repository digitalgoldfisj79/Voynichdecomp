from g19_r6 import *
if __name__=='__main__':
    from g20_len import st,L,ac
    B=dict(spell=('name',),together='a',nameop=True,fill='rm')
    H=lambda l=L,sysm=hand3,**c:(lambda i:lay4(sysm,st,l,i,dict(B,**c)))
    o=panel('r8',{'r to m':H(),'head':H(para='head'),'head2':H(para='head2'),'onto kt':H(onto='kt'),'onto ktd':H(onto='ktd'),'onto ktdao':H(onto='ktdao'),'ktdao cap 8':H(onto='ktdao',cap=8),'ktdao 8 head':H(onto='ktdao',cap=8,para='head'),'ktdao 8 head things':H(onto='ktdao',cap=8,para='head',spell=('name','thing')),'ktdao 9 head':H(onto='ktdao',cap=9,para='head')})
