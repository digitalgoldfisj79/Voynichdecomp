from g18_panel import *; from g16_hand3 import ORDER_
import g16_hand3 as H3
def cut(o,n): return {k:v[:n] if k!='d' else v for k,v in o.items()}
LANG=dict(herbalA='A',pharma='A',herbalB='B',baths='B',stars='B',rosettes='B',astro='all',zodiac='all',text='all')
def lists(st,n=18,ab=False,**k): return {s:Lists3(v,order=cut(ORD[LANG[s] if ab else 'all'],n),**k) for s,v in st.items()}
def sortd(items,L,ct,cfg):
    def seq():
        buf=[]
        for x in items:
            if x[0]=='P' or x[2]=='if' or len(buf)>=7 or (x[0]=='doing' and sum(y[0]=='doing' for y in buf)>=2): yield from sorted(buf,key=lambda x:ORDER_[x[0]]); buf=[]
            if x[0]=='P': yield x
            else: buf.append(x)
    yield from hand3(seq(),L,ct,cfg)
if __name__=='__main__':
    st=streams(); L=lists(st); LAB=lists(st,18,True); L24=lists(st,24); B=dict(spell=('name',),together='a')
    H=lambda l=L,sysm=hand3,**c:(lambda i:lay4(sysm,st,l,i,dict(B,**c)))
    panel('r6',{'base':H(),'no again':H(again=False),'clauses sorted':H(L,sortd),'A card and B card':H(LAB),'hooks on names':H(nameop=True),'cap 8':H(cap=8),'24 places':H(L24),'no small words':H(op=False),'AB cap8':H(LAB,cap=8)})
