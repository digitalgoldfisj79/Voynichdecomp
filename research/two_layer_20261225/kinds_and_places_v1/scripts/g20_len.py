from g19_r6 import *; import numpy as np
def ac(b,h=0):
    W=[len(w) for i in sorted(V.H[h]) for l in V.cl(b)[i] for w in l]; r=lambda x,y:np.corrcoef(x,y)[0,1]; L=[[len(w) for w in l] for i in V.H[h] for l in V.cl(b)[i]]
    lm=[np.mean(l) for l in L if len(l)>3]; return 'letters lag 1 %.3f lag 2 %.3f lag 3 %.3f | sd of length %.2f'%(r(W[1:],W[:-1]),r(W[2:],W[:-2]),r(W[3:],W[:-3]),np.std(W))
st=streams(); L=lists(st)
if __name__=="__main__": print('manuscript',ac(V.MS)); a=json.load(open(F.B+'work/t134_books.json')); print('v1',ac(a['S'][0]))
B=dict(spell=("name",),nameop=True)
if __name__=="__main__":
  for nm,c in [('no join',dict(together='')),('q',dict(together='q')),('n',dict(together='n')),('d',dict(together='d')),('qnd',dict(together='qnd')),('qndv',dict(together='qndv')),('all',dict(together='a')),('all cap 8',dict(together='a',cap=8)),('all cap 9',dict(together='a',cap=9)),('all, no again',dict(together='a',again=False)),('no join no again',dict(together='',again=False)),('no join no hooks',dict(together='',op=False)),('no join no names',dict(together='',spell=()))]:
    b,ct=lay4(hand3,st,L,0,dict(B,**c)); print(f'{nm:20s}',ac(b),V.plain(b))
