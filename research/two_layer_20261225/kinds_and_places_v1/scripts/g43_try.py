import time,numpy as np; from g17_hand4 import *; import g12_dev as V, g42
st=streams(); L={s:Lists3(v) for s,v in st.items()}; L18={s:Lists3(v,order={k:v2[:18] for k,v2 in ORD['all'].items()}) for s,v in st.items()}; t=time.time()
a=json.load(open(F.B+'work/t134_books.json')); n=json.load(open(V.S+'t125_books.json'))
S={'ms':[V.MS]*4,'v1':a['S'][:3],'place':a['byplace'][:2],'refit':n['refit'][:2],'hisA':n['hisA'][:2],'H18':[lay4(hand3,st,L18,k)[0] for k in(0,1)],'Hall':[lay4(hand3,st,L18,k,dict(together='a'))[0] for k in(0,1)],'H30':[lay4(hand3,st,L,k)[0] for k in(0,1)]}
R=g42.raw(S,'try',V.H[0]); T=R['ms'].mean(0); D=g42.dist(R,T); print({k:(round(v.mean(),2),round(v.std(ddof=1),2)) for k,v in D.items()},'%.0fs'%(time.time()-t))
for k in('v1','H18','Hall'):
    g=(R[k].mean(0)-T); i=np.argsort(-abs(g))[:9]; print(k,[(g42.K[j],round(float(g[j]),1)) for j in i])
