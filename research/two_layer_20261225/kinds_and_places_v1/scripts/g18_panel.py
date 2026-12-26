"""T144 development panel: variants scored on half 0 by the sixteen measures and by Greshko's 42. Appends to work/variants.csv"""
import csv,os,time,numpy as np; from g17_hand4 import *; import g12_dev as V, g42
def panel(tag,arms,nb=2,show=True):
    """arms: name -> function(seed) giving (pages, counts)"""
    t=time.time(); B={k:[f(i) for i in range(nb)] for k,f in arms.items()}; R=g42.raw(dict({k:[b[0] for b in v] for k,v in B.items()},ms=[V.MS]*4),tag,V.H[0]); T=R['ms'].mean(0); D=g42.dist(R,T); new=not os.path.exists('/home/claude/gen2/work/variants.csv'); w=csv.writer(open('/home/claude/gen2/work/variants.csv','a'))
    if new: w.writerow(['round','variant','sixteen measures, score','within 2','42 measures, distance','lookups','decisions','exceptions','items per 100 vords','different vords','worst'])
    for k,v in B.items():
        d=np.mean([V.dev(b[0])[1] for b in v],0); sc=np.minimum(abs(d),10).mean(); p=V.plain(v[0][0]); c=v[0][1]; n=c['vords'] or 1; g=R[k].mean(0)-T; wo=' '.join(f'{g42.K[j]}{g[j]:+.1f}' for j in np.argsort(-abs(g))[:6]); q=[round(100*c[x]/n) for x in('lookups','decisions','exceptions','items')]
        w.writerow([tag,k,round(sc,2),int((abs(d)<=2).sum()),round(D[k].mean(),2)]+q+[p['types'],wo])
        if show: print(f"{k:22s} 16: {sc:5.2f} ({int((abs(d)<=2).sum())})  42: {D[k].mean():5.2f}  steps {q} types {p['types']} once {p['once']} len {p['length']} Hf {p['Hfront']} He {p['Hend']} tie {p['tie']} | {wo} |",' '.join(f'{x:+.0f}' for x in d))
    print(f'{time.time()-t:.0f}s'); return B
if __name__=='__main__':
    st=streams(); L={s:Lists3(v) for s,v in st.items()}; L18={s:Lists3(v,order={k:v2[:18] for k,v2 in ORD['all'].items()}) for s,v in st.items()}
    H=lambda l=L,**c:(lambda i:lay4(hand3,st,l,i,c))
    panel('r5',{'30 places':H(),'18 places':H(L18),'18 all together':H(L18,together='a'),'18 all cap8':H(L18,together='a',cap=8),'30 names only':H(spell=('name',)),'18 names only':H(L18,spell=('name',)),'18 names only all':H(L18,spell=('name',),together='a'),'18 none spelled':H(L18,spell=()),'18 two consonants':H(L18,nsyl=2)})
