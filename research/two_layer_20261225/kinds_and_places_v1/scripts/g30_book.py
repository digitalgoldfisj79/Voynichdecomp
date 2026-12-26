"""T144: whole books by Kinds and Places v1 on the manuscript's sides (free widths and paragraph starts only)"""
import g10_source as Q, kp, t136_fair as F, random, json, re
from kp import *
KEY={'Herbal A':'herbalA','Herbal B':'herbalB','Astronomy':'astro','Text and marginalia':'text','Zodiac':'zodiac','Baths':'baths','Rosettes':'rosettes','Pharmaceutical':'pharma','Stars':'stars'}; SEC=[KEY[s['section']] for s in F.SIDES]
def sources(): return {s:[x for b in bs for x in Q.stream(b)] for s,bs in Q.BOOKS.items()}
def book(st,sh,seed,off=frozenset(),secmap=None,pick=None,check=False):
    R=random.Random(seed); ct=C(); at={}; pages=[]; bad=0; tot=0
    for i,S in enumerate(F.SIDES):
        s=SEC[i]; para=S['para']
        if pick is not None and i not in pick: pages.append([[] for _ in para]); continue
        src=(secmap or {}).get(s,s); v=st[src]
        if s not in at: at[s]=R.randrange(len(v))
        fed=[]
        def feed():
            while True:
                x=v[at[s]%len(v)]; at[s]+=1; fed.append(x); yield x
        p=write_side(feed(),sh[src],para,kp.WD['free'][i],ct,off); pages.append(p)
        if check:
            r=read_side(p,para,sh[src]); tot+=len(r); bad+=sum(x[0]=='?' for x in r); want=[]; last=None
            for k,l,rel,num in fed:
                if (k,l)==last and k!='number': continue
                last=(k,l)
                if k=='number': want.append('1/2' if num==0 else str(num))
                elif (KIND.get(k),l) in sh[src].pl: want.append(l)
            got=[x[2] for x in r if x[0]!='syllable']; m=min(len(got),len(want)); ct['read']+=m; ct['read wrong']+=sum(a!=b for a,b in zip(got,want))
    ct['unreadable']=bad; ct['units read']=tot
    return pages,ct
if __name__=='__main__':
    st=sources(); sh={s:Sheet(v) for s,v in st.items()}
    for sd in(0,1): b,ct=book(st,sh,sd,check=True); print(dict(ct))
    print(' / '.join(' '.join(l) for l in b[20][:6])); print(' / '.join(' '.join(l) for l in b[-8][:5]))
