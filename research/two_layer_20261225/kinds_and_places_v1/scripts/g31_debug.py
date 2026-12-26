from g30_book import *; import difflib
st=sources(); sh={s:Sheet(v) for s,v in st.items()}; R=C(); ex=[]
for i,S in enumerate(F.SIDES):
    s=SEC[i]; v=st[s]; a=random.Random(i).randrange(len(v)); fed=[]; flag=[False]; para=S['para']
    def feed():
        k=a
        while True:
            x=v[k%len(v)]; k+=1; fed.append(x); yield x
    ct=C(); p=write_side(feed(),sh[s],para,kp.WD['free'][i],ct,OFF); r=read_side(p,para,sh[s]); want=[]; last=None
    for k,l,rel,num in fed:
        if (k,l)==last and k!='number': continue
        last=(k,l)
        if k=='number': want.append('1/2' if num==0 else str(num))
        elif (KIND.get(k),l) in sh[s].pl: want.append(l)
        elif k in SPELL: want.append('*')
    got=[]; 
    for x in r:
        if x[0]=='syllable': 
            if not got or got[-1]!='*': got.append('*')
        else: got.append(x[2])
    w=[x for j,x in enumerate(want) if x!='*' or not j or want[j-1]!='*']; sm=difflib.SequenceMatcher(None,w[:len(got)+3],got,autojunk=False)
    for t,i1,i2,j1,j2 in sm.get_opcodes():
        R[t]+=max(i2-i1,j2-j1)
        if t!='equal' and i2<len(got)-3: ex.append((s,w[i1:i2],got[j1:j2]))
print(R); print(ex[:25])
