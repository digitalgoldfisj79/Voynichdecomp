from i03_unseen import load,st,h1,V,F,SEC,kp,kp7,C,random
for nm in ('joined_card_v1','joined_card_v1_plain'):
    Y=load(nm); d=C(); n=0
    for i in sorted(h1):
        s=SEC[i]; v=st[s]; a=random.Random(i).randrange(len(v))
        def feed():
            k=a
            while True: x=v[k%len(v)]; k+=1; yield x
        k=[]; kp7.write7(feed(),s,Y,F.SIDES[i]['para'],kp.WD['free'][i],C(),k)
        for y,j,m,q in k: n+=1; d['look-ups']+=2; d['decisions']+=2+(m[0]=='K' and m[2]!='')+(m[0] in 'KA')+2*(m[0]=='S')+(Y.blocks>1); d[m[0]]+=1
    print(nm,n,{k:round(100*x/n) for k,x in d.items()},'card cells',len(Y.R)*len(Y.rows),'endings',len(Y.E),'words a section',{k:sum(len(x) for x in w.values()) for k,w in Y.W.items()})
