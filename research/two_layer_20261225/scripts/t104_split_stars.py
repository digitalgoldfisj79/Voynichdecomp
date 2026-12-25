import os,itertools,io,contextlib; os.environ['SECN']='stars'
src=open('/home/claude/fresh_20261223/scripts/t96_inner.py').read().replace("SEC_=sys.argv[1]","SEC_='stars'").replace("os.environ['SECN']=sys.argv[1]","os.environ['SECN']='stars'").split("KEYS=['next'")[0]; exec(src); import csv
SH={'103/116':(103,116),'104/115':(104,115),'105/114':(105,114),'106/113':(106,113),'107/112':(107,112),'108/111':(108,111)}; num=lambda f:int(re.match(r'f(\d+)',f).group(1)); print('folio sides',[f for f,_ in ALLP])
def parts(W,L): return [(num(f),[split(w) for l in pg for w in l if re.fullmatch('[a-wyz]+',w) and split(w)[1]]) for (f,_),pg in zip(L,W)]
Q=parts(MSB,ALLP); S={k:[x for n,v in Q if n in ns for x in v] for k,ns in SH.items()}; print({k:len(v) for k,v in S.items()}); g=random.Random(104)
def js(a,b):
    a,b=collections.Counter(a),collections.Counter(b); n,m=sum(a.values()),sum(b.values()); d=0
    for k in set(a)|set(b): p,q=a[k]/n,b[k]/m; r=(p+q)/2; d+=(p*np.log2(p/r) if p else 0)/2+(q*np.log2(q/r) if q else 0)/2
    return d
def dist(A,B_,j,n=1500,R=100):
    """distance less what two draws of the pooled text give at this size"""
    a,b=[x[j] or '-' for x in A],[x[j] or '-' for x in B_]; n=min(n,len(a),len(b)); d=np.mean([js(g.sample(a,n),g.sample(b,n)) for _ in range(R)]); p=a+b; f=[]
    for _ in range(R): z=g.sample(p,2*n); f.append(js(z[:n],z[n:]))
    return d-np.mean(f),np.std(f,ddof=1)
# the other B sections, from their dumped lines
def sec(d):
    L=_layx(d); return [split(w) for _,ls in L for _,l in ls for w in l if re.fullmatch('[a-wyz]+',w) and split(w)[1]]
exec(re.search(r"def _lay\(.*?\n(?=\S)",open(BASE+'scripts/t100_ours.py').read(),re.S).group(0)) if '_lay' not in globals() else None; _layx=_lay
H,T=sec(('H','B','P')),sec(('S','B','P')); BA=[x for v in S.values() for x in v]; R=[['part','comparison','distance (bits, floor taken off)','null SD']]
for j,nm in((1,'endings'),(0,'fronts')):
    o=[]
    for c in itertools.combinations(SH,2): d,s=dist([x for k in c for x in S[k]],[x for k in SH if k not in c for x in S[k]],j); o.append((d,s,c)); R.append([nm,' + '.join(c)+' against the rest',round(d,4),round(s,4)])
    o.sort(reverse=True); print(nm,'ten splits:',[(round(d,3),'+'.join(c)) for d,s,c in o]); print('   null SD',round(o[0][1],4),'| rank of the pool split',[c for *_,c in o].index(('75/84','78/81'))+1)
    for a,b,X,Y in(('herbal B','stars',H,T),('herbal B','bathing',H,BA),('stars','bathing',T,BA)): d,s=dist(X,Y,j); print('   ',a,b,round(d,3)); R.append([nm,a+' / '+b,round(d,4),round(s,4)])
    P=[x for k in('75/84','78/81') for x in S[k]]; O=[x for k in('76/83','77/82','79/80') for x in S[k]]
    for a,b in itertools.combinations(SH,2): d,s=dist(S[a],S[b],j,900,60); R.append([nm,a+' / '+b+' (900 each)',round(d,4),round(s,4)]); print('      ',a,b,round(d,3),end='')
    print()
csv.writer(open(BASE+'T104_quire13_split.csv','w')).writerows(R)
