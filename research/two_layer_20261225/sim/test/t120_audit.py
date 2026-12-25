import os,sys,json,re,glob; src=open('/home/claude/fresh_20261223/scripts/t117_five.py').read(); head=src[src.index("os.environ['SECN']='stars'"):src.index("ms=five(")]; head=head[:head.index("D={s:")]+head[head.index("\nrg="):]
BASE_='/home/claude/fresh_20261223/'; exec(head); K=['entropy','zipf','near repeats','autocorrelation','line']; g=np.random.default_rng(120); import csv
SEC=['herbalA','herbalB','astro','text','zodiac','baths','rosettes','pharma','stars']; T={s:json.load(open(BASE_+f'work/t119_{s}.json')) for s in SEC}; ok=lambda pg:[[w for w in l if WOK.fullmatch(w)] for l in pg]; v=lambda r:[r[k] for k in K]
MS=[(s,h,f,[(p,l.split()) for (p,_),l in zip(ls,tx)]) for s in SEC for h in (0,1) for f,_,ls,tx in T[s]['halves'][h]['pages']]; msp=[ok([l for _,l in ls]) for *_,ls in MS]; ms=v(five(msp))
def bag(cnt_,written,place):
    P=collections.defaultdict(list); A=[]
    for ls in cnt_:
        for p,l in ls:
            l=[w for w in l if WOK.fullmatch(w)]
            for i,w in enumerate(l): A.append(w); P['para' if i==0 and p else 'line' if i==0 else 'y' if l[i-1][-1]=='y' else 'other'].append(w)
    out=[]
    for ls in written:
        pg=[]
        for p,l in ls:
            q=[]
            for i in range(len(l)): z=P['para' if i==0 and p else 'line' if i==0 else 'y' if q[-1][-1]=='y' else 'other'] if place else A; z=z or A; q.append(z[g.integers(len(z))])
            pg.append(q)
        out.append(pg)
    return out
def bags(place): 
    o=[]
    for s in SEC:
        for h in (0,1): o+=bag([ls for a,b,_,ls in MS if a==s and b==1-h],[ls for a,b,_,ls in MS if a==s and b==h],place)
    return o
NB=[open(p,encoding='utf-8').read().split() for p in sorted(glob.glob(BASE_+'ext_naibbe/repo/figure_utils/gaskell_bowern_2022/data/naibbe/*.txt'))]
def pour(ws,lay): it=iter(ws); return [[[next(it) for _ in l] for l in pg] for pg in lay]
T9=pickle.load(open(BASE_+'work/t116_counts.pkl','rb')); GE=[[x for x in (re.sub('[^a-zäöüß]','',r.lower()) for _,_,r in T9[b]) if x] for b in('GART 1487 full','Ortolf','Health 1443')]
R=[]
def row(n,L): a=np.array(L); m,sd=a.mean(0),a.std(0,ddof=1) if len(a)>1 else a[0]*0; R.append([n]+[round(float(z),5) for p in zip(m,sd) for z in p]); print(f'{n:34s}'+'  '.join(f'{x:8.4f} ({y:.4f})' for x,y in zip(m,sd)),flush=True); return m,sd
print('A. whole manuscript,',sum(len(l) for p in msp for l in p),'vords'); lay=[[l for _,l in ls] for *_,ls in MS]; row('manuscript',[ms]); X=json.load(open('t120_books.json')); fl=lambda b:[ok(pg) for s in SEC for h in (0,1) for pg in b[s][h]]
A={}; A['rules']=row('the rules',[v(five(fl(b))) for b in X['all']]); A['none']=row('none of the six rules',[v(five(fl(b))) for b in X['none']]); A['bag']=row('BAG, real vords at random',[v(five(bags(0))) for _ in range(20)]); A['place']=row('BAG BY PLACE',[v(five(bags(1))) for _ in range(20)]); A['naibbe']=row('Naibbe',[v(five(pour(NB[i]+NB[i+1],lay))) for i in range(0,20,2)]); 
def ger(n,lay_): 
    o=[]
    for q in GE:
        q=q[:n]; 
        if len(q)<n: q=(q*3)[:n] if n>40000 else q
        try: o.append(v(five(pour(q,lay_))))
        except StopIteration: pass
    return o
A['german']=row('plain German, same lines (Gart)',ger(sum(len(l) for p in lay for l in p),lay))
print('\nB. how sure is the manuscript figure'); fo=sorted({(s,re.match(r'f\d+',f)[0]) for s,_,f,_ in MS}); by=collections.defaultdict(list); [by[(s,re.match(r'f\d+',f)[0])].append(p) for (s,_,f,_),p in zip(MS,msp)]
B=[]; 
for _ in range(200):
    o=[]
    for s in SEC: z=[x for x in fo if x[0]==s]; o+=[p for i in g.integers(len(z),size=len(z)) for p in by[z[i]]]
    B.append(v(five(o)))
sB=np.array(B).std(0,ddof=1); GG=20; q=g.permutation(len(fo)); J=np.array([v(five([p for i,x in enumerate(fo) if i not in set(q[k::GG]) for p in by[x]])) for k in range(GG)]); sJ=np.sqrt((GG-1)/GG*((J-J.mean(0))**2).sum(0)); print('   SD, folios redrawn',sB.round(4),'| SD, folios left out',sJ.round(4)); R.append(['manuscript, SD by leaving folios out']+[y for x in sJ for y in(round(float(x),5),'')])
print('   misses in SDs of (manuscript + rules):',{k:round(float((A['rules'][0][i]-ms[i])/math.hypot(sJ[i],A['rules'][1][i])),1) for i,k in enumerate(K)})
print('   nearer than BAG BY PLACE by, in SDs:',{k:round(float((abs(A['place'][0][i]-ms[i])-abs(A['rules'][0][i]-ms[i]))/math.hypot(A['place'][1][i],A['rules'][1][i])),1) for i,k in enumerate(K)}); print('   nearer than Naibbe by, in SDs:',{k:round(float((abs(A['naibbe'][0][i]-ms[i])-abs(A['rules'][0][i]-ms[i]))/math.hypot(A['naibbe'][1][i],A['rules'][1][i])),1) for i,k in enumerate(K)})
print('\nC. vords shuffled inside each side')
def shuf(P):
    o=[]
    for pg in P: w=[x for l in pg for x in l]; g.shuffle(w); it=iter(w); o.append([[next(it) for _ in l] for l in pg])
    return o
row('manuscript, shuffled in the side',[v(five(shuf(msp))) for _ in range(10)]); row('the rules, shuffled in the side',[v(five(shuf(fl(b)))) for b in X['all'][:10]])
print('\nD. the unseen sides'); H=json.load(open('t120_hold.json')); TT={s:json.load(open(BASE_+f'work/t120_{s}.json')) for s in H}; hp=[ok([l for _,l in ls]) for s in H for _,ls in TT[s]['written']]; hl=[[l for _,l in ls] for s in H for _,ls in TT[s]['written']]; n=sum(len(l) for p in hl for l in p); print('  ',sum(len(l) for p in hp for l in p),'vords,',len(hp),'sides'); hm=v(five(hp)); row('unseen: manuscript',[hm]); E={}
E['rules']=row('unseen: the rules',[v(five([ok(p) for s in H for p in H[s][k]])) for k in range(40)]); E['bag']=row('unseen: BAG',[v(five([p for s in H for p in bag(TT[s]['counted'],[ls for _,ls in TT[s]['written']],0)])) for _ in range(40)]); E['place']=row('unseen: BAG BY PLACE',[v(five([p for s in H for p in bag(TT[s]['counted'],[ls for _,ls in TT[s]['written']],1)])) for _ in range(40)]); E['naibbe']=row('unseen: Naibbe',[v(five(pour(w[j:j+n],hl))) for w in NB for j in (0,7000)]); E['german']=row('unseen: plain German',[v(five(pour(w[j:j+n],hl))) for w in GE for j in (0,4000,9000)])
for o in ('naibbe','place','bag','german'): d=[(abs(E[o][0][i]-hm[i])-abs(E['rules'][0][i]-hm[i])) for i in range(5)]; print(f'   nearer the manuscript than {o}:',sum(x>0 for x in d),'of 5 |',{k:round(float(x/math.hypot(E[o][1][i],E['rules'][1][i])),1) for i,(k,x) in enumerate(zip(K,d))})
csv.writer(open(BASE_+'T120_audit.csv','w')).writerows([['text']+[x for k in K for x in(k,k+' SD')]]+R)
