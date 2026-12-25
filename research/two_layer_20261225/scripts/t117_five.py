import sys,os,json; BASE_='/home/claude/fresh_20261223/'
if sys.argv[1]!='score':
    sec=sys.argv[1]; os.environ['SECN']=sec; NEWLISTS=True; PF_ROW='other'; exec(open(BASE_+'scripts/t116_lib.py').read())
    cl=lambda P:[[[w for w in l if WOK.fullmatch(w)] for l in pg] for pg in P]; X=[cl(build(o,7000+s)[0]) for s in range(5)]; json.dump(dict(ms=cl(C.PG),ours=X),open(BASE_+f'work/t117_{sec}.json','w')); sys.exit()
os.environ['SECN']='stars'; exec(open(BASE_+'scripts/t112_lib.py').read()); S=['herbalA','pharma','herbalB','stars','bathing','sky']; D={s:json.load(open(BASE_+f'work/t117_{s}.json')) for s in S}
rg=np.random.default_rng(117)
def five(PG):
    L=[l for pg in PG for l in pg if l]; W=[w for l in L for w in l]; t=' '.join(W); r={}
    c1=cnt(t); c2=cnt(zip(t,t[1:])); n=len(t); r['entropy']=-sum(v/(n-1)*math.log2(v/(n-1)) for v in c2.values())+sum(v/n*math.log2(v/n) for v in c1.values())
    f=np.array(sorted(cnt(W).values(),reverse=True)[:1000],float); r['zipf']=-np.polyfit(np.log(np.arange(1,len(f)+1)),np.log(f),1)[0]
    x=np.array([len(w) for w in W],float); d=x-x.mean(); r['autocorrelation']=(d[1:]*d[:-1]).mean()/(d*d).mean()
    pl=[('f' if j==0 else 'l' if j==len(l)-1 else 'i',gl(w)[0],gl(w)[-1]) for l in L if len(l)>2 for j,w in enumerate(l)]; P=np.array([p for p,*_ in pl]); r['line']=MI(P,np.array([a for _,a,_ in pl]),8)+MI(P,np.array([a for *_,a in pl]),8)
    a=b=0
    for pg in PG:
        for u,l in zip(pg,pg[1:]):
            if u and l: s=set(u); a+=sum(w in s for w in l); b+=len(l)
    r['near repeats']=a/b; r['vords']=len(W); return r
ms=five([p for s in S for p in D[s]['ms']]); O=[five([p for s in S for p in D[s]['ours'][k]]) for k in range(5)]
T9=pickle.load(open(BASE_+'work/t116_counts.pkl','rb')); GE=[]
for b in('GART 1487 full','Ortolf','Health 1443'):
    q=[re.sub('[^a-zäöüß]','',x.lower()) for _,_,x in T9[b]]; q=[x for x in q if x][:ms['vords']]; ll=[q[i:i+9] for i in range(0,len(q),9)]
    GE.append(five([ll[i:i+15] for i in range(0,len(ll),15)]))
# halves of the manuscript by page, for the size of chance
pages=[p for s in S for p in D[s]['ms']]; H=[]
for _ in range(10): i=rg.permutation(len(pages)); a,b=five([pages[j] for j in i[::2]]),five([pages[j] for j in i[1::2]]); H.append({k:a[k]-b[k] for k in a})
print(f"{'':16s} manuscript  ours (sd over 5)   German three books         halves differ by")
for k in ('entropy','zipf','autocorrelation','line','near repeats','vords'): v=[x[k] for x in O]; print(f"{k:16s} {ms[k]:9.4f}  {np.mean(v):9.4f} ({np.std(v,ddof=1):.4f})   "+' '.join(f'{x[k]:8.4f}' for x in GE)+f"   {np.std([h[k] for h in H]):.4f}")
json.dump(dict(ms=ms,ours=O,german=GE),open(BASE_+'work/t117_five.json','w'))
