"""T90: labels against running text, ours and Naibbe, one vord at a time (T61's discriminator; 0.5 = cannot be told from the real vords)."""
import sys, pickle, warnings, csv; warnings.filterwarnings('ignore')
B='/home/claude/fresh_20261223/'; src=open(B+'scripts/t61_run.py').read().split("def recipes(g):")[0].replace("STAGE = sys.argv[1]","STAGE = 'x'"); exec(src)
b=open(B+'scripts/t61_run.py').read(); exec("def feat(w)"+b.split("def feat(w)")[1].split("def joins(")[0])
rng=random.Random(9090); GR['cosmology']=[x for x in L if x[1]=='C']
GR['stars']=[x for x in GR['stars'] if x[1]!='C']; print({g:(len(first(g)),collections.Counter(x[3] for x in GR[g])) for g in GR})
SECOF={'zodiac':'sky','bathing':'bathing','stars':'sky','pharma':'pharma','cosmology':'sky'}
TYP={'zodiac':('Z','CRP'),'stars':('A','CRP'),'cosmology':('C','CRP'),'bathing':('B','P'),'pharma':('P','P')}
def toks(p): return [w for w in open(p).read().split() if ok(w)]
def out(sec,arm): return [toks(B+f'work/t90_txt/{sec}_{arm} - {i:02d}.txt') for i in range(10)]
def labelrow(others):
    F_=collections.defaultdict(collections.Counter)
    for o in others:
        for w in first(o):
            f,s=split(w)
            if s: F_[kind(s)][f]+=1/len(first(o))
    return F_
def eleven(c):
    """a table row a scribe could use: eleven cells, two dice added, as table 2; commonest fronts on the likeliest totals"""
    ways={t:(6-abs(t-7))/36 for t in range(2,13)}; T=sum(c.values()); left={k:v/T for k,v in c.items()}; row={}
    for t in sorted(ways,key=lambda t:-ways[t]): k=max(left,key=lambda k:left[k]); row[t]=k; left[k]-=ways[t]
    return row
rows=[]; R={}
for g in ('zodiac','bathing','stars','cosmology','pharma'):
    lab=first(g); n=len(lab); sec=SECOF[g]; l1,l2,u2,fx,PL,CN=pickle.load(open(B+f'work/t90_tables_{sec}.pkl','rb')); it=list(CN); wt=[CN[q] for q in it]
    real=[w for l in text_lines(P,lambda p:p['I']==TYP[g][0],TYP[g][1]) for w in l if ok(w)]; LR={k:eleven(c) for k,c in labelrow([o for o in GR if o!=g]).items()}
    KD=lambda s:('e' if s[0]=='e' else 'rest')
    def ours(row):
        o=[]
        while len(o)<n:
            q=rng.choices(it,weights=wt)[0]
            if q in fx: w=fx[q]
            else:
                s=l1[q]; t=rng.randint(1,6)+rng.randint(1,6)
                if row=='label': w=LR[kind(s)][t]+s
                else:
                    c=[k for k in l2 if k[0]=='line']; k=next((k for k in c if k[1]==KD(s)),c[0]); w=l2[k][(t,)]+s
            if ok(w): o.append(w)
        return o
    T={a:out(sec,a) for a in ('ours','his','refit')}; samp=lambda a:rng.sample(T[a][rng.randrange(10)],n)
    ARM={'LABELS ours as it stands':(lab,lambda:ours('line')),'LABELS ours with a label row':(lab,lambda:ours('label')),'LABELS Naibbe his own':(lab,lambda:samp('his')),'LABELS Naibbe refitted':(lab,lambda:samp('refit')),'LABELS real text of the same pages':(lab,lambda:rng.sample(real,min(n,len(real)))),
         'TEXT ours':(None,lambda:samp('ours')),'TEXT Naibbe his own':(None,lambda:samp('his')),'TEXT Naibbe refitted':(None,lambda:samp('refit'))}
    nul=[auc1(lab,ours('label'),i,True) for i in range(60)]; ns=float(np.std(nul,ddof=1)); print(f'\n== {g}: {n} labels | real text there {len(real)} | null SD {ns:.3f}, 95% point {np.percentile(nul,95):.3f}'); R[g]={'n':n,'ns':ns,'bar':float(np.percentile(nul,95))}
    f=lambda ws:dict(ok_ot=np.mean([''.join(glyphs(w)[:2]) in ('ok','ot') for w in ws]),opens_o=np.mean([w[0]=='o' for w in ws]),opens_q=np.mean([w[0]=='q' for w in ws]),glyphs=np.mean([len(glyphs(w)) for w in ws]),types=len(set(ws))/len(ws),endings=len({split(w)[1] for w in ws}))
    R[g]['real labels']=f(lab); R[g]['real text']={k:np.mean([f(rng.sample(real,min(n,len(real))))[k] for _ in range(20)]) for k in f(lab)}
    for a,(tgt,fn) in ARM.items():
        S=[fn() for _ in range(40)]; A=[auc1(tgt if tgt else rng.sample(real,min(n,len(real))),s,i) for i,s in enumerate(S)]; d={k:float(np.mean([f(s)[k] for s in S])) for k in f(lab)}; R[g][a]=(float(np.mean(A)),float(np.std(A,ddof=1)),d); rows.append([g,n,a,round(np.mean(A),3),round(np.std(A,ddof=1),3),round(ns,3)]+[round(d[k],3) for k in d]); print(f'{a:36s} {np.mean(A):.3f} ({np.std(A,ddof=1):.3f}) |',{k:round(v,2) for k,v in d.items()},flush=True)
    for x in ('real labels','real text'): print(x,{k:round(float(v),2) for k,v in R[g][x].items()}); rows.append([g,n,x,'','','']+[round(float(v),3) for v in R[g][x].values()])
pickle.dump(R,open(B+'work/t90_labels.pkl','wb')); csv.writer(open(B+'T90_labels_table.csv','w')).writerows([['group','labels','arm','AUC (0.5 = same as the real vords)','SD over 40 draws','null SD','opens ok or ot','opens o','opens q','glyphs','different vords per vord','different endings']]+rows)
