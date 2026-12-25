import pickle,re,collections,csv
B='/home/claude/fresh_20261223/'; X=pickle.load(open(B+'work/t103_counts.pkl','rb')); K=re.compile(r'^(bad|baden|badestube|schwitzen|schwei(sz|ss|ß).*|.*bad)$'); CON=('noun','verb','adj'); P={}; SEQ={}
for b in('Health 1443','Breslau','Ortolf','Admont'):
    x=X[b]; hit=[i for i,(l,p,_) in enumerate(x) if K.match(l) and l not in('gnad',)]; keep=set(j for i in hit for j in range(max(0,i-40),min(len(x),i+41))); s=[(l,p) for j,(l,p,_) in enumerate(x) if j in keep]; q=[{'bähen':'bähen'}.get(l,l) for l,p in s if p in CON]; SEQ[b]=q
    print(b,'hits',len(hit),collections.Counter(x[i][0] for i in hit).most_common(6),'| words in passages',len(s),'| kept',len(q))
for b,q in SEQ.items(): P[b]=collections.Counter(q)
T=collections.Counter(); [T.update({w:n/len(SEQ[b])/len(P) for w,n in c.items()}) for b,c in P.items()]; top=[w for w,_ in T.most_common(78)]; print(top)
h=[r[1] for r in csv.reader(open(B+'T103_word_lists.csv'))][1:]; s=[r[3] for r in csv.reader(open(B+'T103_word_lists.csv'))][1:]; print('shared with herbal',len(set(top)&set(h)),'stars',len(set(top)&set(s))); print('only here:',[w for w in top if w not in h and w not in s])
csv.writer(open(B+'T104_bath_words.csv','w')).writerows([['rank','word','share']]+[[i+1,w,round(T[w],4)] for i,w in enumerate(top)]); Y=dict(X); [Y.__setitem__('bath '+b,[(w,'noun','') for w in q]) for b,q in SEQ.items()]; pickle.dump(Y,open(B+'work/t104_counts.pkl','wb'))
