import pickle,re,collections,csv,io,contextlib
B='/home/claude/fresh_20261223/'
with contextlib.redirect_stdout(io.StringIO()):
    src=open(B+'scripts/t92_counts.py').read().split("X={'GART 1487 full'")[0]; exec(src)
S=pickle.load(open(B+'work/t105_all_ref.pkl','rb')); BASE={l for c in F.values() for (l,q) in c if q=='verb'}; SRC_={'Six Names c1400':'F304','Prayer book 1400-50':'F004','Gospel book 1402':'F091','Sermons 14c':'F259'}
_r=T.rows; T.rows=lambda k:[(0,a,a,l,p) for l,p,a in S[k] if re.search(r'\w',a) and not p.startswith('$')] if k in S else _r(k)
K=re.compile(r'^(gabriel|engel|t(a|h)u|thau|jordan|taufen?|gedeon|gideon|vlies|rebecca|brunn(en|e)?|flieszen|waschen|quelle|begieszen|wasser)$',re.I); CON=('noun','verb','adj'); MG={'brunn':'brunnen','brunne':'brunnen','thau':'tau','taufe':'taufen','Maria':'maria'}; Y=pickle.load(open(B+'work/t104_counts.pkl','rb')); TOT=collections.Counter(); ex=[]
for n,k in SRC_.items():
    x=[(*fix(l,p,w,k),w) for l,p,w in tagged(k) if p!='x']; hit=[i for i,(l,p,_) in enumerate(x) if K.match(l)]; keep=set(j for i in hit for j in range(max(0,i-40),min(len(x),i+41))); q=[MG.get(l,l) for j,(l,p,_) in enumerate(x) if j in keep and (p in CON or l.lower() in('maria','gabriel','johannes'))]; q=[w for w in q if w not in('capitel','capitulum') and not w.startswith(('~','<'))]
    print(n,'words',len(x),'hits',len(hit),'kept',len(q)); Y['water '+n]=[(w,'noun','') for w in q]; TOT.update({w:c/len(q)/4 for w,c in collections.Counter(q).items()})
    i=[j for j in hit if x[j][0] in('brunne','brunnen','brunn')][:1]
    if i: ex.append((n,' '.join(w for _,_,w in x[max(0,i[0]-14):i[0]+14])))
top=[w for w,_ in TOT.most_common(78)]; print(top); bath=[r[1] for r in csv.reader(open(B+'T104_bath_words.csv'))][1:]; print('shared with bath list',len(set(top)&set(bath))); [print(e) for e in ex]
csv.writer(open(B+'T105_quire13_two_lists.csv','w')).writerows([['rank','bath list (75/84, 78/81)','water-of-life list (76/83, 77/82, 79/80)','share']]+[[i+1,bath[i],w,round(TOT[w],4)] for i,w in enumerate(top)]); pickle.dump(Y,open(B+'work/t105_counts.pkl','wb'))
