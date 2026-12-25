"""T92 step 3: the proper top 104 against the 104 on the frozen build's sheet; what I had merged; what the commonest word really is."""
import pickle, collections, csv, json, importlib.util, sys, numpy as np
B='/home/claude/fresh_20261223/'; X=pickle.load(open(B+'work/t92_counts.pkl','rb')); s=importlib.util.spec_from_file_location('t',B+'scripts/t78_tags.py'); T=importlib.util.module_from_spec(s); s.loader.exec_module(T)
s=importlib.util.spec_from_file_location('l',B+'scripts/t79_lists.py'); GT=importlib.util.module_from_spec(s); s.loader.exec_module(GT); M=GT.T.M
l1,l2,u2,fx,PL,CN=pickle.load(open(B+'work/t90_tables_herbalA.pkl','rb')); CON=('noun','verb','adj')
C={k:collections.Counter(l for l,p,_ in o if p in CON and l!='<unknown>' and not l.startswith('~')) for k,o in X.items()}; N={k:len(o) for k,o in X.items()}; K=list(X); S={k:sum(c.values()) for k,c in C.items()}
rk={k:{w:i+1 for i,(w,_) in enumerate(c.most_common())} for k,c in C.items()}; f='GART 1487 full'; g='Gart 1485 sample'; h='Herbal 1511'
print('texts',len(K),'words',sum(N.values()))
print('\nnumber one content word:'); [print(f"  {k:18s} {N[k]:6d} words, {S[k]:5d} content | "+', '.join(f'{w} {n} ({n/S[k]:.1%})' for w,n in C[k].most_common(5))) for k in K]
print('\nrank (per 1,000 running words):'); W='sprechen gut nutzen nehmen trinken machen kraut wurzel wein wasser sieden benehmen legen'.split()
for w in W: print(f'  {w:9s}',' | '.join(f"{k[:9]} {rk[k].get(w,'-')} ({1000*C[k][w]/N[k]:.1f})" for k in K))
A={w for w,_ in C[f].most_common(104)}; b={w for w,_ in C[g].most_common(104)}; H={w for w,_ in C[h].most_common(104)}; print('\ntop 104 shared: 1487 v 1485 sample',len(A&b),'| 1487 v 1511',len(A&H),'| all three',len(A&b&H))
u=sorted(A|b); sp=lambda x,y: np.corrcoef([np.log(1000*C[x][w]/N[x]+.1) for w in u],[np.log(1000*C[y][w]/N[y]+.1) for w in u])[0,1]; print('log-frequency agreement over both top 104s: 1487 v 1485',round(sp(f,g),2),'| 1487 v 1511',round(sp(f,h),2))
M=dict(M); M.setdefault('schaden',[]); M['tier']=M.get('thier',[]); M['statt']=[]; M['geruch']=M.get('geruch',[]) or M.get('gerauch',[])
inv=collections.defaultdict(list); [inv[t].append(w) for w,ts in M.items() for t in ts]
rows=[]
for q in PL:
    c=sorted(((w,C[f][w],C[g][w],C[h][w]) for w in inv[q] if C[f][w]+C[g][w]+C[h][w]),key=lambda x:-x[1]); rows.append((q,fx.get(q) or l1[q],CN[q],sum(x[1] for x in c),c))
rows.sort(key=lambda r:-r[3]); print('\nconcepts on the sheet and the words inside (full Gart, 1485, 1511):'); [print(f'  {q:28s} {sg:6s} mine {n:4d} | Gart {t:4d} | '+', '.join(f'{w} {a}/{b_}/{c_}' for w,a,b_,c_ in c[:7])) for q,sg,n,t,c in rows[:40]]
cov=lambda L,k: sum(C[k][w] for w in L)/S[k]; MW={w for q in PL for w in inv[q]}
print('\nshare of content words the list can write: my 104 concepts',{k:round(cov(MW,k),2) for k in (f,g,h)},'| proper 104 words',{k:round(cov(A,k),2) for k in (f,g,h)})
P=collections.Counter()      # pooled: each of the two herbals weighs the same
for k in (f,h): 
    for w,n in C[k].items(): P[w]+=500*n/N[k]
top=[w for w,_ in P.most_common(104)]; miss=[w for w in top if w not in MW]; print('\nproper pooled top 104 (Gart 1487 + 1511, equal weight):',' '.join(top)); print('\nof these NOT on my sheet:',len(miss),' '.join(miss))
best={q:max((P[w] for w in inv[q]),default=0) for q in PL}; cut=P[top[-1]]; out=[q for q in PL if best[q]<cut]; print('\non my sheet, but no word in it makes the proper 104:',len(out),' '.join(x.split('/')[1] for x in out))
tot=sum(P[w] for w in top); print('\ncommonest word as a share of what is written with the proper 104:',[(w,round(P[w]/tot,4)) for w in top[:8]],'| nutzen',round(P['nutzen']/tot,4),'nehmen',round(P['nehmen']/tot,4),'| both',round((P['nutzen']+P['nehmen'])/tot,4)); BK='sprechen meister capitel buch nennen beschreiben heiszen'.split(); t2=[w for w in P if w not in BK]; t2=sorted(t2,key=lambda w:-P[w])[:104]; tt=sum(P[w] for w in t2); print('leaving out the book-talk words',BK,':',[(w,round(P[w]/tt,4)) for w in t2[:8]])
with open(B+'T92_word_counts.csv','w',newline='') as fh:
    w_=csv.writer(fh); w_.writerow(['dictionary word','part of speech','rank, pooled herbals','on current sheet as']+[f'{k}: count' for k in K]+[f'{k}: per 1000' for k in K]); ps={}
    for o in X.values():
        for l,p,_ in o: ps.setdefault(l,collections.Counter())[p]+=1
    al=sorted(set(P),key=lambda w:-P[w]); al+=sorted({w for k in K for w in C[k]}-set(al),key=lambda w:-sum(C[k][w]/N[k] for k in K))
    for i,w in enumerate(al):
        if i<104 or sum(C[k][w] for k in K)>=5: w_.writerow([w,ps[w].most_common(1)[0][0],i+1 if w in P else '',' + '.join(x.split('/')[1] for x in M.get(w,[]) if x in PL)]+[C[k][w] for k in K]+[round(1000*C[k][w]/N[k],2) for k in K])
with open(B+'T92_merged_concepts.csv','w',newline='') as fh:
    w_=csv.writer(fh); w_.writerow('concept on sheet,sign,count I used,full Gart total,words inside (full Gart/1485/1511)'.split(',')); [w_.writerow([q,sg,n,t,'; '.join(f'{a} {b1}/{c1}/{d1}' for a,b1,c1,d1 in c)]) for q,sg,n,t,c in rows]
print('\n== words actually written, and doubles, with the proper 104 =='); TS=set(top)
for k in (f,g,h):
    q=[l for l,p,_ in X[k] if p in CON and l in TS]; d=collections.Counter(a for a,b in zip(q,q[1:]) if a==b); print(f'  {k}: {len(q)} of {N[k]} words are on the list ({len(q)/N[k]:.0%}); same word twice running {sum(d.values())/len(q):.1%}; {d.most_common(6)}; gut = {q.count("gut")/len(q):.1%}, nutzen {q.count("nutzen")/len(q):.1%}, nehmen {q.count("nehmen")/len(q):.1%}, commonest {collections.Counter(q).most_common(3)}')
print('merged concept shares:',[(r[0].split('/')[1],r[3]) for r in rows[:8]])
