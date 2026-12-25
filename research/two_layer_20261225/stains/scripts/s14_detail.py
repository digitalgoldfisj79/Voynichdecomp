"""T143, after the verdict (looked at afterwards, not part of the rule): page by page, by leaf, chance, and simple by-colour baseline"""
import sys,csv,json,numpy as np; sys.path.insert(0,'/home/claude/stains/scripts'); import s13_score as S; from scipy.stats import spearmanr
A={'Set_1':sys.argv[1].split(),'Set_2':sys.argv[2].split()}; r=np.random.default_rng(143)
st=[S.K['stain'][c] for c in A[S.K['stain_set']]]; tr=[S.K['trap'][c] for c in A[S.K['trap_set']]]
if spearmanr(range(22),[S.T.index(p) for p in st])[0]<0: st=st[::-1]
print('stain order :',' '.join(st)); print('trap order  :',' '.join(tr))
rows=[(p,S.T.index(p)+1,st.index(p)+1,st.index(p)-S.T.index(p)) for p in S.T]; d=[abs(x[3]) for x in rows]
print('exact %d of 22, within one %d, within two %d, furthest out %d'%(sum(x==0 for x in d),sum(x<=1 for x in d),sum(x<=2 for x in d),max(d)))
null=np.array([S.rho(list(r.permutation(S.T)),S.T) for _ in range(200000)]); a=S.rho(st,S.T); sg=np.array([spearmanr(range(22),r.permutation(22))[0] for _ in range(20000)])
print('correlation %.3f, null SD %.3f, ratio %.1f, best of 200,000 random orders %.2f'%(a,sg.std(),a/sg.std(),null.max()))
L=[103,104,105,106,107,108,111,112,113,114,115]; m=[np.mean([st.index(f'{n}{s}') for s in'rv']) for n in L]; lr=spearmanr(range(11),m)[0]; ln=np.array([spearmanr(range(11),r.permutation(11))[0] for _ in range(20000)]).std()
print('by leaf (11, front and back averaged): %.3f, null SD %.3f, ratio %.1f'%(lr,ln,lr/ln))
same=sum(x[:-1]==y[:-1] for x,y in zip(st,st[1:])); face=sum(abs(S.T.index(x)-S.T.index(y))==1 and x[:-1]!=y[:-1] for x,y in zip(st,st[1:])); print('neighbours that are one leaf front and back: %d of 11 possible; neighbours that are facing pages: %d of 10 possible (108v and 111r counted as facing)'%(same,face))
nb=np.array([S.near(list(r.permutation(S.T)),S.T) for _ in range(20000)]); print('neighbours right %d of 21; chance %.1f, SD %.1f'%(S.near(st,S.T),nb.mean(),nb.std()))
for h,lab in((slice(0,12),'f103-f108'),(slice(12,22),'f111-f115')):
    q=S.T[h]; print(lab,'alone: %.2f'%spearmanr(range(len(q)),[st.index(p) for p in q])[0])
sh=[(103,116),(104,115),(105,114),(106,113),(107,112),(108,111)]
for x,y in sh[1:]: print(f'sheet {x}/{y}: halves put {abs(np.mean([st.index(f"{x}{s}") for s in "rv"])-np.mean([st.index(f"{y}{s}") for s in "rv"])):.1f} places apart; today {abs(np.mean([S.T.index(f"{x}{s}") for s in "rv"])-np.mean([S.T.index(f"{y}{s}") for s in "rv"])):.1f}')
with open('/home/claude/stains/out/T143_answer1.csv','w',newline='') as f: w=csv.writer(f); w.writerow(['page','place_today','place_given_blind','difference']); w.writerows(rows)
for x in rows: print(*x,sep='\t')
