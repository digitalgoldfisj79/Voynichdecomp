"""T139 bound (after the headline): does it rest on a few common vords, or on the eo / ol families? Which vords carry it?"""
import sys,csv,collections,numpy as np
sys.path.insert(0,'/home/claude/fresh_20261223/scripts'); from t139_ends import *
import t139_ends as M
A=allsheets(); H=A['H','A','1']; P=dict(A['P','A','1']); rng=np.random.default_rng(1394)
G=dict(early={k:v for k,v in H.items() if k[0] in 'ABCDEFG'},late={k:v for k,v in H.items() if k[0] in 'OQ'},jars=P)
W={g:collections.Counter(w for v in d.values() for _,_,l in v for w in l if OK.fullmatch(w)) for g,d in G.items()}; N={g:sum(c.values()) for g,c in W.items()}; allw=sum(W.values(),collections.Counter()); top=[w for w,_ in allw.most_common(30)]
def run(keep):
    V=counts({(g,k):[(f,s,[w for w in l if keep(w)]) for f,s,l in v] for g,d in G.items() for k,v in d.items()},'whole vord'); E,L,J=([V[k] for k in V if k[0]==g] for g in('early','late','jars')); v,a,b,t,s,r0,r1=verdict(sum(m.sum(0) for m in L),E,J,rng); return v,a,b,t,s,(v-r0.mean())/(r0.std(ddof=1)*np.sqrt(1/2+1/len(r0)))
out=[]
for n,f in (('all',lambda w:True),('10 commonest vords out',lambda w:w not in top[:10]),('30 commonest vords out',lambda w:w not in top),('vords with eo out',lambda w:'eo' not in w),('vords with eo or ol out',lambda w:'eo' not in w and 'ol' not in w),('vords seen in all three groups only',lambda w:all(W[g][w] for g in W))): r=run(f); out.append([n,round(r[0],2),round(r[1][0],2),round(r[1][1],2),round(r[2][0],2),round(r[2][1],2),r[3],r[4],round(r[5],1)]); print(out[-1])
csv.writer(open(R0+'T139_bound.csv','w')).writerows([['vords kept','late plants','plants low','plants high','jars low','jars high','TIME','SUBJECT','SDs above the plants']]+out)
p=lambda g,w:1000*W[g][w]/N[g]; c=sorted(allw,key=lambda w:-abs((p('late',w)**.5-p('early',w)**.5)*(p('jars',w)**.5-p('early',w)**.5)) if allw[w]>=15 else 0)[:14]
rows=[[w,round(p('early',w),1),round(p('late',w),1),round(p('jars',w),1)] for w in c]; [print(r) for r in rows]; csv.writer(open(R0+'T139_vords.csv','w')).writerows([['vord','early plants in 1,000','late plants','jars']]+rows)
