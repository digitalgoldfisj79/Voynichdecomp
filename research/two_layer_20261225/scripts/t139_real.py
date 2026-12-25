"""T139: power on the real ends first, then the late plant pages. -> T139_place.csv"""
import sys,pickle,csv,numpy as np
sys.path.insert(0,'/home/claude/fresh_20261223/scripts'); from t139_ends import *; from t139_place import CUTS
A=allsheets(); H=A['H','A','1']; P=dict(A['P','A','1']); early={k:v for k,v in H.items() if k[0] in 'ABCDEFG'}; late={k:v for k,v in H.items() if k[0] in 'OQ'}; print('sheets',len(early),len(late),len(P),'left out',[k for k in H if k not in early and k not in late]); rng=np.random.default_rng(1393); rows=[]
def prep(cut,inner=False,jars=None):
    J=P if jars is None else {k:P[k] for k in jars}; V=counts({**{('e',k):v for k,v in early.items()},**{('l',k):v for k,v in late.items()},**{('p',k):v for k,v in J.items()}},cut,inner); return V,[V[k] for k in V if k[0]=='e'],[V[k] for k in V if k[0]=='p'],[V[k] for k in V if k[0]=='l']
# power, late pages not used: stand-ins of 846 vords, share s of one jar sheet
D={s:[] for s in(0,.25,.5,.75,1)}
V,E,J,_=prep('whole vord'); a,b,r0,r1=ends(E,J,rng); print('whole vord ranges: plants (%.2f %.2f) jars (%.2f %.2f)'%(*a,*b),'| single jar sheets',np.round(r1,2),'| SD of single plant sheets %.2f'%r0.std(ddof=1)); 
for f in('dev','held'):
    q=pickle.load(open(OUT+f+'.pkl','rb'))
    for s in D: D[s]+=list(q[s][:,5])
for s in D: v=np.array(D[s]); print('  planted share of jars',s,'middle reading %.2f'%np.median(v),'| called TIME %.2f SUBJECT %.2f BOTH %.2f'%((v>a[1]).mean(),(v<b[0]).mean(),((v>a[1])&(v<b[0])).mean()))
if sys.argv[1]!='open': raise SystemExit
for lab,inner,jars in(('all vords',False,None),('inside the line only',True,None),('jars of quire S only',False,['S1','S2']),('jar sheet next door only',False,['O2'])):
    for cut in CUTS:
        V,E,J,L=prep(cut,inner,jars)
        if len(J)>1: x=sum(m.sum(0) for m in L); v,a,b,t,s,r0,r1=verdict(x,E,J,rng); one=[read(m.sum(0),E,J,rng) for m in L]; rows.append([lab,cut,round(v,3),*[round(z,3) for z in(*a,*b)],t,s,*[round(z,3) for z in one],round((v-r0.mean())/(r0.std(ddof=1)*np.sqrt(1/2+1/len(r0))),2)])
        else:
            x=sum(m.sum(0) for m in L); r0=np.array([read(E[i].sum(0),E[:i]+E[i+1:],J,rng) for i in range(len(E))]); w=T.ppf(.975,len(E)-1)*r0.std(ddof=1)*np.sqrt(1/2+1/len(E)); v=read(x,E,J,rng); rows.append([lab,cut,round(v,3),round(r0.mean()-w,3),round(r0.mean()+w,3),'','',int(v>r0.mean()+w),'',*[round(read(m.sum(0),E,J,rng),3) for m in L],round((v-r0.mean())/(r0.std(ddof=1)*np.sqrt(1/2+1/len(r0))),2)])
        print(rows[-1])
csv.writer(open(R0+'T139_place.csv','w')).writerows([['which vords and jars','cut','late plants','plants range low','plants range high','jars range low','jars range high','TIME MATTERS','SUBJECT MATTERS','sheet f87 to f90','sheet f93 to f96','distance above the plants, in SDs']]+rows)
# each early quire left out in turn, whole vord and letter pairs
for cut in('whole vord','letter pairs'):
    V,E,J,L=prep(cut); K=[k[1] for k in V if k[0]=='e']; o={}
    for q in 'ABCDEFG': i=[n for n,k in enumerate(K) if k[0]==q]; o[q]=round(read(sum(E[n].sum(0) for n in i),[E[n] for n in range(len(E)) if n not in i],J,rng),2)
    print(cut,'place of each early quire, left out:',o)
