"""the writer's OWN battery and Ed's chunk classifier, on the five sections together."""
import os,sys,json,pickle,glob,re,random,collections,numpy as np,warnings; warnings.filterwarnings('ignore')
B='/home/claude/fresh_20261223/'; sys.path.insert(0,B+'work/t113/q_whole/scribe'); sys.path.insert(0,B+'scripts')
import measures as M; from t53_auc_real import chunks,auc
Lc=json.load(open(B+'work/t113/corpus_split.json')); M.set_reference(Lc); IX={(l['page'],l['li']):l for l in Lc}
os.environ['SECN']='herbalA'; import subprocess
SEC=('herbalA','pharma','herbalB','stars','bathing')
if not os.path.exists(B+'work/t113/lay.pkl'):
    lay={}
    for s in SEC:
        out=subprocess.run(['python3','-c',f"""import os,sys,pickle;os.environ['SECN']='{s}';sys.argv=['x']
exec(open('{B}scripts/t112_lib.py').read());C=card('{s}');sys.stdout.buffer.write(pickle.dumps([(f,len(pg)) for f,pg in zip(C.names,C.PG)]))"""],capture_output=True).stdout; lay[s]=pickle.loads(out)
    pickle.dump(lay,open(B+'work/t113/lay.pkl','wb'))
lay=pickle.load(open(B+'work/t113/lay.pkl','rb')); slot={s:[(f,i) for f,n in lay[s] for i in range(n)] for s in SEC}
order={(l['page'],l['li']):k for k,l in enumerate(Lc)}
def fromtxt(pat,i):
    d={}
    for s in SEC:
        L=[l.split() for l in open(B+pat%s+f' - {i:02d}.txt').read().split('\n')]
        for (f,li),ws in zip(slot[s],L): d[f,li]=ws
    return d
def lines(d):
    out=[]
    for k in sorted((k for s in SEC for k in slot[s] if k in IX),key=order.get):
        ws=[w for w in d.get(k,[]) if w and all(c in M.OK for c in w)]
        if not ws: continue
        r=IX[k]; gb=list(r['gb'])[:len(ws)]+[False]*(len(ws)-len(r['gb'])); out.append(dict(r,ws=ws,gb=gb))
    return out
real=lines({k:l['ws'] for k,l in IX.items()}); T={k:f'work/t112_txt/%s@{k}' for k in('F_base','F_four','F_wide','F_three','F_close','F_first','F_starts')}
Rr=M.evaluate(real,seed=1); fol=lambda l:int(re.search(r'(\d+)',l['page']).group(1)) if re.search(r'(\d+)',l['page']) else 0
def seq(ls): # words section by section
    by=collections.defaultdict(list); sec={k:s for s in SEC for k in slot[s]}
    for l in ls: by[sec[l['page'],l['li']]].extend(l['ws'])
    return by
def ch(ls,n=120): return np.vstack([chunks(v,n) for v in seq(ls).values() if len(v)>=2*n])
X=ch(real); FE=['length','length spread','pairing','different','once','H1','H2','commonest glyph']; rnd=random.Random(7); gate=[]
for r in range(200): ix=list(range(len(X))); rnd.shuffle(ix); h=len(ix)//2; gate.append(auc(X[ix[:h]],X[ix[h:]],r))
print('chunks of the manuscript',len(X),'| real halves by chance',round(np.mean(gate),3),'95% below',round(np.quantile(gate,.95),3))
a=[l for l in real if fol(l)%2]; b=[l for l in real if fol(l)%2==0]; Ra,Rb=M.evaluate(a,seed=1),M.evaluate(b,seed=1); okh=M.compare(Rb,Ra); print('his battery:',len(Rr),'measures | real odd folios against even',sum(okh.values()),'| classifier odd against even',round(auc(ch(a),ch(b)),3)); OUT={'gate':gate,'odd_even':sum(okh.values()),'n':len(Rr),'real':Rr}
for k,p in T.items():
    E=[];A=[];S=[]
    for i in range(5):
        G=lines(fromtxt(p,i)); E.append(M.evaluate(G,seed=i)); Y=ch(G); A.append(np.mean([auc(X,Y,q) for q in range(3)])); S.append([(Y[:,j].mean()-X[:,j].mean())/X[:,j].std() for j in range(8)])
    m={q:float(np.nanmean([e[q] for e in E])) for q in Rr}; ok=M.compare(Rr,m); each=[sum(M.compare(Rr,e).values()) for e in E]; err=np.nanmedian([abs(np.log(max(abs(m[q]),1e-6)/max(abs(Rr[q]),1e-6))) for q in Rr if abs(Rr[q])>=.02 and m[q]==m[q]])
    OUT[k]=dict(ok=sum(ok.values()),each=each,err=float(err),auc=A,shift=np.mean(S,0),miss=[q for q in ok if not ok[q]],m=m); print(f"{k:16s} his battery {sum(ok.values())}/{len(Rr)} (single texts {each}) median error {err:.1%} | classifier {np.mean(A):.3f} ({np.std(A,ddof=1):.3f}) | shifts",dict(zip(FE,np.mean(S,0).round(2))),flush=True)
OWN=[q for q in Rr if any(x in q for x in ('Last word of line ends -m','Line-end -m','[R4.3]','[R14.2]','[R1.3]','[R4.2]','Lift -r | a-','Lift -y | a-','Same first glyph as line n-1','[H8]','[R6.1] Closed'))]
print('measures of the four rules themselves:',len(OWN),OWN)
for k in T: ok=M.compare(Rr,OUT[k]['m']); print(f"{k:10s} all {sum(ok.values())}/{len(Rr)} | the rules' own {sum(ok[q] for q in OWN)}/{len(OWN)} | the rest {sum(v for q,v in ok.items() if q not in OWN)}/{len(Rr)-len(OWN)}")
b=M.compare(Rr,OUT['F_base']['m'])
for k in('F_four','F_wide'): o=M.compare(Rr,OUT[k]['m']); print(k,'gained',[q for q in o if o[q] and not b[q]],'lost',[q for q in o if b[q] and not o[q]]); print('   still missing',[(q[:48],round(Rr[q],2),round(OUT[k]['m'][q],2)) for q in o if not o[q]])
OUT['OWN']=OWN; pickle.dump(OUT,open(B+'work/t114_battery.pkl','wb'))
