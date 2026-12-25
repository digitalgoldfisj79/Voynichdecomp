"""step-by-step search: change one to three dials of a good build, keep it if the mean of the two tuning sections drops. usage: t112_climb.py PREFIX SECONDS SEED starts..."""
import subprocess,sys,time,random,pickle,json,os
B='/home/claude/fresh_20261223/'; pre,T,seed=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]); g=random.Random(seed); t0=time.time()
S={s:subprocess.Popen(['python3',B+'scripts/t112_gen4.py',s,'serve'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) for s in('bathing','herbalA')}
G=dict(v=[.4,.45,.5,.55,.6,.65,.7,.75],k=[4,5,6,8,10,12],m=[0,2,3],n=[20,30,40,50,60,78],fav=[0,.05,.1,.15,.2,.25,.3],nf=[1,2,3,4],favw=[0,1],va=[0,.05,.1,.15,.2,.3],rw=[0,.05,.1,.15],ra=[0,.02,.04,.06],rf=[0,.05,.1],jf=[0,.05,.1,.15,.2,.25,.3,.4],jo=[.2,.3,.4,.5,.6],jb=[0,.05,.1,.15,.2],js=[0,.03,.06,.1,.15],ffr=[0,.08,.17,.25],rows=['R3','R4','R5','R6','R8'],cols=['K1','K2','K3','K4','K5'],th=['T11','F12','F18','P21'],fth=['T11','F12','F18','P21'],jth=['D6','T11','F18'],lastf=[0,1],wh=[0,1],loc=[0,30,60,120],unit=['folio','side'],bare=[1])
n=0; LOG=open(B+f'work/t112_{pre}.log','w')
def ev(o):
    global n; n+=1; tag=f'{pre}{n:04d}'; l=f"{tag} "+' '.join(f'{k}={v}' for k,v in o.items())+'\n'
    for s in S: S[s].stdin.write(l); S[s].stdin.flush()
    r={s:S[s].stdout.readline().split() for s in S}; c=max(int(r[s][1]) for s in S); j=sum(float(r[s][0]) for s in S)/2; LOG.write(f"{tag} {j:.3f} {r['bathing'][0][:5]} {r['herbalA'][0][:5]} cells {c} in2 {r['bathing'][2]} {r['herbalA'][2]} {json.dumps(o)}\n"); LOG.flush(); return j if c<=414 else 99,tag
st=[]
for t in sys.argv[4:]:
    o=pickle.load(open(B+f'work/t112_res4/bathing@{t}.pkl','rb'))['o']; o={k:o.get(k,G[k][0]) for k in G}; o.update(reps=3); st.append((ev(o),o))
best=sorted(st,key=lambda x:x[0][0])[:4]
while time.time()-t0<T:
    (j,t),o=g.choice(best[:4]); p=dict(o)
    for _ in range(g.choice([1,1,2,3])):
        k=g.choice([k for k in G if len(G[k])>1]); q=G[k]; i=q.index(p[k]) if p[k] in q else 0; p[k]=g.choice(q) if isinstance(q[0],str) or g.random()<.3 else q[max(0,min(len(q)-1,i+g.choice([-1,1])))]
    if p==o: continue
    r=ev(p); best.append((r,p)); best=sorted(best,key=lambda x:x[0][0])[:4]
print(n,'tried'); [print(t,round(j,3),{k:v for k,v in o.items()}) for (j,t),o in best]
for s in S: S[s].stdin.close()
