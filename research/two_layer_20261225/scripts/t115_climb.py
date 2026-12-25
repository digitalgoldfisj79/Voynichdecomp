"""step-by-step search: change one to three dials of a good build, keep it if the mean of the two tuning sections drops. usage: t112_climb.py PREFIX SECONDS SEED starts..."""
import subprocess,sys,time,random,pickle,json,os
B='/home/claude/fresh_20261223/'; pre,T,seed=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]); g=random.Random(seed); t0=time.time()
SS=('stars','bathing','herbalA','herbalB','pharma')
S={s:subprocess.Popen(['python3',B+'scripts/t115_gen12.py',s,'serve'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) for s in SS}
CON=pre[0]=='k'; PF,NOA,CQ,CA=([0,2],[0,1],[0,1,2,3],[0,1,2,3]) if CON else ([0],[0],[0],[0])
G=dict(k=[6,7,8,9,10,12],m=[0,1],n=[40,50,60,78],rows=['R3','R4','R5','R7','R8'],frows=['same','R3','R4'],cols=['K2','K3','K4','K5'],nv=[2,3],above=[0,1],ashare=[2,3,6],favq=[1,2,3],fshare=[2,3,6],ffr=[0,1],usual=[0,3],op=[0],hr=[.33,.5,.67,1.],cap=[6,7,8],lastf=[0,1],loc=[20,40,60,120],grid=['T','F'],sl=[2,3,4],sa=[3,4,5],kind=['free'],rep=[0,3,6],nr=[1],unit=['folio','side'],lay=['freq'],bare=[1],jq=[1],cal=[0,2],cl=[0],clk=['m'],pf=PF,noa=NOA,dis=NOA,cq=CQ,ca=CA)
n=0; LOG=open(B+f'work/t115_{pre}.log','w')
def ev(o):
    global n; n+=1; tag=f'{pre}{n:04d}'; l=f"{tag} "+' '.join(f'{k}={v}' for k,v in o.items())+'\n'
    for s in S: S[s].stdin.write(l); S[s].stdin.flush()
    r={s:S[s].stdout.readline().split() for s in S}; c=max(int(r[s][1]) for s in S); j=sum(float(r[s][0]) for s in S)/len(S); LOG.write(f"{tag} {j:.3f} "+' '.join(r[s][0][:5] for s in SS)+f" cells {c} {json.dumps(o)}\n"); LOG.flush(); return j if c<=414 else 99,tag
st=[]
base=pickle.load(open(B+'work/t115_res/bathing@X.pkl','rb'))['o']
for t in sys.argv[4:]:
    o=dict(base)
    if t[0]=='{': o.update(json.loads(t))
    elif t!='X': o.update(json.loads([l for f in __import__('glob').glob(B+'work/t112_r2*.log') for l in open(f) if l.startswith(t+' ')][0].split(' cells ')[1].split(' ',1)[1]))
    o={k:o.get(k,G[k][0]) for k in G}; o.update(reps=2); st.append((ev(o),o))
best=sorted(st,key=lambda x:x[0][0])[:4]
while time.time()-t0<T:
    (j,t),o=g.choice(best[:4]); p=dict(o)
    for _ in range(g.choice([1,1,2,3])):
        k=g.choice([k for k in G if len(G[k])>1]); q=G[k]; i=q.index(p[k]) if p[k] in q else 0; p[k]=g.choice(q) if isinstance(q[0],str) or g.random()<.3 else q[max(0,min(len(q)-1,i+g.choice([-1,1])))]
    if p==o: continue
    r=ev(p); best.append((r,p)); best=sorted(best,key=lambda x:x[0][0])[:4]
print(n,'tried'); [print(t,round(j,3),{k:v for k,v in o.items()}) for (j,t),o in best]
for s in S: S[s].stdin.close()
