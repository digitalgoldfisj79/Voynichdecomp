"""power on the manuscript itself. Y = the section with its endings renamed among endings of like frequency (no shared meaning); share f of its lines replaced by lines from pages of X that are kept out of X"""
exec(open('/home/claude/fresh_20261223/scripts/t102_blind.py').read().split("if __name__")[0])
import sys; M={s:pickle.load(open(B+f'work/t102_ms_{s}.pkl','rb')) for s in('herbalB','stars','bathing')}; rng=random.Random(int(sys.argv[1])); K=40; PR=(('herbalB','stars'),('herbalB','bathing'),('stars','bathing')); OUT=[]
def once(f,shape):
    v=[]
    for a,b in PR:
        if rng.random()<.5: a,b=b,a
        X,Y,od=lean(M[a],M[b]); G=shapes(od); fr=np.bincount([s for p in Y for l in p for s in l if s>=0],minlength=K); o=list(np.argsort(-fr)); q=o[:]
        for i in range(0,K,6): s=q[i:i+6]; rng.shuffle(s); q[i:i+6]=s
        m={int(x):int(y) for x,y in zip(o,q)}; p=X[:]; rng.shuffle(p); h=len(p)//2; X1,X2=p[:h],p[h:]; pool=[l for g in X2 for l in g]
        Y=[[(rng.choice(pool) if rng.random()<f else [m.get(s,-1) for s in l]) for l in g] for g in Y]; fn=(lambda P:phi_shape(P,K,G)) if shape else (lambda P:phi(P,K,'next')); r=compare2(X1,Y,K,fn,rng,40,6,8); v.append(r['ratio'])
    return np.mean(v)
for shape in(0,1):
    for f in(0,.15,.25,.4):
        z=[once(f,shape) for _ in range(30)]; OUT.append((shape,f,z)); print(f"shape-corrected {shape} planted share {f:.2f}: mean {np.mean(z):+.2f} SD {np.std(z,ddof=1):.2f} | over .18: {np.mean(np.array(z)>.18):.0%} | .10 or under: {np.mean(np.array(z)<=.10):.0%}",flush=True)
pickle.dump(OUT,open(B+f'work/t102_plant_{sys.argv[1]}.pkl','wb'))
