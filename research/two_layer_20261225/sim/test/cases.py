"""random throws through the T116 scribe on every page layout of all six sections, both table sets"""
import sys,json,random; sys.path.insert(0,'/home/claude/fresh_20261223/scripts'); import t116_scribe as S
out=[]; rng=random.Random(118); nv=0
for s in ['herbalB','herbalA','pharma','stars','bathing','sky']:
    x=json.load(open(f'/home/claude/sim/build/sec_{s}.json'))
    for h,t in enumerate(x['halves']):
        for f,g,ls in t['pages']:
            q=x['seq'][g][rng.randrange(len(x['seq'][g]))]; need=sum(n for _,n in ls); a=rng.randrange(max(1,len(q)-need)); notes=[t['strip'][i] for i in q[a:a+rng.choice([need,need//4])]]; D=[]; C=[]
            def th(): D.append((rng.randint(1,6),rng.randint(1,6))); return D[-1]
            def cl(): C.append(rng.random()<2/3); return C[-1]
            o,own,ownf=S.page(t,[(bool(p),n) for p,n in ls],notes,th,cl); out.append(dict(s=s,h=h,f=f,ls=ls,notes=notes,D=D,C=C,out=o,own=own,ownf=ownf,back=S.readback(t,o))); nv+=sum(map(len,o))
json.dump(out,open('/home/claude/sim/test/cases.json','w')); print(len(out),'pages',nv,'vords')
