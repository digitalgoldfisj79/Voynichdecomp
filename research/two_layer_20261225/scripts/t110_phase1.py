src=open('/home/claude/fresh_20261223/scripts/t110_cuts.py').read().split("\nif __name__")[0]; exec(src)
D=pickle.load(open(B+'work/t110_german.pkl','rb')); bk=sorted({k for _,k,_ in D}); r=random.Random(1100); r.shuffle(bk); DEV=set(bk[::2]); HO=[k for k in bk if k not in DEV]; RF={}
for v in VER:
    x=[z for (a,k,_),z in D.items() if a==v and k in DEV]; f=np.mean([z['f'] for z in x],0); e=np.mean([z['e'] for z in x],0); q=lambda y,a:float(np.quantile(y,a))
    RF[v]=dict(f=f,e=e,lf=q([tv(z['f'],f) for z in x],.95),le=q([tv(z['e'],e) for z in x],.95),tie=(q([z['tie'] for z in x],.025),q([z['tie'] for z in x],.975)),wh=(q([z['wh'] for z in x],.025),q([z['wh'] for z in x],.975)))
def check(z,v):
    R=RF[v]; return (tv(z['f'],R['f'])<=R['lf'],tv(z['e'],R['e'])<=R['le'],R['tie'][0]<=z['tie']<=R['tie'][1],R['wh'][0]<=z['wh']<=R['wh'][1])
if __name__=='__main__':
    print(f"{'version':58s} held-out pass | shuffled halves pass | wrong versions pass | tie range | wholes range"); own=[];sh=[];wr=[]
    for v in VER:
        a=[all(check(D[v,k,0],v)) for k in HO if (v,k,0) in D]; b=[]; c=[]
        for k in HO:
            if (v,k,0) in D:
                W=win(stream(S[k],v[0]))[0]; p=[OP[v[1]](x) for x in W]; q_=[EN[v[2]](x) for x in W]; nrg.shuffle(q_); b.append(all(check(four(list(zip(p,q_))),v))); c+=[all(check(D[u,k,0],v)) for u in VER if u!=v and (u,k,0) in D]
        own+=a; sh+=b; wr+=c; R=RF[v]; print(f"{str(v):58s} {np.mean(a):.0%} ({len(a)}) | {np.mean(b):.0%} | {np.mean(c):.0%} | {R['tie'][0]:.2f}-{R['tie'][1]:.2f} | {R['wh'][0]:.0f}-{R['wh'][1]:.0f}")
    print(f'ALL: own cut {np.mean(own):.1%}, shuffled {np.mean(sh):.1%}, wrong cut {np.mean(wr):.1%}'); pickle.dump(RF,open(B+'work/t110_frozen.pkl','wb'))
