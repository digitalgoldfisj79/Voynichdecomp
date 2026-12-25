"""bound on T107: do shared lines give the right gaps with the WRONG endings? and the same with a plain cut"""
import runpy,sys; src=open('/home/claude/fresh_20261223/scripts/t108_shape.py').read().split("if __name__")[0]; exec(src)
P3=[(2,3),(2,4),(3,4)]; rows=[['cut','T107 version','quire 13 as a whole, from its own endings','SD','sheet groups, from their own endings','SD','gap miss','SD']]
for cn,fn in CUT.items():
    M_=collections.Counter(fn(w) or '-' for ws in MS['bathing'].values() for w in ws); MGc={g:collections.Counter(fn(w) or '-' for w in MG[g]) for g in(2,3,4)}; mg=np.mean([[dist(MG[a],MG[b],fn,1500) for a,b in P3] for _ in range(4)],0); print('##',cn,'manuscript gaps',mg.round(3))
    for t in('three_own_bbb','three_own_bll','three_own_bwl','three_shared_bwl','three_shared_blw'):
        d=[];e=[];m=[]
        for p in sorted(glob.glob(BASE+f'work/t107_txt/bathing@{t} - *.txt')):
            g=groups(p,'bathing'); d.append(js(collections.Counter(fn(w) or '-' for ws in g.values() for w in ws),M_)); e.append(np.mean([js(collections.Counter(fn(w) or '-' for w in g[k]),MGc[k]) for k in g])); m.append(np.sqrt(np.mean((np.array([dist(g[a],g[b],fn,1500,12) for a,b in P3])-mg)**2)))
        print(f"  {t:18s} whole {np.mean(d):.3f} ({np.std(d,ddof=1):.3f}) groups {np.mean(e):.3f} ({np.std(e,ddof=1):.3f}) gap miss {np.mean(m):.4f} ({np.std(m,ddof=1):.4f})"); rows.append([cn,t,*[round(float(x),4) for x in(np.mean(d),np.std(d,ddof=1),np.mean(e),np.std(e,ddof=1),np.mean(m),np.std(m,ddof=1))]])
csv.writer(open(BASE+'T108_bound_on_T107.csv','w')).writerows(rows)
# where do the endings go wrong? share of the commonest endings, manuscript against builds
for s in S:
    c=collections.Counter(split(w)[1] or '-' for ws in MS[s].values() for w in ws); n=sum(c.values()); print('\n',s,'ending: manuscript | own | order | fitted (share %)')
    Z={a:collections.Counter(split(w)[1] or '-' for p in FILES(a,s) for ws in groups(p,s).values() for w in ws) for a in('own','order','fitted')}; tops=[k for k,_ in c.most_common(9)]
    print('   '+'  '.join(f"{k} {100*c[k]/n:.1f}|"+'|'.join(f"{100*Z[a][k]/sum(Z[a].values()):.1f}" for a in Z) for k in tops)); keep=set(Z['own']); print('   share of manuscript endings that are not on the own strip',round(sum(v for k,v in c.items() if k not in keep)/n,3),'types',len(c))
