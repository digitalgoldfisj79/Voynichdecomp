import sys,glob,csv,numpy as np
B='/home/claude/fresh_20261223/'; sys.path.insert(0,B+'scripts'); import t95_table as T, collections
D=collections.defaultdict(dict); VV={}
for p in glob.glob(B+'work/t100_42/*/r?/metrics.csv'):
    for x,r in T.rd(p).items(): k=x.split(' - ')[0]; s,t=k.split('@'); D[t].setdefault(s,[]).append(float(np.linalg.norm(T.v(r)/T.sd-T.M[s]))); VV.setdefault((t,s),[]).append(T.v(r)/T.sd)
S=['herbalA','pharma','herbalB','bathing','stars']; A={'t1own_t2own':'own endings, own fronts','t1lang_t2own':'shared endings, own fronts','t1own_t2lang':'own endings, shared fronts','t1lang_t2lang':'both shared (language)','t1book_t2book':'both shared (whole book)'}
m=lambda t,s:np.mean(D[t][s]); e=lambda t,s:np.std(D[t][s],ddof=1); R=[['tables','section','42 measures','SD','further than own/own by','combined SD','ratio','nearer Naibbe']]
for t,n in A.items():
    o=[]; w=0
    for s in S:
        d=m(t,s)-m('t1own_t2own',s); c=np.hypot(e(t,s),e('t1own_t2own',s)); w+=d>2*c; nb=min(np.mean(T.D[q][s]) for q in('T90 his','T90 refit')); R.append([n,s]+[round(float(v),3) for v in(m(t,s),e(t,s),d,c,d/c,nb)]); o.append(f"{s} {m(t,s):.2f} ({e(t,s):.2f}) {'' if t=='t1own_t2own' else f'{d/c:+.1f} SD'}")
    print(f"{n:28s} mean {np.mean([m(t,s) for s in S]):.2f} | "+' | '.join(o)+f" | worse by 2 SD in {w}")
print('nearer Naibbe',{s:round(min(np.mean(T.D[q][s]) for q in('T90 his','T90 refit')),2) for s in S}, {k:len(v) for k,v in D['t1own_t2own'].items()}); csv.writer(open(B+'T100_tables.csv','w')).writerows(R)
