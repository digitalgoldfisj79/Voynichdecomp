import sys,glob,csv,pickle,collections,numpy as np
B='/home/claude/fresh_20261223/'; sys.path.insert(0,B+'scripts'); import t95_table as T
D=collections.defaultdict(dict)
for p in glob.glob(B+'work/t101_42/*/r?/metrics.csv'):
    for x,r in T.rd(p).items(): s,t=x.split(' - ')[0].split('@'); D[t].setdefault(s,[]).append(float(np.linalg.norm(T.v(r)/T.sd-T.M[s])))
S=['herbalB','stars','bathing']; m=lambda t,s:np.mean(D[t][s]); e=lambda t,s:np.std(D[t][s],ddof=1); SH=pickle.load(open(B+'work/t101_shape.pkl','rb')); R=[['arm','section','42 measures','SD','gap to own tables','ratio','endings distance (bits)','fronts distance (bits)','fit cost']]
for a in ['own_012','rank_000','rank_012','match_012','match_021','match_102','match_120','match_201','match_210','match_ownfronts_012','list_strip_012','list_ownfronts_012','list_reorder_012','list_own_012']:
    o=[]
    for s in S:
        d=m(a,s)-m('own_012',s); c=np.hypot(e(a,s),e('own_012',s)); fc=pickle.load(open(B+f'work/t101_pk/{s}@{a}.pkl','rb'))[0]['fit cost']; o.append(f"{s} {m(a,s):.2f} ({e(a,s):.2f}) {d/c:+.1f}"); R.append([a,s]+[round(float(x),3) for x in(m(a,s),e(a,s),d,d/c,SH[(a,s)][0],SH[(a,s)][2],fc)])
    print(f"{a:22s} mean {np.mean([m(a,s) for s in S]):.2f} SD {np.sqrt(sum(e(a,s)**2 for s in S))/3:.2f} | "+' | '.join(o)+f" | n {len(D[a]['stars'])}")
W=['match_021','match_102','match_120','match_201','match_210']; w=[np.mean([m(a,s) for s in S]) for a in W]; r=np.mean([m('match_012',s) for s in S]); sr=np.sqrt(sum(e('match_012',s)**2 for s in S))/3; print(f"right topics {r:.2f} (SD {sr:.2f}) v wrong {np.mean(w):.2f} (SD over the five {np.std(w,ddof=1):.2f}, {[round(x,2) for x in w]}): gap {np.mean(w)-r:+.2f}, combined SD {np.hypot(sr,np.std(w,ddof=1)):.2f}, ratio {(np.mean(w)-r)/np.hypot(sr,np.std(w,ddof=1)):.1f}")
we=[np.mean([SH[(a,s)][0] for s in S]) for a in W]; re_=np.mean([SH[('match_012',s)][0] for s in S]); print('endings only: right',round(re_,3),'wrong',[round(x,3) for x in we]); print('nearer Naibbe',{s:round(min(np.mean(T.D[q][s]) for q in('T90 his','T90 refit')),2) for s in S}); csv.writer(open(B+'T101_results_table.csv','w')).writerows(R)
