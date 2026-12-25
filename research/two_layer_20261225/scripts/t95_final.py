import sys; sys.path.insert(0,'/home/claude/fresh_20261223/scripts'); import t95_table as T, numpy as np, pickle, collections, csv
B=T.B; S=['herbalA','bathing','herbalB','stars','pharma']; W={'BUILD':'medium78_h5t6_single_f1_w2_final','same rules, single words':'single78_h5t6_single_f1_w2'}
ROWS=['commonest vord','70 commonest vords','different per 1,000','different vords in all','types seen once','same vord twice running','character entropy','conditional entropy','token lengths misplaced','type lengths misplaced','long-range slope','place in line, first glyph','last glyph to next first','paragraph opens with tall sign','page drift']; out=[['section','row','manuscript','T90 ours','build','SD','same rules, single words','SD','Naibbe his','SD','Naibbe refitted','SD','winner v his','winner v refitted']]
for s in S:
    m=lambda t:np.mean(T.D[t][s]); e=lambda t:np.std(T.D[t][s],ddof=1); near=min(('T90 his','T90 refit'),key=m); ms=pickle.load(open(B+f'work/t90_ms{s}.pkl','rb')); N=pickle.load(open(B+f'work/t90n_{s}.pkl','rb')); O=pickle.load(open(B+f'work/t90_{s}.pkl','rb')); P={k:T.pk(s,t) for k,t in W.items()}
    print(f"\n{s}{' (KEPT BACK)' if s in S[2:] else ''}: old ours {m('T90 ours'):.2f} ({e('T90 ours'):.2f}) | his {m('T90 his'):.2f} ({e('T90 his'):.2f}) | refitted {m('T90 refit'):.2f} ({e('T90 refit'):.2f})")
    for k,t in W.items():
        q=[]
        for b in(near,'T90 ours'): d=m(b)-m(t); c=np.hypot(e(t),e(b)); q.append(f"v {b}: {'ahead' if d>0 else 'behind'} {abs(d):.2f}, SD {c:.2f}, ratio {abs(d)/c:.1f} {'AHEAD' if d>2*c else 'BEHIND' if d<-2*c else 'LEVEL'}")
        cnt={}
        for b,A in(('his',N['his']),('refit',N['refit'])):
            z=collections.Counter(); w_=collections.defaultdict(list)
            for r in ROWS:
                t0=0 if 'misplaced' in r else ms[r]; x=[u[r] for u in P[k]]; y=[u[r] for u in A]; gx,gy=abs(np.mean(x)-t0),abs(np.mean(y)-t0); w='LEVEL' if abs(gx-gy)<=2*np.hypot(np.std(x,ddof=1),np.std(y,ddof=1)) else 'BETTER' if gx<gy else 'WORSE'; z[w]+=1; w_[w].append(r)
            cnt[b]=(dict(z),w_['WORSE'])
        print(f"  {k}: {m(t):.2f} ({e(t):.2f}) | "+' | '.join(q)+f" | cells {max(u['cells'] for u in P[k])} read {min(u['read back'] for u in P[k]):.0%} filler {np.mean([u['filler share'] for u in P[k]]):.0%} look-ups in table 2 a vord {np.mean([u['table look-ups a vord'] for u in P[k]]):.2f}\n      rows v his {cnt['his'][0]} | v refitted {cnt['refit'][0]} worse: {cnt['refit'][1]}")
    out.append([s,'42 measures',0,round(m('T90 ours'),3)]+[round(float(f(t)),3) for t in [*W.values(),'T90 his','T90 refit'] for f in(m,e)])
    for r in ROWS:
        L=[P['BUILD'],P['same rules, single words'],N['his'],N['refit']]; out.append([s,r,0 if 'misplaced' in r else round(float(ms[r]),4),round(float(np.mean([u[r] for u in O])),4)]+[round(float(f([u[r] for u in A])),4) for A in L for f in(np.mean,lambda u:np.std(u,ddof=1))])
        if r in('commonest vord','70 commonest vords','different vords in all','types seen once','conditional entropy','same vord twice running','page drift','last glyph to next first'): print('      ',f"{r:26s}",' '.join(str(x) for x in out[-1][2:]))
csv.writer(open(B+'T95_final_table.csv','w')).writerows(out)
r=csv.writer(open(B+'T95_all_scenarios.csv','w')); r.writerow(['scenario','herbal A','SD','bathing','SD','mean of both','cells'])
for t,d in sorted(T.D.items(),key=lambda x:np.mean([np.mean(x[1].get(s,[99])) for s in S[:2]])):
    if 'herbalA' in d and 'bathing' in d and 'final' not in t: r.writerow([t]+[round(float(x),3) for s in S[:2] for x in(np.mean(d[s]),np.std(d[s],ddof=1))]+[round(float(np.mean([np.mean(d[s]) for s in S[:2]])),3),'' if t.startswith('T90') else max(u['cells'] for s in S[:2] for u in T.pk(s,t))])
