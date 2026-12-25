"""T110 phase 2: fronts, endings, tie and wholes of the vords against shortened German"""
import io,contextlib,csv,glob,os
src=open('/home/claude/fresh_20261223/scripts/t110_phase1.py').read().split("\nif __name__")[0]; exec(src); RF=pickle.load(open(B+'work/t110_frozen.pkl','rb')); BASE_=B; WD=pickle.load(open(B+'work/t109_words.pkl','rb')); G=dict(stream=stream,win=win,OP=OP,EN=EN,random=random,tv=tv,four=four,tie=tie,mi=mi,H=H,nrg=nrg,VER=VER,N=N,B=B,pad=pad,curve=curve,S=S,V=V,D=D)
os.environ['SECN']='herbalB'
with contextlib.redirect_stdout(io.StringIO()): exec(open(BASE_+'scripts/t90_a74.py').read().split("os.makedirs(BASE + 'work/t74_txt'")[0])
globals().update(G); g_=lambda w:glyphs(w); CUTS={'our split':lambda w:(split(w)[0] or '-',split(w)[1] or '-'),'last two glyphs / rest':lambda w:(''.join(g_(w)[:-2]) or '-',''.join(g_(w)[-2:])),'last three glyphs / rest':lambda w:(''.join(g_(w)[:-3]) or '-',''.join(g_(w)[-3:])),'first two glyphs / last two':lambda w:(''.join(g_(w)[:2]),''.join(g_(w)[-2:]))}
def wn(v,k=1500): m=max(1,len(v)//k); return [v[i*k:(i+1)*k] for i in range(m)]
def meas(vs,cut): return [four([cut(w) for w in v]) for v in vs]
def judge(Z,v):
    R=RF[v]; f=np.mean([tv(z['f'],R['f']) for z in Z]); e=np.mean([tv(z['e'],R['e']) for z in Z]); t=np.mean([z['tie'] for z in Z]); w=np.mean([z['wh'] for z in Z]); return (f<=R['lf'],e<=R['le'],R['tie'][0]<=t<=R['tie'][1],R['wh'][0]<=w<=R['wh'][1]),(f,e,t,w)
if __name__=='__main__':
    rows=[['cut of the vord','section','German version','front distance','limit','ending distance','limit','tie (bits)','German range','wholes','German range','checks passed']]; SURV=collections.defaultdict(collections.Counter)
    for cn,cut in CUTS.items():
        print('\n##',cn)
        for s,v in WD.items():
            Z=meas(wn(v),cut); o=[]
            for ver in VER:
                ok,x=judge(Z,ver); R=RF[ver]; rows.append([cn,s,' | '.join(ver),round(x[0],3),round(R['lf'],3),round(x[1],3),round(R['le'],3),round(x[2],2),f"{R['tie'][0]:.2f}-{R['tie'][1]:.2f}",round(x[3]),f"{R['wh'][0]:.0f}-{R['wh'][1]:.0f}",sum(ok)]); o.append((sum(ok),ok,ver,x)); SURV[cn][ver]+=all(ok)
            t=[z['tie'] for z in Z]; w=[z['wh'] for z in Z]; b=sorted(o,key=lambda q:(-q[0],q[3][0]+q[3][1]))[:2]; print(f"  {s:9s} tie {np.mean(t):.2f} (SD {np.std(t,ddof=1) if len(t)>1 else float('nan'):.2f}) wholes {np.mean(w):.0f} | passes on each check (of 24): front {sum(q[1][0] for q in o)} ending {sum(q[1][1] for q in o)} tie {sum(q[1][2] for q in o)} wholes {sum(q[1][3] for q in o)} | best {b[0][0]}/4 {' + '.join(b[0][2])} {tuple('YN'[not k] for k in b[0][1])} f {b[0][3][0]:.2f} e {b[0][3][1]:.2f}")
        print('  versions surviving in 4+ sections:',[v for v,n in SURV[cn].items() if n>=4],'| in any:',{' + '.join(v):n for v,n in SURV[cn].items() if n})
    print('\n## our builds, own tables, our split'); 
    for s in('herbalB','stars','bathing'):
        Z=meas([wn(open(p).read().split())[0] for p in sorted(glob.glob(BASE_+f'work/t108_txt/{s}@own - *.txt'))],CUTS['our split']); print('  ',s,f"tie {np.mean([z['tie'] for z in Z]):.2f} wholes {np.mean([z['wh'] for z in Z]):.0f}",'versions passing all four:',sum(all(judge(Z,v)[0]) for v in VER))
    print('\n## halves swapped (front = word ending, ending = word opening), our split')
    for s,v in WD.items():
        Z=[dict(f=z['e'],e=z['f'],tie=z['tie'],wh=z['wh']) for z in meas(wn(v),CUTS['our split'])]; o=[(sum(judge(Z,x)[0]),judge(Z,x)[0],x) for x in VER]; print('  ',s,'best',max(o,key=lambda q:q[0]))
    csv.writer(open(BASE_+'T110_results_table.csv','w')).writerows(rows)
