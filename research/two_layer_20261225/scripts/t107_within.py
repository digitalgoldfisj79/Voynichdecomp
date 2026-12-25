"""bounding check: sheets of the same group should lie close, as they do in the manuscript"""
exec(open('/home/claude/fresh_20261223/scripts/t104_split.py').read().split("H,T=sec(")[0])
def w(W):
    q=parts(W,ALLP); Z={k:[x for n,v in q if n in ns for x in v] for k,ns in SH.items()}; return [dist(Z[a],Z[b],1,900,30)[0] for a,b in(('75/84','78/81'),('76/83','77/82'))]
print('within pools, within tubes: manuscript',np.mean([w(MSB) for _ in range(4)],0).round(4))
for t in('three_shared_bwl','three_own_bwl'):
    z=np.array([w(text(p)) for p in sorted(glob.glob(BASE+f'work/t107_txt/bathing@{t} - *.txt'))]); print(t,z.mean(0).round(4),'SD',z.std(0,ddof=1).round(4))
