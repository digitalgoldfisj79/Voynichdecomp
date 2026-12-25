"""bounds after opening: how firm is 'nearest = word endings', and do our builds' WHOLE vords lean like the manuscript's?"""
src=open('/home/claude/fresh_20261223/scripts/t109_open.py').read().split("rows=[[")[0]; exec(src)
R1,R2=RF['ending from last vowel'],RF['last two']; r=random.Random(5)
E={s:[CUT['our endings'](w) for w in v] for s,v in WD.items()}
print('1. drop vords with no ending / with one or two glyphs; distance to word endings, limit 0.131')
for s,v in WD.items():
    a=[split(w)[1] for w in v if split(w)[1]]; b=[split(w)[1] or '-' for w in v if len(glyphs(w))>2]; f=lambda x:np.mean([min(tv(curve(z),R1),tv(curve(z),R2)) for z in wins(x)]) if len(x)>=1500 else min(tv(curve(x),R1),tv(curve(x),R2)); print(f'   {s:10s} all {f(E[s]):.3f} | endings only {f(a):.3f} | whole-looking only {f(b):.3f} (n {len(b)})')
print('2. each single book: is it nearer the section than the family mean? word endings, nearest five of 49')
for s in WD:
    m=np.mean([pad(curve(z)) for z in wins(E[s])],0); d=sorted((round(tv(np.mean([pad(c) for c in C[u,k]],0),m),3),k,NAME.get(k,'')[:34],str(next((x[5] for x in sc if x[2]==k),''))[:14]) for u in('ending from last vowel',) for k in {k for a,k in C if a==u}); w=sum(x[0]<=.131 for x in d); print('  ',s,'books within 0.131:',w,'of',len(d),d[:3])
print('3. order within a section shuffled (is running order doing it?)'); 
for s in WD: z=E[s][:]; r.shuffle(z); print('  ',s,round(np.mean([tv(curve(x),R1) for x in wins(z)]),3),end='')
print('\n4. whole vords of our builds against the manuscript section and against words as spelled')
for a in('own','fitted'):
    for s,n in(('herbalB','herbal B'),('stars','stars'),('bathing','quire 13')):
        m=np.mean([pad(curve(z)) for z in wins(WD[n])],0); vs=[wins(open(p).read().split())[0] for p in sorted(glob.glob(BASE_+f'work/t108_txt/{s}@{a} - *.txt'))]; x=[tv(curve(v),m) for v in vs]; y=[tv(curve(v),RF['word as spelled']) for v in vs]; print(f'   {a} {n}: from the manuscript {np.mean(x):.3f} (SD {np.std(x,ddof=1):.3f}); from words as spelled {np.mean(y):.3f}; kinds {np.mean([len(set(v)) for v in vs]):.0f} v {np.mean([len(set(z)) for z in wins(WD[n])]):.0f}')
