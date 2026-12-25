src=open('/home/claude/fresh_20261223/scripts/t109_open.py').read().split("rows=[[")[0]; exec(src)
for cn in('fronts','our endings'):
    print(cn); 
    for s,v in WD.items(): z=wins([CUT[cn](w) for w in v]); print('  ',s,{u:round(float(np.mean([tv(curve(x),RF[u]) for x in z])),3) for u in('first two','last two','ending from last vowel','letters','every word','content words')})
