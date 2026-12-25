import subprocess,sys,pickle,json
B='/home/claude/fresh_20261223/'; t=sys.argv[1]; o=pickle.load(open(B+f'work/t112_res4/bathing@{t}.pkl','rb'))['o']; o['reps']=8; o['seed']=5
S={s:subprocess.Popen(['python3',B+'scripts/t112_gen4.py',s,'serve'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) for s in('bathing','herbalA')}
V=[('as found',{})]+[(f'no {k}',{k:0}) for k in('m','fav','va','ra','jf','jo','jb','js','ffr','lastf','qy','bare')]+[('k 6',{'k':6}),('k 5',{'k':5}),('n 78',{'n':78}),('n 40',{'n':40}),('v .5',{'v':.5}),('v .75',{'v':.75}),('col K2',{'cols':'K2'}),('col K1',{'cols':'K1'}),('fronts by total',{'th':'T11'}),('fillers by total',{'fth':'T11'}),('openers by die',{'jth':'D6'}),('rows 5',{'rows':'R5'}),('rows 3',{'rows':'R3'}),('daiin whole',{'wh':1}),('small words in list',{'words':'every'}),('no fav no ffr',{'fav':0,'ffr':0}),('no fav, ffr, va, ra',{'fav':0,'ffr':0,'va':0,'ra':0})]
b=None
for nm,d in V:
    p=dict(o); p.update(d); l='abl_'+nm.replace(' ','_').replace(',','')+' '+' '.join(f'{k}={v}' for k,v in p.items())+'\n'
    for s in S: S[s].stdin.write(l); S[s].stdin.flush()
    [S[s].stdout.readline() for s in S]; r={s:pickle.load(open(B+f"work/t112_res4/{s}@{l.split()[0]}.pkl",'rb')) for s in S}; j=sum(r[s]['score'] for s in S)/2; sd=(sum(r[s]['sd']**2 for s in S)**.5)/2/8**.5; b=b or j
    print(f"{nm:24s} {j:.2f} ({j-b:+.2f}, se {sd:.2f}) q13 {r['bathing']['score']:.2f} hA {r['herbalA']['score']:.2f} cells {r['bathing']['cells']} notes {r['bathing']['note']:.0%}/{r['herbalA']['note']:.0%}",flush=True)
    if nm=='as found': [print('   ',s,[(k,round(v,1)) for k,v in sorted(r[s]['z'].items(),key=lambda x:-abs(x[1]))]) for s in S]
