import os,sys; NAME_=sys.argv[1]; os.environ['SECN']=NAME_
src=open('/home/claude/fresh_20261223/scripts/t96_inner.py').read().split("KEYS=['next'")[0]; exec(src)
o=[[[('?' if j in(0,len(l)-1) or len(l[j])<=2 or not split(l[j])[0] or l[j]=='daiin' else en(l[j])) for j in range(len(l))] for l in pg] for pg in MSB]
pickle.dump(o,open(BASE+f'work/t102_whole_{NAME_}.pkl','wb')); f=collections.Counter(e for p in o for l in p for e in l if e!='?'); print(NAME_,'whole inner vords',sum(f.values()),'pairs',sum(a!='?' and b!='?' for p in o for l in p for a,b in zip(l,l[1:])),f.most_common(6))
