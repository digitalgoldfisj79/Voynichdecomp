import os,sys; NAME_=sys.argv[1]; os.environ['SECN']=NAME_
src=open('/home/claude/fresh_20261223/scripts/t96_inner.py').read().split("KEYS=['next'")[0]; exec(src)
o=[[[('?' if j in(0,len(l)-1) else l[j][0]) for j in range(len(l))] for _,l in pg] for pg in pages(MSB)]; pickle.dump(o,open(BASE+f'work/t102_ms_{NAME_}.pkl','wb')); f=collections.Counter(e for p in o for l in p for e in l if e!='?'); print(NAME_,'folio sides',len(o),'inner vords',sum(f.values()),'neighbour pairs',sum(a!='?' and b!='?' for p in o for l in p for a,b in zip(l,l[1:])),f.most_common(8))
