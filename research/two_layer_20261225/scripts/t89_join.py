"""T89: manuscript texts with the lone s joined to the next vord."""
import collections
exec(open('/home/claude/fresh_20261223/scripts/t82_a74.py').read().split("os.makedirs(BASE + 'work/t74_txt'")[0])
allw=collections.Counter(w for pg in MSB for l in pg for w in l); os.makedirs(BASE+'work/t89_42/p0',exist_ok=True); os.makedirs(BASE+'work/t89_42/r0',exist_ok=True)
def j(l,every):
    o=[];i=0
    while i<len(l):
        if l[i]=='s' and i+1<len(l) and l[i+1]!='s' and (every or allw['s'+l[i+1]]): o.append('s'+l[i+1]); i+=2
        else: o.append(l[i]); i+=1
    return o
for n,f in (('ms_asis',lambda l:l),('ms_join_known',lambda l:j(l,0)),('ms_join_all',lambda l:j(l,1))):
    P=[[f(l) for l in pg] for pg in MSB]; ws=[w for pg in P for l in pg for w in l if OK.fullmatch(w)]; print(n,len(ws),'lone s',ws.count('s'),f"{ws.count('s')/len(ws):.2%}",'different',len(set(ws)))
    open(BASE+f'work/t89_42/p0/{n} - 00.txt','w').write('\n'.join(' '.join(w for w in l if OK.fullmatch(w)) for pg in P for l in pg)+'\n')
