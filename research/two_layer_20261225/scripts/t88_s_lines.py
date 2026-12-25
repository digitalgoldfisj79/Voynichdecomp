"""T88 check 2 (description): lone s in ZL3b, where it stands, and whether s + next vord is itself a vord."""
import collections, random, inspect
exec(open('/home/claude/fresh_20261223/scripts/t82_a74.py').read().split("os.makedirs(BASE + 'work/t74_txt'")[0])
pages=parse() if not inspect.signature(parse).parameters else parse(ZLF)
def lines(f):
    for n,lo in enumerate(pages[f]['loci']):
        if lo['type']!='P': continue
        L=[]
        for s in lo['segs']:
            for w in s:
                p=[x for x in w.split(',') if x]
                for i,x in enumerate(p): L.append((x,i>0,i<len(p)-1))
        if L: yield n+1,L
A=[f for f,_ in ALLP]; allw=collections.Counter(x for f in pages for _,L in lines(f) for x,_,_ in L); Aw=collections.Counter(x for f in A for _,L in lines(f) for x,_,_ in L)
print('all paragraph vords',sum(allw.values()),'| lone single glyphs, all pages',{g:allw[g] for g in 'soyrldmnkt' if allw[g]},'| herbal A',{g:Aw[g] for g in 'soyrldmnkt' if Aw[g]})
ex=[];J=collections.Counter();fol=collections.Counter()
for f in A:
    for n,L in lines(f):
        for i,(x,a,b) in enumerate(L):
            if x!='s': continue
            fol[f]+=1; k='doubtful' if a or b else 'clear'
            if i+1<len(L): J[(k,'s+next is a vord' if allw['s'+L[i+1][0]]>=1 else 'not', )]+=1; J[(k,'s+next seen 5+' if allw['s'+L[i+1][0]]>=5 else 'under 5')]+=1
            if i: J[(k,'previous+s is a vord' if allw[L[i-1][0]+'s']>=1 else 'previous+s not')]+=1
            if k=='clear': ex.append((f,n,' '.join(('['+w+']' if j==i else w) for j,(w,_,_) in enumerate(L))))
print(dict(J)); W=[x for f in A for _,L in lines(f) for x,_,_ in L if x!='s']; N=len(W)
print('baseline: share of ordinary herbal A vords w where s+w is a vord',round(sum(allw['s'+w]>=1 for w in W)/N,3),'5+',round(sum(allw['s'+w]>=5 for w in W)/N,3))
print('pages with a lone s',len(fol),'of',len(A),fol.most_common(6)); random.Random(88).shuffle(ex); [print(*e) for e in ex[:14]]
