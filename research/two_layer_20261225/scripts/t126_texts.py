"""T126: write every text for the 42-measure script. whole books and single sections, vords in plain a-z only, one manuscript line a line."""
import json,re,os,random,collections
B='/home/claude/fresh_20261223/'; S='/home/claude/sim/test/'; O=B+'work/t126/txt/'; os.makedirs(O,exist_ok=True); OK=re.compile(r'[a-wyz]+')
SEC=['herbalA','herbalB','astro','text','zodiac','baths','rosettes','pharma','stars']; tag=[]; half=[]
for s in SEC:
    d=json.load(open(B+f'work/t119_{s}.json'))
    for h in (0,1): tag+=[s]*len(d['halves'][h]['pages']); half+=[h]*len(d['halves'][h]['pages'])
ms=json.load(open(S+'t121_ms.json'))['pages']; a=json.load(open(S+'t124_books.json')); n=json.load(open(S+'t125_books.json')); assert len(ms)==len(tag)
def put(name,P,pick):
    L=[[w for w in l if OK.fullmatch(w)] for i,p in enumerate(P) if pick(i) for l in p]; open(O+name+'.txt','w').write('\n'.join(' '.join(l) for l in L if l)+'\n')
ARM={'ours':a['S'],'T122D':a['D'],'byplace':a['byplace'],'published':n['published'],'hisA':n['hisA'],'refit':n['refit']}
for i in range(10):
    put(f'whole@ms - {i:02d}',ms,lambda k:True)
    for s in SEC: put(f'{s}@ms - {i:02d}',ms,lambda k:tag[k]==s)
    for h in (0,1): put(f'whole@mshalf{h} - {i:02d}',ms,lambda k:half[k]==h)
for k,bk in ARM.items():
    for i,P in enumerate(bk):
        put(f'whole@{k} - {i:02d}',P,lambda k:True)
        if i<10 and k!='T122D':
            for s in SEC: put(f'{s}@{k} - {i:02d}',P,lambda k:tag[k]==s)
print(len(os.listdir(O)),'texts',{s:sum(len(l) for i,p in enumerate(ms) if tag[i]==s for l in p) for s in SEC})
