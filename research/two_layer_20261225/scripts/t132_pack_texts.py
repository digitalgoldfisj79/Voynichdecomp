"""T132: write the texts of the review pack from the frozen books: one manuscript line a line, side by side in layout.tsv."""
import json,re,collections
B='/home/claude/fresh_20261223/'; S='/home/claude/sim/test/'; O=B+'review_v1/pack1/'
import os
SEC=[('herbalA','Herbal A'),('herbalB','Herbal B'),('astro','Astronomy'),('text','Text and marginalia'),('zodiac','Zodiac'),('baths','Baths'),('rosettes','Rosettes'),('pharma','Pharmaceutical'),('stars','Stars')]
ms=json.load(open(S+'t121_ms.json')); a=json.load(open(S+'t124_books.json')); n=json.load(open(S+'t125_books.json'))
side=[]; k=0; rows=['row\tside\tfolio\tsection\ttable_half\tline\tparagraph_start\tvords']; r=0
for s,nm in SEC:
    for h,H in enumerate(json.load(open(B+f'work/t119_{s}.json'))['halves']):
        for f,g,ls,*_ in H['pages']:
            assert ms['lay'][k]==[[int(bool(p)),m] for p,m in ls] or [list(map(int,x)) for x in ms['lay'][k]]==[[int(bool(p)),m] for p,m in ls],(s,f)
            for y,(p,m) in enumerate(ls): r+=1; rows.append(f'{r}\t{k+1}\t{f}\t{nm}\t{h}\t{y+1}\t{int(bool(p))}\t{m}')
            k+=1
open(O+'texts/layout.tsv','w').write('\n'.join(rows)+'\n'); print(k,'sides',r,'lines')
def put(name,P):
    L=[' '.join(l) for p in P for l in p]; assert len(L)==r,(name,len(L)); open(O+'texts/'+name,'w').write('\n'.join(L)+'\n'); return sum(len(l) for p in P for l in p)
print('manuscript',put('manuscript.txt',ms['pages']))
for d,P in {'build':a['S'],'dealt_by_place':a['byplace'],'naibbe_published':n['published'],'naibbe_A_recipe':n['hisA'],'naibbe_refitted':n['refit']}.items():
    os.makedirs(O+'texts/'+d,exist_ok=True); print(d,len(P),{put(f'{d}/{i:02d}.txt',p) for i,p in enumerate(P)})
