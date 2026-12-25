import sys,os,csv; A_=list(sys.argv); sec=A_[1]; os.environ['SECN']=sec
src=open('/home/claude/fresh_20261223/scripts/t112_gen10.py').read().split("\nif __name__")[0].replace("ARGV=list(sys.argv)","ARGV=['x','%s','x']"%sec); exec(src)
o=parse(open(BASE+'work/t112_winner4.txt').read().split()); res,strip,ft,bt,oj,cj,cells=tables(0,o); R=[]
c=collections.Counter(); bs=BOOK[0]; q={b:[l for l,p,_ in T9[b] if p in('noun','verb','adj')] for b in bs}; [c.update({w:x/len(q[b])/len(bs) for w,x in cnt(q[b]).items()}) for b in bs]; words=[w for w,_ in c.most_common(o['n'])]
for i,e in enumerate(strip): R.append([sec,'strip (note -> ending)',words[i] if i<len(words) else '','',e])
for e in res: R.append([sec,'filler endings, known by heart','','',e])
nm={'para':'first vord of a paragraph','line':'first vord of a line','y':'after a vord in y','other':'after anything else'}
for r,l in ft.items():
    for i,e in enumerate(l): R.append([sec,'filler table',nm[r],f"light die {'4' if i<6 else '3'}, dark {i%6+1}",'(bare vord)' if e=='-' else e])
kn={'e':'ending starts with e','a':'ending starts with a','o':'ending starts with o or y'}
for (r,k),d in sorted(bt.items()):
    if r=='any': continue
    for t,f in sorted(d.items()): R.append([sec,'fronts table',nm[r]+'; '+kn[k],f"light die {2*(t//6)+1}-{2*(t//6)+2}, dark {t%6+1}",f or '(no front)'])
for i,f in enumerate(cj): R.append([sec,'bare vords','',f'dark die {i+1}',f])
csv.writer(sys.stdout).writerows(R); print(sec,len(R),file=sys.stderr)
