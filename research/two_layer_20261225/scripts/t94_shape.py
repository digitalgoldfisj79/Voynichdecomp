"""T94 follow-up, descriptive, not registered: how steep are the endings of herbal A against German word lists?"""
import os,sys,pickle,collections,numpy as np
os.environ['SECN']='herbalA'; exec(open('/home/claude/fresh_20261223/scripts/t90_a74.py').read().split("os.makedirs(BASE + 'work/t74_txt'")[0])
W=[w for pg in MSB for l in pg for w in l if re.fullmatch('[a-wyz]+',w)]; c=collections.Counter('daiin' if w=='daiin' else split(w)[1] for w in W); c.pop(None,None); X=pickle.load(open(BASE+'work/t92_counts.pkl','rb')); T80=pickle.load(open(BASE+'work/t90_tables_herbalA.pkl','rb'))[5]
def show(n,c): v=np.array(sorted(c.values(),reverse=True),float); v/=v.sum(); print(f"{n:42s} kinds {len(v):5d} | top 1 {v[0]:.1%} top 5 {v[:5].sum():.0%} top 10 {v[:10].sum():.0%} top 20 {v[:20].sum():.0%} top 52 {v[:52].sum():.0%} top 104 {v[:104].sum():.0%} | top 10 as share of top 104 {v[:10].sum()/v[:104].sum():.0%}")
show('herbal A endings (daiin on its own)',c); show('my old merged concepts',T80)
for k in('GART 1487 full','Herbal 1511','Breslau','Admont'):
    o=[z for z in X[k] if z[1]!='latin' and not z[0].startswith('~')]; show(k+', content words',collections.Counter(z[0] for z in o if z[1] in('noun','verb','adj'))); a=collections.Counter(z[0] for z in o); show(k+', every word',a); print('     commonest',[(w,f'{n/len(o):.1%}') for w,n in a.most_common(8)],'same word twice running',f"{sum(p[0]==q[0] for p,q in zip(o,o[1:]))/len(o):.1%}",'| top 104 covers',f"{sum(n for _,n in a.most_common(104))/len(X[k]):.0%} of all words in the book")
