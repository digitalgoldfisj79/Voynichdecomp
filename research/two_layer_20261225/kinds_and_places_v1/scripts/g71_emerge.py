"""T144: rules switched off one by one (5 books each) -> what each rule makes; line lengths against the manuscript's. Writes work/emerge.json for the 25 checks"""
import sys,json,csv,numpy as np; sys.path.insert(0,'/home/claude/gen2/scripts'); from g30_book import *; import g12_dev as V
st=sources(); sh={s:Sheet(v) for s,v in st.items()}; A={'all rules':(),'no head line':('head',),'no m':('m',),'no line rules at all':('head','m'),'no said-already':('again',),'nothing written together':('join',),'no hooks':('hooks',),'bare: none of these':('head','m','again','join','hooks')}
B={k:[book(st,sh,3000+i,frozenset(o))[0] for i in range(5)] for k,o in A.items()}; json.dump(B,open('/home/claude/gen2/work/emerge.json','w'))
G=lambda w:GL.findall(w)
def mi(p):
    n_=len(p); a=C(x for x,_ in p); b=C(y for _,y in p); j=C(p); return sum(v/n_*np.log2(v*n_/(a[x]*b[y])) for (x,y),v in j.items())-(len(a)-1)*(len(b)-1)/(2*n_*np.log(2))
def line(b,cols=False):
    L=[(l,F.SIDES[i]['para'][y],i) for i,p in enumerate(V.cl(b)) for y,l in enumerate(p) if l]; nn=[len(l) for l,_,_ in L]; M=[l for l,_,_ in L if len(l)>3]; W=[w for l in M for w in l[1:-1]]
    pl=[('f' if j==0 else 'l' if j==len(l)-1 else 'i',w) for l in M for j,w in enumerate(l)]; ln=lambda w:len(G(w)); mid=np.mean([ln(w) for w in W])
    return [np.mean(nn),np.std(nn),mi([(a,G(w)[0]) for a,w in pl]),mi([(a,G(w)[-1]) for a,w in pl]),np.mean([ln(l[0]) for l in M])-mid,np.mean([ln(l[1]) for l in M])-mid,np.mean([ln(l[-1]) for l in M])-mid,100*np.mean([l[-1][-1]=='m' for l in M]),100*np.mean([G(l[0])[0] in('k','t','p','f') for l,p,_ in L if p])]
N=['vords a line','SD of vords a line','opening sign by place, bits','closing sign by place, bits','first vord longer than the middle, glyphs','second vord','last vord','lines closing in m, %','paragraph opens k t p f, %']; ms=line(V.MS); T=[['measure','manuscript']+list(A)]; X={k:np.array([line(b) for b in v]) for k,v in B.items()}
for j,q in enumerate(N): T.append([q,round(ms[j],3)]+[round(X[k][:,j].mean(),3) for k in A])
for r in T: print(*r,sep=' | ')
own=[len(l) for p in V.cl(V.MS) for l in p]; g_=[len(l) for p in V.cl(B['all rules'][0]) for l in p]; print('vords on the same line, ours against the manuscript: correlation %.2f'%np.corrcoef(own,g_)[0,1],'| histogram ms',np.bincount(np.minimum(own,16)).tolist(),'ours',np.bincount(np.minimum(g_,16)).tolist())
csv.writer(open('/home/claude/gen2/out/T144_rules_off_lines.csv','w')).writerows(T)
