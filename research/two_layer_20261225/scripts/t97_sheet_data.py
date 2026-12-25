"""T97: data for the hand-trial sheet of the T96 build (tall1), herbal A, frozen tables."""
import pickle, json, re, sys, collections
B='/home/claude/fresh_20261223/'; sys.path.insert(0,B+'scripts'); import t95_slots as SL
l1,l2,u2,fx,PL,CN=pickle.load(open(B+'work/t96_pk/tables_herbalA@tall1_medium78_f1_final.pkl','rb')); FILL='#filler'
G=dict(x.split('=') for x in '''take=nehmen, nutzen|removes=benehmen, vertreiben|boil=sieden|root=Wurzel|drink=trinken|mix=mischen|herb=Kraut|hot=heiß, warm|wine=Wein|lay on=legen|pound=stoßen, Pulver|heals=heilen, helfen|water=Wasser|person=Mensch|juice=Saft|dry=trocken|leaf=Blatt|seed=Same|degree=Grad|cold=kalt|smear=schmieren, salben|limb=Glied|moist=feucht|eat=essen|woman=Frau|bad matter=böse|body=Leib|flower=Blume|big=groß|strengthens=stärken|honey=Honig|illness=Krankheit|oil=Öl|ulcer=Geschwür|weight=Lot|white=weiß|wash=waschen|pain=Schmerz, Weh|brings on=bringen|colour=Farbe|vinegar=Essig|stomach=Magen|stone=Stein|cleanses=reinigen|belly=Bauch|eye=Auge|sugar=Zucker|poison=Gift|wound=Wunde|smell=Geruch|plaster=Pflaster|bind=binden|urine=Harn|harms=schaden|beast=Tier|stalk=Stengel|small=klein|spleen=Milz|head=Haupt|skin=Haut|fruit=Frucht|child=Kind|wood=Holz, Baum|blood=Blut|stops=stopfen|swelling=Geschwulst|draws out=ziehen|softens=weichen|womb=Mutter|flour=Mehl|mouth=Mund|black=schwarz|liver=Leber|green=grün|old=alt|red=rot|flux=Fluss|flesh=Fleisch'''.split('|')); assert set(G)==set(PL),set(G)^set(PL)
us=lambda s,y:(u2[(s,y)] or '–') if (s,y) in u2 else ''
T1=[dict(n=i+1,en=q,de=G[q],sign=fx.get(q) or l1[q],whole=q in fx,y=us(l1.get(q),True),o=us(l1.get(q),False)) for i,q in enumerate(PL)]
fil=dict(sign=l1[FILL],y=us(l1[FILL],True),o=us(l1[FILL],False)); print('usual fronts reach line',max(t['n'] for t in T1 if t['y'] or t['o']),'filler',fil)
# passages: chapters of the 1485 Gart, own words mapped by the slot list
import importlib.util; s=importlib.util.spec_from_file_location('t',B+'scripts/t78_tags.py'); T=importlib.util.module_from_spec(s); s.loader.exec_module(T)
X=pickle.load(open(B+'work/t92_counts.pkl','rb'))['Gart 1485 sample']; R=T.rows('F205'); D=T.D['F205']; pos={}
for j,x in enumerate(D['tokens']): pos.setdefault(x[0],j)
C=[]; ti=[tuple(pos[a] for a in (r.split('..')+[r])[:2]) for n,r in D['shift'] if n=='title']; print('tokens',len(R),len(X))
i=0; al=[]
for r in R:      # X drops nothing but noise, keep them aligned by spelling
    w=r[2] or r[1]
    if i<len(X) and X[i][2]==w: al.append((pos[r[0]],X[i][0],X[i][1],w)); i+=1
print('aligned',len(al))
for k,(a,b) in enumerate(ti):
    e=ti[k+1][0] if k+1<len(ti) else 10**9; seq=[SL.MED[l] for p,l,c,w in al if b<p<e and c in('noun','verb','adj') and l in SL.MED and SL.MED[l] in G]
    seq=[x for i,x in enumerate(seq) if not(x=='take' and i and seq[i-1]=='take')]
    if len(seq)>=36: C.append((len(set(seq[:36])),k,' '.join(x[1] for x in D['tokens'][a:b+1])[:70],seq[:36]))
for c in sorted(C,key=lambda c:-c[0])[:7]: print(c[0],c[1],c[2],c[3].count('take'),c[3].count('juice'),c[3])
pick=int(sys.argv[1]) if len(sys.argv)>1 else sorted(C,key=lambda c:-c[0])[0][1]; P=next(c[3] for c in C if c[1]==pick)
json.dump(dict(T1=T1,fill=fil,fronts={f'{r}|{q}':[l2[(r,q)][(t,)] for t in range(2,13)] for r,q in l2},passage=P,title=next(c[2] for c in C if c[1]==pick)),open(B+'work/t97_sheet.json','w'),ensure_ascii=False,indent=1)
