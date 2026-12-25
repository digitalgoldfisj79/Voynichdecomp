"""T116: one period German passage a section, written by the printed rules with the printed tables. Seed 1, first try. Lines as in the first real paragraph, on a folio not counted for the tables, with room for all the notes."""
import json,pickle,random,csv,sys
B='/home/claude/fresh_20261223/'; sys.path.insert(0,B+'scripts'); import t116_scribe as S
G=pickle.load(open(B+'work/t116_counts.pkl','rb'))
P={'herbalA':('GART 1487 full',28628,28666),'pharma':('Ortolf',23387,23425),'herbalB':('GART 1487 full',29474,29511),'stars':('Health 1443',6919,6958),'bathing':('Health 1443',17318,17347),'sky':('Mainau c1400',1342,1381)}
OUT={}; rows=[]
for s,(b,i,j) in P.items():
    T=json.load(open(B+f'work/t116_print_{s}.json')); W=T['words']['0']; q=G[b][i:j]; con=[(l,x,p) for l,p,x in q if p in('noun','verb','adj','name','?') and not l.startswith('Latin')]
    words=[l for l,x,p in con if l in W and p in('noun','verb','adj')]; notes=[T['strip'][W.index(l)] for l in words]; lost=[(l,x) for l,x,p in con if not(l in W and p in('noun','verb','adj'))]
    paras=[]
    for f,ls in T['written']:
        for p,l in ls:
            if p: paras.append((f,[]))
            if paras and paras[-1][0]==f: paras[-1][1].append((p,l))
    for f,ls in paras:
        rng=random.Random(1); log=[]; th=lambda:(rng.randint(1,6),rng.randint(1,6)); cl=lambda:rng.random()<2/3
        out,own,ownf=S.page(T,[(p,len(l)) for p,l in ls],notes,th,cl,log); used=[x for x in log if x['what']=='vord' and x['note']]
        if len(used)==len(notes): break
    last=max(x['line'] for x in used); out=out[:last+1]; log=[x for x in log if x['what']!='vord' or x['line']<=last]; back=S.readback(T,out); bw=[W[T['strip'].index(e)] for e in back]
    k=0
    for x in log:
        if x['what']=='vord' and x['note']: x['word']=words[k]; k+=1
    V=[x for x in log if x['what']=='vord']; OUT[s]=dict(book=b,raw=[x for _,_,x in q],lemma=[(l,p) for l,p,_ in q],words=words,notes=notes,lost=lost,folio=f,real=[l for _,l in ls][:last+1],out=out,own=own,ownf=ownf,log=log,back=bw,ok=bw==words)
    print('\n##',s,'|',b,'| folio',f,'| own',own,ownf); print(' '.join(OUT[s]['raw'])); print(' notes',list(zip(words,notes))); print(' lost',lost); print(' BUILD'); [print('   ',' '.join(l)) for l in out]; print(' REAL'); [print('   ',' '.join(l)) for l in OUT[s]['real']]; print(' reads back',bw==words,'vords',len(V),'notes',len(words),'throws',2*len(V)+sum(x['what']!='vord' for x in log),'closed',sum(x['closed'] for x in V))
    for x in log:
        if x['what']=='vord': rows.append([s,x['line']+1,x['a'],x['b'],x['A'],x['B'],x['why'],x.get('how',''),x['row'],x.get('word',''),x['front'],x['end'],x['w'],'closed up' if x['closed'] else ''])
json.dump(OUT,open(B+'work/t116_demo.json','w')); csv.writer(open(B+'T116_every_throw.csv','w')).writerows([['section','line','throw 1 light','throw 1 dark','throw 2 light','throw 2 dark','what came next','where the front came from','row','German word','front','ending','written','spacing']]+rows)
