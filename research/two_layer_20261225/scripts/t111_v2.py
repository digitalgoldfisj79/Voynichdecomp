src=open('/home/claude/fresh_20261223/scripts/t111_bunch.py').read().split("\nif __name__")[0]; exec(src); BASE_='/home/claude/fresh_20261223/'
CUTL={'herbal A':.5,'pharma':1,'herbal B':.6,'stars':.3333,'quire 13':.5}; L2={s:[max(8,int(n*CUTL[s])) for n in l] for s,l in LAYS.items()}
def kinds2(T):
    k=kinds(T); c=k['content words']; return {'content words':c,'padded 55%':pad_in(c),'padded 30%':pad_in(c,.3),'every word':k['every word'],'word endings':k['word endings']}
if __name__=='__main__':
    late=[r[2] for r in sc if str(r[4]).startswith('15,2')]; late=[k for k in late if len(S[k])>2500 and k not in OK]; print('fresh books 1450-1500:',len(late)); D={}
    old={k:S[k] for k in OK if len(S[k])>2500}; 
    for k in('GART 1487 full','Breslau','Ortolf','Admont'): old[k]=[(l,{'noun':'NA','verb':'VVFIN','adj':'ADJA'}.get(p,'KON'),a) for l,p,a in Y[k]]
    for grp,B_ in(('dev',old),('fresh',{k:S[k] for k in late if k not in('F205',)})):
        for k,T in B_.items():
            for u,v in kinds2(T).items():
                for s,l in L2.items():
                    p=pages(v,l)
                    if p: D[grp,u,s,k]=ratio(bunch(p))
    LINE={}
    for s in L2:
        g=lambda grp,u:[x for (a,b,t,_),x in D.items() if a==grp and b==u and t==s and x==x]; L=(np.median(g('dev','content words'))+np.median(g('dev','padded 55%')))/2; a=np.mean([x>=L for x in g('fresh','content words')]); b=np.mean([x<L for x in g('fresh','padded 55%')]); c=g('fresh','content words'); LINE[s]=(float(L),bool(a>=.8 and b>=.8),float(np.quantile(c,.05)))
        print(f"{s:9s} line {L:.2f} | FRESH books right: content {a:.0%} (n {len(c)}, median {np.median(c):.2f}, 5% point {np.quantile(c,.05):.2f}) padded 55% {b:.0%} (median {np.median(g('fresh','padded 55%')):.2f}) | under the line: padded 30% {np.mean([x<L for x in g('fresh','padded 30%')]):.0%}, small words {np.mean([x<L for x in g('fresh','every word')]):.0%}, word endings {np.mean([x<L for x in g('fresh','word endings')]):.0%} | {'JUDGED' if LINE[s][1] else 'not judged'}")
    pickle.dump(LINE,open(BASE_+'work/t111_line2.pkl','wb')); pickle.dump(D,open(BASE_+'work/t111_german2.pkl','wb'))
