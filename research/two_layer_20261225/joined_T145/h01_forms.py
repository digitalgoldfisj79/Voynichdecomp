"""T145: which form of the front does each place take? half 0 only. Families: k (k ok qok yk lk olk...), t, ch, sh, bare/d"""
import sys,collections,re; sys.path.insert(0,'/home/claude/gen2/scripts'); from g12_dev import MS,H,F; from g02_look import cut
C=collections.Counter; T=collections.defaultdict(C); cl=lambda c:'y' if c=='y' else 'nlr' if c in 'nlr' else 'os' 
for i in H[0]:
    for y,l in enumerate(MS[i]):
        for j,w in enumerate(l):
            f,e=cut(w); m=re.match('(.*?)(kch|tch|ckh|cth|k|t|ch|sh)$',f)
            fam=m[2] if m else 'none'; op=m[1] if m else f
            pl=('para' if F.SIDES[i]['para'][y] else 'line') if j==0 else 'after '+cl(l[j-1][-1])
            T[{'kch':'k','tch':'t'}.get(fam,fam),pl][op or '-']+=1; T['ALL',pl][{'none':'none'}.get(fam,fam)]+=1
for fam in('k','t','ch','sh','none','ALL'):
    for pl in('line','after y','after nlr','after os'):
        c=T[fam,pl]; n=sum(c.values()); print(f'{fam:5s}{pl:10s}{n:5d}',' '.join(f'{a}:{100*v/n:.0f}' for a,v in c.most_common(9)))
