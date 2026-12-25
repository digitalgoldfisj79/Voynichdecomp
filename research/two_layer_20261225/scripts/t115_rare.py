"""Ed's 13 Dec measure: of spellings used exactly twice in the language B prose (herbal B, stars, quire 13), the share with both uses on different lines of ONE page. Also chunk classifier for the cut writer."""
import sys,os,pickle,glob,collections,random,numpy as np,warnings; warnings.filterwarnings('ignore')
sys.argv=['x']; src=open('/home/claude/fresh_20261223/scripts/t113_battery.py').read().split("real=lines({k")[0]; exec(src)
import re; WOK=re.compile(r'[a-wyz]+'); SB=('herbalB','stars','bathing')
def share(d,secs=SB):
    pos=collections.defaultdict(list)
    for s in secs:
        for k in slot[s]:
            for w in d.get(k,[]):
                if WOK.fullmatch(w): pos[w].append(k)
    two=[p for p in pos.values() if len(p)==2 and p[0]!=p[1]]; return sum(a[0]==b[0] for a,b in two),len(two)
R={k:l['ws'] for k,l in IX.items()}; h,n=share(R); g=random.Random(3); null=[]
for _ in range(200):   # lines of equal length moved about inside the section
    d={}
    for s in SB:
        by=collections.defaultdict(list)
        for k in slot[s]: by[len(R.get(k,[]))].append(k)
        for ks in by.values():
            v=ks[:]; g.shuffle(v)
            for a,b in zip(ks,v): d[a]=R.get(b,[])
    a,b=share(d); null.append(a/b)
print(f"manuscript {h}/{n} = {h/n:.1%} | lines shuffled inside each section {np.mean(null):.1%} (SD {np.std(null):.1%})"); O={'manuscript':(h/n,0,n)}
def small(n,s):
    d={}
    for r in('odd','even'):
        for pg,li,ws in pickle.load(open(B+f'work/t113/w_{n}{r}_{s}.pkl','rb')): d[pg,li]=ws
    return d
T={k:[fromtxt(f'work/t112_txt/%s@{k}',i) for i in range(5)] for k in('G_base','G_contact','G_plain')}
for k,D in T.items(): x=[share(d) for d in D]; q=[a/b for a,b in x]; print(f'rare spellings {k:8s} {np.mean(q):.1%} (SD {np.std(q,ddof=1):.1%})')
