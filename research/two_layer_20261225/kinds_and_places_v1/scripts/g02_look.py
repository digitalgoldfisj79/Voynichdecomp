"""T144: what half 0 of the manuscript looks like, cut by our split: commonest fronts and endings, and how states persist. Only half 0 is read."""
import sys,json,re,collections,math,random; sys.path.insert(0,'/home/claude/fresh_20261223/scripts'); import t136_fair as F
C=collections.Counter; ms=json.load(open('/home/claude/sim/test/t121_ms.json'))['pages']; OK=re.compile('[a-wyz]+'); TALL='ckh cth cph cfh ch sh k t p f'.split()
def cut(w):
    """front, ending: the ending starts at the first a e o y after the last bench or tall sign"""
    e=0
    for m in re.finditer('c[ktpf]h|[cs]h|[ktpf]',w): e=m.end()
    m=re.search('[aeoy]',w[e:])
    return (w,'') if not m else (w[:e+m.start()],w[e+m.start():])
if __name__=='__main__':
    P=[(F.SIDES[i],ms[i]) for i in range(len(ms)) if F.SIDES[i]['half']==0]; A=('Herbal A','Pharmaceutical')
    for nm,f in(('language A',lambda s:s in A),('language B',lambda s:s in('Herbal B','Baths','Stars','Rosettes')),('rest',lambda s:s in('Astronomy','Zodiac','Text and marginalia'))):
        L=[[w for w in l if OK.fullmatch(w)] for s,p in P if f(s['section']) for l in p]; W=[cut(w) for l in L for w in l]; n=len(W); fr=C(a for a,_ in W); en=C(b for _,b in W)
        print(nm,n,'| fronts',len(fr),' '.join(f'{a or "-"}:{1000*v/n:.0f}' for a,v in fr.most_common(26))); print('   endings',len(en),' '.join(f'{a or "-"}:{1000*v/n:.0f}' for a,v in en.most_common(30)))
        R=random.Random(1); 
        def per(g,lag=1):
            a=sum(g(l[i])==g(l[i-lag]) for l in L for i in range(lag,len(l))); b=0
            for _ in range(5):
                for l in L: q=R.sample(l,len(l)); b+=sum(g(q[i])==g(q[i-lag]) for i in range(lag,len(q)))/5
            u=C(g(w) for l in L for w in l); N=sum(u.values()); return a/b, b/sum(len(l)-lag for l in L if len(l)>lag)/sum((v/N)**2 for v in u.values())
        for q,g in(('front',lambda w:cut(w)[0]),('ending',lambda w:cut(w)[1]),('whole',lambda w:w)): print('   same',q,'next door over shuffled line %.2f, line over section %.2f'%per(g))
        J=C(W); H=lambda c:-sum(v/n*math.log2(v/n) for v in c.values()); mi=H(fr)+H(en)-H(J); b=[x for _,x in W]; R.shuffle(b); m0=H(fr)+H(en)-H(C(zip([a for a,_ in W],b))); print('   tie of front and ending, bits less shuffled %.2f'%(mi-m0),'| H front %.2f H ending %.2f H whole %.2f'%(H(fr),H(en),H(J)))
