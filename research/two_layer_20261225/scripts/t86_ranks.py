"""T86: rank and share of leaf, drink, take in the five Latin herbals the build uses and in the ReF German books (tags of T78)."""
import importlib.util, collections
B='/home/claude/fresh_20261223/'; s=importlib.util.spec_from_file_location('t',B+'scripts/t78_tags.py'); T=importlib.util.module_from_spec(s); s.loader.exec_module(T)
D=collections.defaultdict(collections.Counter)
for b,_,e in T.G.latin(): D['Latin '+b].update(e); D['Latin ALL FIVE'].update(e)
for k,n in T.BOOKS.items(): D['German '+n].update(x for _,g,_ in T.tag(k)[0] for x in g)
for k,c in D.items():
    N=sum(c.values()); r=[x for x,_ in c.most_common()]
    print(f'{k:36s} n={N:6d} top={r[0]:16s}{c[r[0]]/N:6.1%} | '+' | '.join(f'{x.split("/")[1]} {c[x]} {c[x]/N:.1%} rank {r.index(x)+1 if x in r else "-"}' for x in ('part/leaf','admin/drink','admin/take')))
