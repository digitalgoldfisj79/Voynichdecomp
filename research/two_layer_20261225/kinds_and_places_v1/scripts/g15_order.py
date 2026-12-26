"""T144: the only things taken from the manuscript: the ORDER of the thirty places after tall signs, after benches and after d, counted on half 0. -> work/orders.json"""
import json,sys,collections; sys.path.insert(0,'/home/claude/gen2/scripts'); from g12_dev import MS,H,F; from g02_look import cut
CORES='y dy ol or o ody ar al ain aiin'.split(); PL=[e+c for c in CORES for e in('','e','ee')]; C=collections.Counter; out={}
for nm,secs in(('all',None),('A',('Herbal A','Pharmaceutical')),('B',('Herbal B','Baths','Stars','Rosettes'))):
    c=dict(tall=C(),bench=C(),d=C())
    for i in H[0]:
        if secs and F.SIDES[i]['section'] not in secs: continue
        w=1
        for l in MS[i]:
            for v in l:
                f,e=cut(v)
                if e in PL: 
                    if f.endswith(('k','t','kch','tch')): c['tall'][e]+=w
                    elif f.endswith(('ch','sh')) : c['bench'][e]+=w
                    elif f=='d' : c['d'][e]+=w
    out[nm]={k:[x for x,_ in sorted(((p,v[p]) for p in (PL if k!='d' else CORES)),key=lambda t:-t[1])] for k,v in c.items()}
json.dump(out,open('/home/claude/gen2/work/orders.json','w'),indent=0)
for a in out:
    for k in out[a]: print(a,k,' '.join(out[a][k]))
