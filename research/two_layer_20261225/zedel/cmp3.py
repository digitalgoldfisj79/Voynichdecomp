import json
F='/home/claude/voynichdecomp/research/two_layer_20261225/'; s=open('/tmp/zedel/js_zedel-data.js').read(); i=s.index('{',s.index('=')); d,_=json.JSONDecoder().raw_decode(s[i:]); fol=d['folios']; n=0; diff=0; cells=0
nz=lambda a:['' if x in('','-') else x for x in a]
for k,v in d['tables'].items():
    r=json.load(open(F+f'work/t122_{k}_R4.json'))
    for h,(x,q) in enumerate(zip(v['halves'],r['halves'])):
        out=[]
        for nm,a,b in (('ft',x['ft'],q['ft']),('fr',x['fr'],q['fronts'])):
            for key in sorted(set(a)|set(b)):
                if key not in b: 
                    base=b.get('other'+key[key.index('|'):] if '|' in key else 'other'); out.append((nm,key,'site only; equals "other" row' if base and nz(a[key])==nz(base) else 'site only')); continue
                if key not in a: out.append((nm,key,'frozen only')); continue
                m=sum(p!=t for p,t in zip(nz(a[key]),nz(b[key])))+abs(len(a[key])-len(b[key])); cells+=len(b[key]); diff+=m
                if m: out.append((nm,key,m))
        print(k,h,len(out),out[:4])
        mine={p for p,z in fol.items() if z[0]==k and z[1]==h}; th={p[0] for p in q['pages']}
        if mine!=th: print('   folios: site only',sorted(mine-th),'frozen only',sorted(th-mine))
        for p in q['pages']:
            if p[0] in fol and str(fol[p[0]][2])!=str(p[1]): print('   list differs',p[0],fol[p[0]],p[1])
print('cells compared',cells,'different',diff)
