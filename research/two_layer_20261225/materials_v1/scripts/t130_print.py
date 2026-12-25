"""T130: the tables exactly as printed, one file a section (half 0: the tables that write the half-0 folios, counted on half 1). A block the counts did not fill is printed as a copy of the 'anywhere else' block (then 'after y'), as the scoring loader reads it; such blocks are flagged."""
import json
W='/home/claude/fresh_20261223/work/'; SEC=['herbalA','herbalB','astro','text','zodiac','baths','rosettes','pharma','stars']
for s in SEC:
    d=json.load(open(W+f't122_{s}_R4.json')); h=d['halves'][0]; fr={}; ft={}; copied=[]
    for r in ('para','line','y','other'):
        ft[r]=h['ft'].get(r) or h['ft']['other']
        if r not in h['ft']: copied.append(f'fillers {r}')
        for k in 'aeoy':
            x=h['fronts'].get(f'{r}|{k}') or h['fronts'].get(f'other|{k}') or h['fronts'].get(f'y|{k}')
            if f'{r}|{k}' not in h['fronts']: copied.append(f'fronts {r}|{k}')
            fr[f'{r}|{k}']=['-' if c in ('','-') else c for c in x]
    P=dict(sec=s,groups=d['groups'],books=d['books'],words=d['words'],strip=h['strip'],fillers=h['fillers'],ft=ft,fronts=fr,bare=h['bare'],cells=h['cells'],copied=copied,pages=h['pages'])
    json.dump(P,open(W+f't130_print_{s}.json','w'),ensure_ascii=False)
    print(f"{s:9s} words {[len(v) for v in d['words'].values()]} strip {len(h['strip'])} entries {h['cells']} copied {copied}")
