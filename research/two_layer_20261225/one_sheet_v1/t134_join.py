"""T134: choose the sheet for Astronomy and Zodiac, then write per-section files in the baseline's format with the shared tables put in: work/t134_ONE_SEC.json, work/t134_TWO_SEC.json"""
import json,os; os.environ['SECN']='stars'; NEWLISTS=True; PF_ROW='other'; exec(open('/home/claude/fresh_20261223/scripts/t116_lib.py').read())
WK='/home/claude/fresh_20261223/work/'; NINE=['herbalA','herbalB','astro','text','zodiac','baths','rosettes','pharma','stars']
DAT={s:json.load(open(WK+f't122_{s}_R4.json')) for s in NINE}
def words(s,k): return [w for p in DAT[s]['halves'][k]['pages'] for t in p[3] for w in t.split(' ') if WOK.fullmatch(w)]
LG={'A':['herbalA','text','pharma'],'B':['herbalB','baths','rosettes','stars']}; WHICH={s:g for g in LG for s in LG[g]}
for s in ('astro','zodiac'):
    dist={}
    for g in LG:
        t=0
        for k in (0,1):
            x=words(s,k); y=[w for q in LG[g] for w in words(q,k)]
            for part in (0,1): t+=JS(cnt(sp(w)[part] for w in x),cnt(sp(w)[part] for w in y))
        dist[g]=round(t/4,4)
    WHICH[s]=min(dist,key=dist.get); print(s,'distance from A and B',dist,'->',WHICH[s])
TB={t:json.load(open(WK+f't134_{t}.json'))['halves'] for t in ('ONE','A','B')}
for name in ('ONE','TWO'):
    for s in NINE:
        d=json.loads(json.dumps(DAT[s])); src=TB['ONE'] if name=='ONE' else TB[WHICH[s]]
        for k in (0,1): d['halves'][k].update({q:src[k][q] for q in ('fillers','strip','ft','bare','fronts','cells')})
        json.dump(d,open(WK+f't134_{name}_{s}.json','w'))
print('written')
