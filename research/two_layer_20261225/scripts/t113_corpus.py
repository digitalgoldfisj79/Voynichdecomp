"""T113: the paragraph text of ZL3b in our frame (doubtful spaces split), in the writer's corpus format, with the writer's own page data (hand, section, sheet)."""
import sys,json,re,pickle; sys.path.insert(0,'/home/claude/fresh_20261223/scripts')
import pandas as pd
from t52_zl3b import parse
Z=pd.read_csv('/home/claude/quimqu/voynich-scribe/df_lines_ZL3b_strokes.csv',dtype={'davis_hand':str}); P=Z[(Z.is_label==0)&(Z.locus_generic=='P')]
META={r.page_tag:(str(r.quire),str(r.sheet_id),str(r.currier_language),str(r.davis_hand),str(r.section)) for r in P.itertuples()}
OK=set('abcdefghiklmnopqrstyj'); L=[]; drop=tot=0; miss=set()
for f,p in parse().items():
    li=0
    for lo in p['loci']:
        if lo['type']!='P': continue
        ws=[];gb=[]; n=0
        for si,seg in enumerate(lo['segs']):
            new=si>0
            for w in seg:
                for x in w.split(','):
                    if not x: continue
                    n+=1; tot+=1
                    if all(c in OK for c in x): ws.append(x); gb.append(bool(new and ws)); new=False
                    else: drop+=1
        if n==0: continue
        if f not in META: miss.add(f); li+=1; continue
        q,s,la,h,sec=META[f]
        if ws: gb[0]=False; L.append(dict(page=f,quire=q,locus=f'{f}.{li}',sheet=s,lang=la,hand=h,section=sec,ps=int(lo['first']),pe=int(lo['final']),ws=ws,gb=gb,li=li))
        li+=1
json.dump(L,open('/home/claude/fresh_20261223/work/t113/corpus_split.json','w')); print(len(L),'lines',sum(len(l['ws']) for l in L),'words; dropped',drop,'of',tot,'missing pages',miss)
