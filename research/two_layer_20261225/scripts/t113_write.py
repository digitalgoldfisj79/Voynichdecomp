"""run inside a copy of the writer: python3 t113_write.py REGIME SEEDS ; REGIME whole|odd|even = what it learnt from. Writes the folios it did not learn from (odd/even) or all."""
import os,sys,pickle,time; reg=sys.argv[1]; sys.path.insert(0,os.getcwd())
if reg!='whole': os.environ['SCRIBE_TRAIN']=reg
os.environ['SCRIBE_CORPUS']='/home/claude/fresh_20261223/work/t113/corpus_split.json'
from scribe import Escriba,L_ALL,L_REAL,folio_num,LEN_W,TAB_HS,TAB_H,TAB,TAB_END,TAB_END_H,TAB_END_HS
lay=L_ALL if reg=='whole' else [l for l in L_ALL if folio_num(l['page'])%2==(0 if reg=='odd' else 1)]
print(reg,'learnt from',len(L_REAL),'lines, writes',len(lay),'length weights',bool(LEN_W),'filled table cells: by hand and section',sum(len(c) for t in TAB_HS.values() for c in t.values()),'plain',sum(len(c) for c in TAB['*'].values()))
for s in range(1,int(sys.argv[2])+1):
    t=time.time(); G=Escriba().write(seed=s,layout=lay); pickle.dump([(l['page'],l['li'],g['ws']) for l,g in zip(lay,G)],open(f'/home/claude/fresh_20261223/work/t113/w_{reg}_{s}.pkl','wb'))
print('last text took',round(time.time()-t,1),'s')
