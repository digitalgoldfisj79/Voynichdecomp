import os,sys,pickle,collections; reg=sys.argv[1]; sys.path.insert(0,os.getcwd()); os.environ['SCRIBE_TRAIN']=reg; os.environ['SCRIBE_CORPUS']='/home/claude/fresh_20261223/work/t113/corpus_split.json'
import scribe as S
lay=[l for l in S.L_ALL if S.folio_num(l['page'])%2==(0 if reg=='odd' else 1)]
def size(t): return sum(len(c) for c in t.values())
if reg=='odd':
    for k in sorted(S.TAB_HS,key=str): 
        raw=collections.Counter()
        print('hand, section',k,'entries: words',size(S.TAB_HS[k]),'of them seen at least once in that hand and section',sum(1 for c in S.TAB_HS[k].values() for v in c.values() if v>=1),'line ends',size(S.TAB_END_HS.get(k,{})))
    print('other tables: prefix',size(S.PREF)+size(S.PREF_BACK),'glyph swaps',size(S.subby),'put in',len(S.ins),'left out',len(S.dele),'repeat families',len(S.FAMREP),'length weights',sum(len(v) for v in S.LEN_W.values()),'closings by hand and line length',sum(len(v) for v in S.CL_HAND_NW.values()))
def cut(t,n):
    r=sorted(((v,str(c),x,c) for c,q in t.items() for x,v in q.items()),reverse=True)[:n]; o=collections.defaultdict(collections.Counter)
    for v,_,x,c in r: o[c][x]=v
    return o
CUT={k:cut(t,340) for k,t in S.TAB_HS.items()}; CUTH={k:cut(t,340) for k,t in S.TAB_H.items()}
class Small(S.Escriba):
    def table(self,lang,hand=None,sec=None): return CUT.get((hand,sec)) or CUTH.get(hand) or cut(S.TAB['*'],340)
    def next_glyph(self,tab,ctx,g,style):
        # a context that is not among the 340: fall back on what follows the last glyph, whatever stood before (still inside the 340)
        c=tab.get(ctx)
        if not c:
            c=collections.Counter()
            for (a,b),q in tab.items():
                if b==ctx[1] and (b!='_' or a.startswith('<')): c.update(q)
            if not c: return '$'
            tab={ctx:c}
        keep=S.BACK; S.BACK={}
        try: return super().next_glyph(tab,ctx,g,style)
        finally: S.BACK=keep
V={'nocopy':(S.Escriba,dict(use_copy=False)),'cut':(Small,dict(use_end_table=False)),'cutnocopy':(Small,dict(use_end_table=False,use_copy=False))}
for n,(K,kw) in V.items():
    for s in range(1,6): G=K(**kw).write(seed=s,layout=lay); pickle.dump([(l['page'],l['li'],g['ws']) for l,g in zip(lay,G)],open(f'/home/claude/fresh_20261223/work/t113/w_{n}{reg}_{s}.pkl','wb'))
