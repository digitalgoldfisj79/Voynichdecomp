"""T131: replay a hand-written trial. Reads the scribe's own throws, says what the printed rules give at each vord, and flags the vords that differ and the rule in play.
A vord is always judged on the page the scribe actually wrote, so one slip does not spoil the vords after it.
Trial file:   section herbalA / layout P9 11 12  (P = starts a paragraph) / notes oiin ain eor ... / fillers al ey al / fronts tch ok ch ok  (a e o y; - for none)
then a row a vord:   line | throw 1 | throw 2 | again | space | written      (44 = light 4 dark 4; + before a vord closed up onto the one before)
Run: python3 -I t131_trial_check.py trial.txt      Test of the checker itself: --test"""
import sys,json,random,collections
B='/home/claude/fresh_20261223/'; sys.path.insert(0,B+'scripts'); import t130_scribe as S
RULE={'1: own filler':'own filler','2: ending from the line above':'ending from the line above','bare vord':'bare vord','m at the line end':'r to m at the line end','7: turned':'7, turn the dark die','7: own front':"7, the page's own front",'double: same front':'double, same front','line start: light 1':'first of line, light die 1','line start: same house':'first of line, same house','line start: q out of place':'first of line, q out of place','after r or s: a stands bare':'after r or s, a stands bare','two-line card':'two-line card'}
def table(s): return json.load(open(B+f'work/t130_print_{s}.json'))
def dice_for(T,own,ownf):
    """dice that give the fillers and fronts he wrote down; anything the tables cannot give is reported"""
    th={}; bad=[]; row=T['ft']['y']; sub=next(x for x in row if x!='-')
    for i,x in enumerate(own):
        h=[(a,b) for a in (1,2) for b in range(1,7) if (row[(0 if a%2 else 6)+b-1] if row[(0 if a%2 else 6)+b-1]!='-' else sub)==x]
        if not h: bad.append(f'own filler {i+1}: {x} is not in the row "after a vord in y"'); h=[(1,1)]
        th[('own',i)]=h[0]
    for k,x in zip('aeoy',ownf):
        c=T['fronts'][f'other|{k}']; h=[(a,b) for a in range(1,7) for b in range(1,7) if a+b!=7 and c[((a-1)//2)*6+b-1]==x]
        if not h: bad.append(f'own front {k}: {x} is not in the row "anywhere else"'); h=[next((a,b) for a in range(1,7) for b in range(1,7) if a+b!=7)]
        th[('ownf',k,0)]=h[0]
    return th,bad
def check(T,layout,notes,own,ownf,rows):
    """rows: dict(line, t1, t2, again, space, written, closed) -> per row the rules' vord and the reasons for a flag"""
    th,bad=dice_for(T,own,ownf); at={}; n=collections.Counter(); why=collections.defaultdict(list); asked=set(); given={}
    for r in rows: at[(r['line'],n[r['line']])]=r; n[r['line']]+=1
    class Short(Exception): pass
    def row(y,j):
        if (y,j) not in at: raise Short
        return at[(y,j)]
    def throw(k):
        if k[0] in ('own','ownf'): return th.get(tuple(k),(1,1))
        r=row(k[1],k[2]); f={'what':'t1','second':'t2','third':'again'}[k[0]]; asked.add((k[1],k[2],f))
        if r[f] is None: why[(k[1],k[2])].append('the rules call for another throw of the front' if f=='again' else f'no {f} logged'); return (1,2)
        return tuple(r[f])
    def close(k):
        r=row(*k); asked.add((*k,'space'))
        if r['space'] is None: why[k].append('the rules call for the space throw'); return r['closed']
        return r['space']<=4
    def force(k,w,joined):
        r=row(*k); given[k]=(w,joined)
        if r['written']!=w: why[k].append(f'the rules give {w}')
        if r['closed']!=joined: why[k].append('should be closed up' if joined else 'should not be closed up')
        return r['written'],(r['closed'] and k[1]>0)
    log=[]
    try: out,nx=S.page(T,layout,notes,throw,close,log,force); short=False
    except Short: out,nx,short=None,None,True
    L={(x['line'],x['j']):x for x in log}
    for k,r in at.items():
        if k not in given: why[k].append('beyond the number of vords the layout allows'); continue
        for f,nm in (('again','a throw again'),('space','a space throw')):
            if r[f] is not None and (*k,f) not in asked: why[k].append(f'{nm} was logged that the rules do not call for')
    res=[dict(line=k[0]+1,vord=k[1]+1,place=L.get(k,{}).get('place',''),written=('+' if r['closed'] else '')+r['written'],rules=('+' if given[k][1] else '')+given[k][0] if k in given else '',flags=why[k],in_play=[RULE[x] for x in L.get(k,{}).get('fired',{}) if x in RULE]) for k,r in at.items()]
    return res,bad,out,nx,short
# ---------- the checker's own test: clean sheets and sheets with one planted slip
def sheet(T,layout,notes,rng,slip=None):
    """a simulated scribe: returns the rows; slip = (which vord counted over the page, kind)"""
    th={}; rows=[]; cnt=[0]; did=[None]
    def throw(k): th.setdefault(tuple(k),(rng.randint(1,6),rng.randint(1,6))); return th[tuple(k)]
    def close(k): th[('space',*k)]=rng.randint(1,6); return th[('space',*k)]<=4
    def force(k,w,j):
        c=cnt[0]; cnt[0]+=1; w2,j2=w,j; drop=False
        if slip and c>=slip[0] and did[0] is None:
            s0,e,_=S.reader(w); kind=slip[1]
            if kind=='wrong front' and e!='-': w2=rng.choice([f for f in ('ch','d','ok','sh','qok') if f+w[s0:]!=w])+w[s0:]
            elif kind=='wrong ending' and e!='-': w2=w[:s0]+rng.choice([x for x in T['strip']+T['fillers'] if x!=w[s0:]])
            elif kind=='space' and k[1]>0: j2=not j
            elif kind=='forgot to throw again' and ('third',*k) in th: drop=True
            if (w2,j2)!=(w,j) or drop: did[0]=k
        r=dict(line=k[0],t1=th[('what',*k)],t2=th[('second',*k)],again=None if drop else th.get(('third',*k)),space=th.get(('space',*k)),written=w2,closed=j2); rows.append(r); return w2,j2
    S.page(T,layout,notes,throw,close,None,force)
    row=T['ft']['y']; sub=next(x for x in row if x!='-'); own=[]
    for i in range(3): a,b=th[('own',i)]; c=row[(0 if a%2 else 6)+b-1]; own.append(c if c!='-' else sub)
    ownf=[]
    for k in 'aeoy': a,b=[th[x] for x in th if x[0]=='ownf' and x[1]==k][-1]; ownf.append(T['fronts'][f'other|{k}'][((a-1)//2)*6+b-1])
    return rows,own,ownf,did[0]
def test():
    print('section   kind                    sheets  slip found  slip found and nothing else flagged')
    for s,layout in (('herbalA',[(True,9),(False,11),(False,12)]),('stars',None)):
        T=table(s); rng=random.Random(131)
        for kind in ('clean','wrong front','wrong ending','space','forgot to throw again'):
            N=hit=only=0
            for t in range(500):
                lay=layout or [(bool(p),m) for p,m in rng.choice(T['pages'])[2][:4]]; notes=[rng.choice(T['strip']) for _ in range(60)]
                rows,own,ownf,k=sheet(T,lay,notes,rng,None if kind=='clean' else (rng.randrange(0,20),kind))
                if kind!='clean' and k is None: continue
                res,bad,out,nx,short=check(T,lay,notes,own,ownf,rows); fl=[(r['line']-1,r['vord']-1) for r in res if r['flags']]; N+=1
                if kind=='clean': hit+=not fl; only+=not fl and not bad and not short
                else: hit+=k in fl; only+=fl==[k]
            print(f'{s:9s} {kind:23s} {N:6d} {hit:9d} {only:9d}   {100*only/N:.1f}%')
def pair(x): x=x.strip(); return (int(x[0]),int(x[-1])) if len(x)>=2 else None
if __name__=='__main__':
    if '--test' in sys.argv: test(); sys.exit()
    H={}; rows=[]
    for l in open(sys.argv[1]):
        l=l.strip()
        if not l or l[0]=='#': continue
        if '|' in l:
            c=[x.strip() for x in l.split('|')]; rows.append(dict(line=int(c[0])-1,t1=pair(c[1]),t2=pair(c[2]),again=pair(c[3]),space=int(c[4]) if c[4] else None,written=c[5].lstrip('+'),closed=c[5].startswith('+')))
        else: k,*v=l.split(); H[k]=v
    T=table(H['section'][0]); lay=[(x[0]=='P',int(x.lstrip('P'))) for x in H['layout']]
    res,bad,out,nx,short=check(T,lay,H['notes'],H['fillers'],H['fronts'],rows)
    for b in bad: print('BEFORE THE PAGE:',b)
    for r in res: print(f"{r['line']}.{r['vord']:<3d}{r['place']:6s}{r['written']:14s}",'ok' if not r['flags'] else 'SLIP: '+'; '.join(r['flags']),('['+', '.join(r['in_play'])+']') if r['in_play'] else '')
    n=sum(bool(r['flags']) for r in res); print(f'{n} slips in {len(res)} vords; under 1 in 20: {n*20<len(res)}'+('; the page stops before the layout is full' if short else ''))
    if out: got=S.readback(T,out); print('notes read back in order:',got==H['notes'][:nx],got)
