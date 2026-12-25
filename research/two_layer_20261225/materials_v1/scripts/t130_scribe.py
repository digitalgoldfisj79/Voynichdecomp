"""T130: the scribe as printed on the Baseline v1 materials (materials_v1/RULES_PRINTED.md). Written from the printed rules and the printed tables only, not from build11.
page(T, lines, notes, throw, close) -> lines of vords.  T: fillers, ft{para,line,y,other}: 12 cells, fronts{'row|kind'}: 18 cells, bare: 6.
throw(key) -> (light, dark); close(key) -> True to leave out the space. Keys say which throw it is, so a throw the rules do not call for is never taken."""
import re
GLY=re.compile(r'ckh|cth|cph|cfh|ch|sh|.'); BT=('ch','sh','ckh','cth','cph','cfh','k','t','p','f')
def glyphs(w): return GLY.findall(w)
def first(w): g=glyphs(w); return g[0] if g else ''
def reader(w):
    """(where the ending starts, the ending or '-', what is left)"""
    g=glyphs(w); pos=0; s=0
    for x in g:
        pos+=len(x)
        if x in BT: s=pos
    m=re.search(r'[aoey]',w[s:])
    if not m: return s,'-',''
    s+=m.start(); c=re.search(r'[lrnmsyg]',w[s:]); e=s+c.end() if c else len(w)
    return s,w[s:e],w[e:]
HOUSE={'q':1,'t':1,'d':2,'o':2,'ch':3,'sh':3,'s':4,'y':4}
TURN={1:6,2:5,3:4,4:3,5:2,6:1}
import collections; FIRED=collections.Counter()   # how often each printed rule changed something (for the check only)
def page(T,lines,notes,throw,close,log=None,force=None):   # force (T131 only): told the vord the rules give, returns what the hand scribe wrote, so later vords are judged on his own page
    ft,fr,bare,fill=T['ft'],T['fronts'],T['bare'],T['fillers']
    def cell(row,kind,a,b):
        x=fr[f'{row}|{kind}'][((a-1)//2)*6+b-1]; return '' if x in ('-','') else x
    own=[]
    for i in range(3):
        a,b=throw(('own',i)); row=ft['y']; c=row[(0 if a%2 else 6)+b-1]
        own.append(c if c!='-' else next(x for x in row if x!='-'))
    ownf={}
    for k in 'aeoy':
        n=0
        while True:
            a,b=throw(('ownf',k,n)); n+=1
            if a+b!=7: break
        ownf[k]=cell('other',k,a,b)
    notes=list(notes); nx=0; out=[]
    for y,(para,n) in enumerate(lines):
        above=out[-1] if out else None; line=[]; prev=None; j=-1   # j counts the vords begun in this line, closed-up ones too (it only names the throws)   # prev: what the closing-up rule needs about the vord just written
        while len(line)<n:
            i=len(line); last=(i==n-1 and n>2)
            place='para' if (i==0 and para) else 'line' if i==0 else 'y' if line[-1].endswith('y') else 'other'
            j+=1; f0=FIRED.copy(); a,b=throw(('what',y,j)); note=False
            if a>=5 and not last and nx<len(notes): e=notes[nx]; nx+=1; note=True
            else:
                if a>=5: a=4 if a==5 else 3
                if place=='para' and a==1: a=3
                if place=='para' and a==2: a=4
                e=None
                if a==1: e=own[(b-1)//2]; FIRED['1: own filler']+=1
                elif a==2:
                    if above:
                        u=reader(above[min(i,len(above)-1)])[1]
                        if u in fill: e=u; FIRED['2: ending from the line above']+=1
                    a=4
                if e is None: e=ft[place][(0 if a==4 else 6)+b-1]
            A,B=throw(('second',y,j))
            if e=='-':
                line.append(bare[B-1]); prev=None; FIRED['bare vord']+=1
                if log is not None: log.append(dict(line=y,j=j,place=place,note=False,end='-',front='',w=bare[B-1],closed=False,fired=FIRED-f0))
                if force: line[-1]=force((y,j),bare[B-1],False)[0]
                continue
            if last and e.endswith('r') and B<=4: e=e[:-1]+'m'; took_m=True; FIRED['m at the line end']+=1
            else: took_m=False
            k=e[0] if e[0] in 'aey' else 'o'
            if A+B==7:
                f=cell(place,k,A,TURN[B]) if (place=='para' or i==0 or last) else ownf[k]; FIRED['7: turned' if (place=='para' or i==0 or last) else '7: own front']+=1
            else: f=cell(place,k,A,B)
            if A==B and i>0:
                p=line[-1]; s,pe,_=reader(p)
                if pe!='-' and p[:s]+e!=p: f=p[:s]; FIRED['double: same front']+=1
            def again():
                C,D=throw(('third',y,j)); return cell(place,k,C,TURN[D] if C+D==7 else D)
            if place=='line' and above:
                o=first(above[0]); done=False
                if A==1:
                    x=None
                    if o=='q': x='ch' if B%2 else 'sh'
                    elif o=='y': x='d' if B%2 else 'ok'
                    elif o in ('d','o','ch','sh'): x='qok' if B%2 else 'qot'
                    if x=='d' and e[0] in 'eo': x=None
                    if x is not None: f=x; done=True; FIRED['line start: light 1']+=1
                if not done:
                    threw=False
                    h=HOUSE.get(first(f+e))
                    if B%2==0 and h and h==HOUSE.get(o): f=again(); threw=True; FIRED['line start: same house']+=1
                    if A!=1 and not threw and first(f+e)=='q' and o not in ('d','o','ch','sh','s') and B%2==0: f=again(); FIRED['line start: q out of place']+=1
            if i>0:
                ls=line[-1][-1]
                if ls in 'rs' and k=='a' and A<=3: f=''; FIRED['after r or s: a stands bare']+=1
                else:
                    op=first(f+e)
                    if (ls in 'yln' and op=='a') or (ls in 'rs' and op in ('q','d','k','t','p','f')): f=again(); FIRED['two-line card']+=1
            w=f+e; joined=False
            if prev is not None and not prev['pair'] and not (para and i==1) and not took_m and len(glyphs(line[-1]+w))<=7:
                ok=False
                if first(w) in BT:
                    ok=(not prev['note']) and 1<=prev['n']<=4 and line[-1][-1] in 'olry'
                elif not note and len(glyphs(w))<=5 and prev['end'][-1] in 'lr':
                    _,pe,rest=reader(line[-1]+w); ok=(pe==prev['end'] and rest==w)
                if ok: joined=close((y,j)); FIRED[('closed up (a)' if first(w) in BT else 'closed up (b)')+(' yes' if joined else ' no')]+=1
            if log is not None: log.append(dict(line=y,j=j,place=place,note=note,end=e,front=f,w=w,closed=joined,fired=FIRED-f0,last=last))
            if force:
                w2,joined=force((y,j),w,joined)
                if w2!=w: w=w2; e=e if w.endswith(e) else reader(w)[1]
            if joined: line[-1]+=w; prev=dict(pair=True,note=False,n=0,end='')
            else: line.append(w); prev=dict(pair=False,note=note,n=len(glyphs(w)),end=e)
        out.append(line)
    return out,nx
def readback(T,out,words=None):
    got=[]
    for l in out:
        for j,w in enumerate(l):
            if len(l)>2 and j==len(l)-1: continue
            rest=w
            while rest:
                _,e,rest=reader(rest)
                if e!='-' and e not in T['fillers']: got.append(e)
                if e=='-': break
    return got
