"""T116: the scribe. Knows only the printed tables (work/t116_print_SEC.json) and the printed rules. Written afresh from the rules, not from the engine.
page(T, lines, notes, throw, close): lines = [(first line of a paragraph?, how many vords)], notes = list of note endings in order, throw() -> (light, dark), close() -> True if he closes up."""
import re
TALLBENCH=re.compile(r'ckh|cth|cph|cfh|ch|sh|k|t|p|f'); GL=re.compile(r'ckh|cth|cph|cfh|ch|sh|.')
def glyphs(w): return GL.findall(w)
def reader(w):
    """the reader's rule: list of endings in a vord (one, or two if closed up), '-' for a bare vord"""
    m=None
    for m in TALLBENCH.finditer(w): pass
    s=m.end() if m else 0
    v=re.search(r'[aoey]',w[s:])
    if not v: return s,'-',''
    s+=v.start(); c=re.search(r'[lrnmsyg]',w[s:]); end=s+c.end() if c else len(w)
    return s,w[s:end],w[end:]
def kind(e): return e[0] if e[0] in 'aey' else 'o'
def page(T,lines,notes,throw,close,log=None,idle=None):
    ft,fr,bare,fill=T['ft'],T['fronts'],T['bare'],T['fillers']; notes=list(notes); left=[len(notes)]; notes=iter(notes); out=[]; say=(lambda **k:log.append(k)) if log is not None else (lambda **k:None)
    F=lambda row,a,b:fr[row+'|'+k_][((a-1)//2)*6+b-1]
    own=[]
    for _ in range(3):
        a,b=throw(); e=ft['y'][(0 if a%2 else 6)+b-1]; own.append(e if e!='-' else next(x for x in ft['y'] if x!='-')); say(what='own filler',a=a,b=b,got=own[-1])
    ownf={}
    for k_ in 'aeoy':
        while True:
            a,b=throw()
            if a+b!=7: break
        ownf[k_]=F('other',a,b); say(what='own front',kind=k_,a=a,b=b,got=ownf[k_])
    for para,n in lines:
        up=out[-1] if out else None; line=[]; last=None      # last = (glyphs of the vord just written if it was a filler standing alone else 0, its ending)
        while len(line)<n:
            i=len(line); endofline=(i==n-1 and n>2); row='para' if i==0 and para else 'line' if i==0 else 'y' if line[-1].endswith('y') else 'other'
            a,b=throw(); a0,b0=a,b; note=False; why=''
            if a>=5 and not endofline and left[0]: note=True; e=next(notes); left[0]-=1; why='note'
            else:
                if a>=5: a=4 if a==5 else 3
                if a<=2 and row=='para': a={1:3,2:4}[a]
                if a==1: e=own[(b-1)//2]; why='own filler'
                else:
                    e=None
                    if a==2:
                        if up:
                            u=reader(up[min(i,len(up)-1)])[1]
                            if u in fill: e=u; why='above'
                        a=4
                    if e is None: e=ft[row][(0 if a==4 else 6)+b-1]; why='table'
            A,B=throw()
            if e=='-':
                w=bare[B-1]; line.append(w); last=None; say(what='vord',line=len(out),a=a0,b=b0,A=A,B=B,row=row,why='bare',front='',end='',note=False,w=w,closed=False); continue
            k_=kind(e); how='table'
            if A+B==7:
                if row=='para': f=F(row,A,7-B); how='turned'
                else: f=ownf[k_]; how='own'
            else: f=F(row,A,B)
            if A==B and i>0:
                s,pe,_=reader(line[-1])
                if pe!='-' and line[-1][:s]+e!=line[-1]: f=line[-1][:s]; how='same'
            w=f+e; joined=False
            if line and last and len(glyphs(line[-1]+w))<=7:
                m=TALLBENCH.match(w)
                if m and 0<last[0]<=4 and line[-1][-1] in 'olry' and not(para and i==1): joined=close()
                elif not m and not note and len(glyphs(w))<=5 and last[1][-1] in 'oaelr':
                    # after an ending in o a e the engine also asks, but the reader could not cut it, so it never closes up: the printed rule says l or r only
                    c=close(); s,pe,rest=reader(line[-1]+w); joined=c and pe==last[1] and rest==w; assert not(joined and last[1][-1] in 'oae')
            say(what='vord',line=len(out),a=a0,b=b0,A=A,B=B,row=row,why=why,front=f,end=e,note=note,how=how,w=w,closed=joined)
            if joined: line[-1]+=w; last=(0,line[-1][reader(line[-1])[0]:])   # behind a closed-up pair he looks at the pair's whole tail
            else: line.append(w); last=(len(glyphs(w)) if not note else 0,e)
        if idle and last: idle()   # only for the check: the engine draws one unused number here
        out.append(line)
    return out,own,ownf
def readback(T,out):
    """every vord -> the note endings in it (fillers and bare vords say nothing)"""
    got=[]
    for l in out:
        for w in l:
            s,e,rest=reader(w)
            while True:
                if e!='-' and e not in T['fillers']: got.append(e)
                if not rest: break
                s,e,rest=reader(rest)
    return got
