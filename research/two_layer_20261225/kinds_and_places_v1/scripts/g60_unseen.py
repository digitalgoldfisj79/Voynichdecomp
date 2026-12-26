"""T144: the six unseen passages written by code in both systems, then read back by each system's own reader program (text + sheet + rules only). -> work/unseen_out.json, reader prompts"""
import json,re,random,sys; sys.path.insert(0,'/home/claude/gen2/scripts'); from g30_book import *; import g10_source as Q
P=json.load(open('/home/claude/gen2/work/unseen.json')); SHEET=dict(F167='herbalA',F120='pharma',F219='zodiac',F137='text',F010='text',F002='text')
AB={'lb':'pfund','l-b-':'pfund','hel-b-':'heller','ß':'schilling','R':'pfennig','pr':'pfennig','C':'#100'}; ROM=dict(i=1,j=1,v=5,x=10,l=50,c=100)
def roman(r):
    if not re.fullmatch('[ivxlcj]+',r) or r in('c','l','i','v'): return None
    n=0; v=[ROM[x] for x in r]
    for a,b in zip(v,v[1:]+[0]): n+=-a if a<b else a
    return n
def convert(tokens):
    """tagged words -> items, by the tags alone. Numerals and the usual abbreviations are read as a scribe would."""
    o=[]; rel=''; money=False
    for l,p,r in tokens:
        raw=re.sub(r'\{.*?\}','',r).strip('.'); 
        if p in('$_','SYM') or not raw: continue
        n=roman(raw) if (p.startswith('CARD') or p=='' or raw in('v','j','jj')) and (raw!='v' or p!='') else None
        if raw=='xiiijCij': n=1402
        if raw=='lxxxx': n=90
        if raw=='xxxiij': n=33
        if l in('zwei','drei') and p.startswith('CARD'): n={'zwei':2,'drei':3}[l]
        if raw in AB and (raw!='R' or True):
            w=AB[raw]
            if w=='#100' and o and o[-1][0]=='number': o[-1]=('number','n',o[-1][2],o[-1][3]*100); hundred=True; continue
            o.append(('measure' if w in Q.MEASURE else 'thing',w,rel,None)); rel=''; continue
        if n is not None:
            if o and o[-1][0]=='number' and o[-1][3]%100==0 and o[-1][3]>=100: o[-1]=('number','n',o[-1][2],o[-1][3]+n)
            else: o.append(('number','n',rel,n))
            rel=''; continue
        w=(l or raw).lower(); q=Q.REL.get(l) or Q.REL.get(raw.lower())
        if q and not p.startswith(('N','VV','ADJ')): rel=q if Q.RANK[q]>Q.RANK[rel] else rel; continue
        k='noun' if p in('NA','') else 'name' if p in('NE','FM') else 'verb' if p.startswith('VV') else 'adj' if p.startswith('ADJ') and p!='ADJS' else None
        if p=='FM' and raw=='Iten': continue
        if not k: continue
        k=Q.kind(w,k) if l or k!='noun' else (Q.kind(w,'noun') if w in Q.BODY|Q.TROUBLE|Q.TIME|Q.MEASURE else 'name')
        if k is None: continue
        o.append((k,w,rel,None)); rel=''
    return o
def line_up(v,k=9): return [v[i:i+k] for i in range(0,len(v),k)]
if __name__=='__main__':
    st=sources(); sh={s:Sheet(x) for s,x in st.items()}; out=[]; g={}; exec(open('/home/claude/fresh_20261223/scripts/t130_scribe.py').read(),g); R=random.Random(5)
    for p in P:
        s=SHEET[p['book']]; it=convert(p['tokens']); ct=C(); L=write_side(iter(it),sh[s],[True]+[False]*40,[46.]*41,ct); L=[l for l in L if l]; r=read_side(L,[True]+[False]*(len(L)-1),sh[s])
        T=json.load(open(f'/home/claude/fresh_20261223/work/t130_print_{s}.json')); wl=T.get('words'); D=json.load(open(f'/home/claude/fresh_20261223/work/t119_{s}.json')); words=D['words'][D['groups'][0]] if D['groups'][0] in D['words'] else list(D['words'].values())[0]; seq=(D['seq'].get(D['groups'][0]) or list(D['seq'].values())[0])
        out.append(dict(book=p['book'],sheet=s,items=[list(x) for x in it],kp=L,read=r,steps=dict(ct),v1words=words))
        print('\n##',p['book'],s,len(it),'items; vords',sum(map(len,L)),dict(ct)); print(' / '.join(' '.join(l) for l in L)); print('  READ:',' '.join((f'[{h}]' if h else '')+(f'<{m}>' if k=='syllable' else m) for k,h,m in r))
    json.dump(out,open('/home/claude/gen2/work/unseen_out.json','w'),ensure_ascii=False); print('\n',list(T)[:12],list(D)[:12],{k:type(v).__name__ for k,v in T.items()})
