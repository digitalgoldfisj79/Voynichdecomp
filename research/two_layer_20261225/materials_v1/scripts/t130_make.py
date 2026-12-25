"""T130: the scribe materials for Baseline v1 as Design artboards (.dc.html) plus canvas.json, and a PDF of all pages.
Every table entry, note, passage line and throw comes from work/t130_print_SEC.json, work/t130_passages.json and work/t130_gloss.json by script; only the rules and headings are typed."""
import json,html,re,os,sys,subprocess
B='/home/claude/fresh_20261223/'; R=B+'materials_v1/canvas/'; O=R+'project/'; E=html.escape
sys.path.insert(0,B+'scripts'); import t130_scribe as S
SEC=[('herbalA','Herbal A'),('herbalB','Herbal B'),('astro','Astronomy'),('text','Text and marginalia'),('zodiac','Zodiac'),('baths','Baths'),('rosettes','Rosettes'),('pharma','Pharmaceutical'),('stars','Stars')]
NAME=dict(SEC); T={s:json.load(open(B+f'work/t130_print_{s}.json')) for s,_ in SEC}; PS=json.load(open(B+'work/t130_passages.json')); GL=json.load(open(B+'work/t130_gloss.json'))
FIX={'arm':('arm, or poor',None),'leben':('life','noun'),'göttlich':(None,'adj'),'schreiben':(None,'verb'),'mann':(None,'noun'),'darnach':(None,'adv'),'lang':(None,'adj'),'absteigen':(None,'verb')}
for w,(g,p) in FIX.items():
    if w in GL:
        if g: GL[w]['gloss']=g
        if p: GL[w]['pos']=p
def ger(w): return w[0].upper()+w[1:] if GL.get(w,{}).get('pos')=='noun' else w
def gl(w): return GL[w]['gloss']
SORT=str.maketrans('äöüßî','aousi')
GROUPNAME={'baths':{'0':'pools','1':'women','2':'water'}}
TOTAL=28
FONT='<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@400;600;700&display=swap">'
CSS='''body{margin:0;background:#fff}
a{color:#1a1a1a}a:hover{color:#444}
h2{margin:0 0 4px;font-size:17px;line-height:21px;font-weight:700}
h3{margin:0 0 2px;font-size:15px;line-height:19px;font-weight:700}
p{margin:0}
ul,ol{margin:0;padding-left:20px}li{margin-bottom:3px}
.t{border-collapse:separate;border-spacing:0;overflow:clip;width:100%}
.t th,.t td{text-align:left;vertical-align:top;border-bottom:1px solid #bdbdbd;padding:3px 5px}
.t thead th{border-bottom:2px solid #1a1a1a;font-weight:600}
.d th,.d td{padding:1px 2px;white-space:nowrap}
.v u{font-weight:700;text-decoration-thickness:2px;text-underline-offset:2px}'''
def board(title,w,h,pad,body,gap=10,fs=15):
    return f'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{E(title)}</title>
<script src="./support.js"></script>
</head>
<body>
<x-dc>
<helmet>
{FONT}
<style>
{CSS}
</style>
</helmet>
<div style="width: {w}px; height: {h}px; box-sizing: border-box; padding: {pad}; background: #ffffff; color: #1a1a1a; font-family: 'Source Sans 3', 'Helvetica Neue', Arial, sans-serif; font-size: {fs}px; line-height: {round(fs*1.32,1)}px; display: flex; flex-direction: column; gap: {gap}px">
{body}
</div>
</x-dc>
<script type="text/x-dc" data-dc-script data-props='{{"$preview":{{"width":{w},"height":{h}}}}}'>
class Component extends DCLogic {{
renderVals() {{
return {{}};
}}
}}
</script>
</body>
</html>
'''
def head(h1,n,what): return f'<div style="display: flex; justify-content: space-between; align-items: baseline; border-bottom: 2px solid #1a1a1a; padding-bottom: 4px"><h1 style="margin: 0; font-size: 24px; line-height: 29px; font-weight: 700">{h1}</h1><div style="font-size: 13px">Page {n} of {TOTAL} · {what}</div></div>'
G='#555555'; SH='#efefef'
# ---------- page 2: the rest of the rules
rules2=head('The front, the space, reading back',2,'Rules, part 2')+'''
<div><h2>Second throw: the front. Read both dice.</h2>
<p>Fronts table, this place’s row, the block for the ending’s first letter (a, e, o or y). The light die picks the third of the block (1 or 2, 3 or 4, 5 or 6), the dark die the cell. A dash means no front. Then, in this order:</p>
<ol style="margin-top: 4px">
<li><b>Last vord of a line.</b> If the ending finishes in r and the dark die shows 1 to 4, write m for that r.</li>
<li><b>The dice make 7.</b> At a paragraph’s first vord, and on the first and the last vord of any line, turn the dark die over (1 and 6, 2 and 5, 3 and 4) and read that cell. Anywhere else, take this page’s own front for that kind.</li>
<li><b>A double, from the second vord of a line on.</b> Take instead the front of the vord just written: all of it before the first ending the reader finds. Not if that writes the vord just written again, or if that vord was bare.</li>
<li><b>First vord of a line, not of a paragraph,</b> and not on the page’s first line. Look at the first vord of the line above.
<ul style="margin-top: 3px">
<li><b>Light die 1:</b> if the vord above opens with q, the front is ch (dark odd) or sh (even); with y, d (odd) or ok (even), but never d before an ending in e or o; with d, o, ch or sh, qok (odd) or qot (even). Then go to the space.</li>
<li><b>Same house:</b> otherwise, if the vord you would write opens in the same house as the vord above and the dark die is even, throw for the front again. Houses: q t · d o · ch sh · s y.</li>
<li><b>q out of place:</b> if the light die is not 1 and you have not thrown again: the vord you would write opens with q, the vord above does not open with d, o, ch, sh or s, and the dark die is even. Then throw for the front again.</li>
</ul></li>
<li><b>Second vord of a line on.</b> Look at the last letter of the vord just written.
<ul style="margin-top: 3px">
<li><b>After r or s,</b> an ending that starts with a stands bare (no front) when the light die shows 1, 2 or 3.</li>
<li><b>Otherwise, the two-line card.</b> After y, l or n the vord must not open with a. After r or s it must not open with q, d, k, t, p or f. If it does, throw for the front again.</li>
</ul></li>
<li><b>Throwing again</b> is read like the second throw: same row, same block. If those dice make 7, turn the dark die over. Nothing else is applied after it.</li>
</ol></div>
<div><h2>The space: closing up</h2>
<p>Write front and ending as one vord. Leave out the space before it, writing it onto the vord just written, only if all of these hold:</p>
<ul style="margin-top: 4px">
<li>the vord just written is in this line, was not bare, and is not already a closed-up pair;</li>
<li>this is not the second vord of a paragraph, and not a last vord that took an m;</li>
<li>the two together are seven glyphs or fewer;</li>
<li>and one of these: <b>(a)</b> this vord opens with a bench or tall sign, and the vord just written is a filler (not a note) of one to four glyphs ending in o, l, r or y; or <b>(b)</b> this vord does not open with a bench or tall sign, is a filler of five glyphs or fewer, the ending of the vord just written finishes in l or r, and reading the joined vord gives that ending first and this whole vord after it.</li>
</ul>
<p style="margin-top: 4px">If they all hold, throw the <b>light die alone</b>: 1 to 4, leave out the space; 5 or 6, keep it.</p></div>
<div><h2>Reading back</h2>
<p>In each vord find the last bench or tall sign. The ending starts at the next a, o, e or y and stops after the first l, r, n, m, s, y or g. On the word list: a note. One of the ten fillers, or no ending at all: nothing. Letters left after the ending: read them the same way. The last vord of a line is always a filler: skip it.</p></div>
<div><h2>Not on these pages</h2>
<p>Labels: the baseline writes running text only; a name list for labels is not built yet. Rules tried and dropped are listed in the baseline’s RULES_FOR_THE_SCRIBE.md.</p></div>
<div style="display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; margin-top: auto"><div style="border-bottom: 1px solid #1a1a1a; height: 30px">Section</div><div style="border-bottom: 1px solid #1a1a1a; height: 30px">Started</div><div style="border-bottom: 1px solid #1a1a1a; height: 30px">Stopped</div><div style="border-bottom: 1px solid #1a1a1a; height: 30px">Vords written</div></div>
<p style="color: #555555; font-size: 14px">Write 20 to 30 vords and note the time. The question is yours to answer: could a trained scribe keep this up for a whole page?</p>'''
# ---------- shared bits for passages
def show(w,fill,last):
    out=''; rest=w
    while True:
        s,e,r=S.reader(rest); out+=E(rest[:s])
        if e=='-': out+=E(rest[s:]); break
        out+=f'<u>{E(e)}</u>' if (not last and e not in fill) else E(e)
        if not r: break
        rest=r
    assert re.sub('<[^>]+>','',out)==w,(w,out); return out
def written(s):
    p=PS[s]; fill=T[s]['fillers']
    return '<br>'.join(' '.join(show(w,fill,len(l)>2 and k==len(l)-1) for k,w in enumerate(l)) for l in p['out'])
def passage(s):
    p=PS[s]; raw=[]; k=0; q=p['words']
    for x,(l,ps) in zip(p['raw'],p['lemma']):
        if k<len(q) and l==q[k] and ps in('noun','verb','adj'): raw.append(f'<b>{E(x)}</b>'); k+=1
        else: raw.append(E(x))
    assert k==len(q)
    seen=[]; [seen.append((w,e)) for w,e in zip(p['words'],p['notes']) if (w,e) not in seen]
    nt=', '.join(f'{E(ger(w))} <b>{E(e)}</b>' for w,e in seen); lost=', '.join(dict.fromkeys(E(x) for _,x in p['lost'])) or 'none'
    f=p['folio']; a=p['first_line']+1; b=a+len(p['layout'])-1; lay=', '.join(str(m) for _,m in p['layout'])
    where=f'line {a}' if a==b else f'lines {a} to {b}'
    gname=f' ({GROUPNAME[s][p["group"]]} word list)' if s in GROUPNAME else ''
    real='<br>'.join(E(l) for l in p['real'])
    return f'''<div style="border-top: 1px solid #1a1a1a; padding-top: 6px; display: flex; flex-direction: column; gap: 6px">
<h2 style="margin: 0; font-size: 19px; line-height: 23px">{NAME[s]}</h2>
<p><b>German:</b> {' '.join(raw)} <span style="color: {G}">({E(p['src'])})</span></p>
<p style="color: {G}">{E(p['en'])}</p>
<p><b>Notes and their endings{gname}:</b> {nt}. <b>Dropped:</b> {lost}.</p>
<div class="v" style="font-size: 15.5px; line-height: 21px"><h3>Written by the rules, on the layout of {f}, {where} ({lay} vords)</h3>{written(s)}</div>
<div style="font-size: 15.5px; line-height: 21px"><h3>Real lines, {f}, {where} (ZL3b)</h3>{real}</div>
</div>'''
PINTRO='<p style="font-size: 14px; color: #555555">Bold German words are on the section’s word list: those are the notes; the rest is dropped. In the written lines, <u style="font-weight: 700">underlined</u> endings carry a note; everything else says nothing. Each passage is written as if its paragraph began the page. The dice are the first throws that use every note within the paragraph (seed 1; Pharmaceutical seed 2). The same dice given to the frozen code write the same lines, and every note reads back.</p>'
PP=[('herbalA','herbalB'),('astro','text'),('zodiac','baths'),('rosettes','pharma'),('stars',)]
trial='''<div style="border-top: 1px solid #1a1a1a; padding-top: 6px; display: flex; flex-direction: column; gap: 10px"><h2 style="margin: 0; font-size: 19px; line-height: 23px">Your own trial</h2>
<p>Pick a section and a passage, mark its notes, and take a line layout from a real folio of that section. Throw for the page’s own fillers and fronts, then write vord by vord in the throw log (page 28). When you finish, read your lines back by the reading rule and check you get the notes in order.</p>
<div style="display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px 24px"><div style="border-bottom: 1px solid #1a1a1a; height: 34px">Section and folio layout</div><div style="border-bottom: 1px solid #1a1a1a; height: 34px">Passage</div><div style="border-bottom: 1px solid #1a1a1a; height: 34px">Started</div><div style="border-bottom: 1px solid #1a1a1a; height: 34px">Stopped</div><div style="border-bottom: 1px solid #1a1a1a; height: 34px">Vords written</div><div style="border-bottom: 1px solid #1a1a1a; height: 34px">Notes read back in order (yes or no)</div></div>
<p style="color: #555555">Where the rules left you unsure what to do, note the line and vord. Those places are where the printed rules need work.</p></div>'''
# ---------- the worked example (Herbal A passage)
def example():
    s='herbalA'; p=PS[s]; Tb=T[s]; th={tuple(k):v for k,v in p['throws']}
    def cell(row,k,a,b): x=Tb['fronts'][f'{row}|{k}'][((a-1)//2)*6+b-1]; return '' if x in('-','') else x
    own=[]
    for i in range(3):
        a,b=th[('own',i)]; r=Tb['ft']['y']; c=r[(0 if a%2 else 6)+b-1]; own.append((a,b,c if c!='-' else next(x for x in r if x!='-'),c=='-'))
    of=[]
    for k in 'aeoy':
        n=0; ts=[]
        while ('ownf',k,n) in th: ts.append(th[('ownf',k,n)]); n+=1
        a,b=ts[-1]; of.append((k,ts,cell('other',k,a,b)))
    o1=', '.join(f'{a}·{b} → <b>{E(c)}</b>'+(' (dash: first cell)' if d else '') for a,b,c,d in own)
    o2=', '.join(f'{k}: '+' then '.join(f'{a}·{b}' for a,b in ts)+f' → <b>{E(c) if c else "no front"}</b>' for k,ts,c in of)
    PLACE={'para':'para start','line':'line start','y':'after y','other':'elsewhere'}
    FR=[('m at the line end','r becomes m'),('7: turned','7: dark die turned'),('7: own front','7: own front'),('double: same front','double: front of last vord'),('line start: light 1','light 1: opener from above'),('line start: same house','same house: again'),('line start: q out of place','q out of place: again'),('after r or s: a stands bare','after r/s: a stands bare'),('two-line card','two-line card: again')]
    rows=[]; seen_lines=2; wi=0
    for x in p['log']:
        if x['line']>=seen_lines: continue
        y,j=x['line'],x['j']; a,b=th[('what',y,j)]; A,Bd=th[('second',y,j)]; f=x['fired']
        if x['note']:
            word=p['words'][wi]; wi+=1; came=f'note: {E(ger(word))} ({E(gl(word))})'
        elif x['end']=='-': came='filler table: a dash, bare vord'
        elif '1: own filler' in f: came=f'own filler {(b-1)//2+1}'
        elif '2: ending from the line above' in f: came='ending of the vord above'
        else:
            col=None; why=''
            if a>=5: why=' (5 counts as 4)' if a==5 else ' (6 counts as 3)'
            elif x['place']=='para' and a in(1,2): why=f' ({a} counts as {3 if a==1 else 4})'
            elif a==2: why=' (2: no line above, as 4)' if y==0 else ' (2: above not a filler, as 4)'
            came='filler table'+why
        rule=[lab for key,lab in FR if key in f]; third=th.get(('third',y,j)); cl=th.get(('close',y,j))
        front=E(x['front']) if x['front'] else 'none'
        if x['end']=='-': front='–'
        rows.append(f'<tr><td>{y+1}</td><td>{E(PLACE[x["place"]])}</td><td>{a}·{b}</td><td>{came}</td><td>{A}·{Bd}</td><td>{E(x["end"]) if x["end"]!="-" else "–"}</td><td>{front}</td><td>{"; ".join(rule) or "table"}</td><td>{f"{third[0]}·{third[1]}" if third else "<br>"}</td><td>{(str(cl[0])+(": close" if cl[0]<=4 else ": space")) if cl else "<br>"}</td><td><b>{E(x["w"])}</b>{" (closed up)" if x["closed"] else ""}</td></tr>')
    lines='<br>'.join(' '.join(show(w,Tb['fillers'],len(l)>2 and k==len(l)-1) for k,w in enumerate(l)) for l in p['out'][:seen_lines])
    tbl='<table class="t" style="font-size: 12.5px; line-height: 16px"><thead><tr>'+''.join(f'<th scope="col" style="width: {w}%">{E(h)}</th>' for h,w in [('Line',5),('Place',9),('Throw 1',7),('What came',20),('Throw 2',7),('Ending',7),('Front',7),('Rule used',16),('Again',6),('Space',7),('Written',9)])+'</tr></thead><tbody>'+''.join(rows)+'</tbody></table>'
    return head('A worked example, throw by throw',3,'Herbal A, folio f1v')+f'''
<p>The Herbal A passage of page 4, its first two lines. Throws are written light·dark. “Again” is the throw for the front again; “Space” is the light die thrown alone for closing up.</p>
<div><h2>Before the page</h2><p><b>Own fillers</b> (row “after a vord in y”): {o1}.</p><p><b>Own fronts</b> (row “anywhere else”): {o2}.</p></div>
<div><h2>Vord by vord</h2>{tbl}</div>
<div class="v" style="font-size: 16px; line-height: 22px"><h2>The two lines as written</h2>{lines}</div>
<p style="color: {G}; font-size: 14px">Underlined endings carry notes. The last vord of each line is a filler and is not read.</p>'''
# ---------- words page
def wtable(pairs,cols,rows_per):
    out=[]
    for c in range(cols):
        part=pairs[c*rows_per:(c+1)*rows_per]
        if not part: break
        out.append('<table class="t" style="font-size: 12px; line-height: 15px"><tbody>'+''.join(f'<tr><th scope="row" style="font-weight: 400{"; background: "+SH if i%2==0 else ""}">{a}</th><td style="width: 30%; font-weight: 600{"; background: "+SH if i%2==0 else ""}">{b}</td></tr>' for i,(a,b) in enumerate(part))+'</tbody></table>')
    return f'<div style="display: grid; grid-template-columns: repeat({cols}, minmax(0, 1fr)); gap: 12px">'+''.join(out)+'</div>'
def rtable(pairs,cols,rows_per):
    out=[]
    for c in range(cols):
        part=pairs[c*rows_per:(c+1)*rows_per]
        if not part: break
        out.append('<table class="t" style="font-size: 12px; line-height: 15px"><tbody>'+''.join(f'<tr><th scope="row" style="width: 30%; font-weight: 700{"; background: "+SH if i%2==0 else ""}">{a}</th><td style="font-weight: 400{"; background: "+SH if i%2==0 else ""}">{b}</td></tr>' for i,(a,b) in enumerate(part))+'</tbody></table>')
    return f'<div style="display: grid; grid-template-columns: repeat({cols}, minmax(0, 1fr)); gap: 12px">'+''.join(out)+'</div>'
def words_page(s,n):
    t=T[s]; g='0'; W=t['words'][g]; st=t['strip']; k=len(W); per=-(-k//5)
    az=sorted(zip(W,st),key=lambda x:x[0].translate(SORT)); be=sorted(zip(st,W),key=lambda x:x[0])
    A=[(f'{E(ger(w))} <span style="color: {G}">{E(gl(w))}</span>',E(e)) for w,e in az]
    Bz=[(E(e),f'{E(ger(w))} <span style="color: {G}">{E(gl(w))}</span>') for e,w in be]
    grp=f' ({GROUPNAME[s][g]} folios: {", ".join(f for f,gg,_,_ in t["pages"] if gg==g)})' if s in GROUPNAME else ''
    extra=f'<p style="font-size: 13px">The women’s and water folios use other words on the same endings: page {n+1}.</p>' if s=='baths' else ''
    bare=' · '.join(f'{i+1}: <b>{E(x)}</b>' for i,x in enumerate(t['bare']))
    return head(f'{NAME[s]}: word list',n,'Print beside the passage')+f'''
<div><h2>For writing: {k} words A to Z, each with its ending{grp}</h2>{wtable(A,5,per)}</div>
<div><h2>For reading back: the same endings A to Z</h2>{rtable(Bz,5,per)}</div>
<div style="display: flex; gap: 40px; flex-wrap: wrap"><p><b>The ten fillers</b> (say nothing): {" · ".join(f"<b>{E(x)}</b>" for x in t["fillers"])}</p><p><b>Bare vords</b> (dark die): {bare}</p></div>
{extra}<p style="font-size: 13px; color: {G}">Words: the most frequent content words of {E(", ".join(b.replace("bath ","")+(" (bathing chapters)" if b.startswith("bath ") else "") for b in t["books"][g]))}. Glosses are rough English, for finding your way.</p>'''
def baths_other(n):
    t=T['baths']; st=t['strip']; W=t['words']; order=sorted(range(len(st)),key=lambda i:st[i]); half=-(-len(order)//2)
    def tb(ix):
        h='<table class="t" style="font-size: 11.5px; line-height: 14px"><thead><tr>'+''.join(f'<th scope="col" style="width: {w}%">{x}</th>' for x,w in [('Ending',16),('Pools',28),('Women',28),('Water',28)])+'</tr></thead><tbody>'
        for r,i in enumerate(ix):
            bg=f'; background: {SH}' if r%2==0 else ''
            h+=f'<tr><th scope="row" style="font-weight: 700{bg}">{E(st[i])}</th>'+''.join(f'<td style="font-weight: 400{bg}">{E(ger(W[g][i]))} <span style="color: {G}">{E(gl(W[g][i]))}</span></td>' for g in ('0','1','2'))+'</tr>'
        return h+'</tbody></table>'
    fol={g:", ".join(f for f,gg,_,_ in t['pages'] if gg==g) for g in ('0','1','2')}
    return head('Baths: the three word lists',n,'Same endings, other words')+f'''
<p>One strip of endings, three word lists. Use the list of the folio you are writing: <b>pools</b> {fol["0"]}; <b>women</b> {fol["1"]}; <b>water</b> {fol["2"]}. Women: {E(", ".join(b.split(" ",1)[1] for b in t["books"]["1"]))}. Water: {E(", ".join(b.split(" ",1)[1] for b in t["books"]["2"]))}.</p>
<div style="display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px">{tb(order[:half])}{tb(order[half:])}</div>'''
# ---------- dice page
PL=[('para','First of a paragraph'),('line','First of a line'),('y','After a vord in y'),('other','Anywhere else')]
def dash(x): return '–' if x in('','-') else (f'<span style="font-size: 10.5px; letter-spacing: -0.2px">{E(x)}</span>' if len(x)>6 else E(x))
def dice_page(s,n):
    t=T[s]; pls=[(r,nm) for r,nm in PL if not (s=='zodiac' and r=='para')]
    cp=set(t['copied'])
    band=lambda first,labels,wid: f'<div style="display: grid; grid-template-columns: {first}% '+' '.join(f'{wid}%' for _ in labels)+'; font-size: 12.5px; font-weight: 700; border-bottom: 1px solid #1a1a1a">'+'<div><br></div>'+''.join(f'<div style="padding-left: 3px{"; background: "+SH if i==1 else ""}">{x}</div>' for i,x in enumerate(labels))+'</div>'
    ft=band(16,['Light 4: first six','Light 3: last six'],42)+'<table class="t d" style="font-size: 13.5px; line-height: 18px"><thead><tr><th scope="col" style="width: 16%">Dark die</th>'+''.join(f'<th scope="col" style="width: 7%{"; background: "+SH if i>=6 else ""}">{i%6+1}</th>' for i in range(12))+'</tr></thead><tbody>'
    for r,nm in pls:
        ft+=f'<tr><th scope="row">{nm}</th>'+''.join(f'<td style="font-weight: 600{"; background: "+SH if i>=6 else ""}">{dash(x)}</td>' for i,x in enumerate(t['ft'][r]))+'</tr>'
    ft+='</tbody></table>'
    w18=round(78/18,3)
    fr=band(22,['Light 1 or 2','Light 3 or 4','Light 5 or 6'],26)+f'<table class="t d" style="font-size: 13px; line-height: 17px"><thead><tr><th scope="col" style="width: 16%">Place</th><th scope="col" style="width: 6%">Ending</th>'+''.join(f'<th scope="col" style="width: {w18}%{"; background: "+SH if 6<=i<12 else ""}">{i%6+1}</th>' for i in range(18))+'</tr></thead><tbody>'
    for gi,(r,nm) in enumerate(pls):
        for j,k in enumerate('aeoy'):
            c=f'fronts {r}|{k}' in cp; sty='; color: #6b6b6b; font-style: italic; font-weight: 400' if c else '; font-weight: 600'
            top=' style="border-top: 2px solid #1a1a1a"' if (j==0 and gi>0) else ''
            lab=nm if j==0 else '<br>'
            fr+=f'<tr><th scope="row"{top}>{lab}</th><th scope="row"{top}>{k}{" <span style=&quot;font-weight: 400; font-size: 11px&quot;>(as anywhere else)</span>" if c else ""}</th>'.replace('&quot;','"')+''.join(f'<td style="padding: 1px 2px{sty}{"; background: "+SH if 6<=i<12 else ""}{"; border-top: 2px solid #1a1a1a" if (j==0 and gi>0) else ""}">{dash(x)}</td>' for i,x in enumerate(t['fronts'][f'{r}|{k}']))+'</tr>'
    fr+='</tbody></table>'
    nz='' if s!='zodiac' else '<p style="font-size: 13px">Zodiac pages have no paragraphs, so there are no paragraph rows.</p>'
    cpn=f'<p style="font-size: 13px; color: {G}">Grey rows had no vords to count; they repeat the “anywhere else” row for that ending.</p>' if any(c.startswith('fronts') and not c.startswith('fronts para') or (c.startswith('fronts para') and s!='zodiac') for c in cp) else ''
    return head(f'{NAME[s]}: the dice tables',n,f'{t["cells"]} entries')+f'''
<div><h2>Filler table (first throw, light 4 or 3)</h2>{ft}</div>
<div><h2>Fronts table (second throw, and throwing again)</h2>{fr}</div>
{nz}{cpn}<p style="font-size: 13px">The block is the ending’s first letter. Light die picks the third, dark die the cell. A dash is no front. Throwing again: same place, same block; on a 7 turn the dark die over.</p>'''
# ---------- throw log
def logpage(n):
    cols=[('Line',6),('Vord',6),('Place',11),('Throw 1',8),('What came',18),('Throw 2',8),('Front',10),('Again',7),('Space',7),('Written',19)]
    body='<table class="t" style="font-size: 13px; line-height: 17px"><thead><tr>'+''.join(f'<th scope="col" style="width: {w}%">{h}</th>' for h,w in cols)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td style="height: 22px{"; background: "+SH if r%2==0 else ""}"><br></td>' for _ in cols)+'</tr>' for r in range(31))+'</tbody></table>'
    return head('Throw log',n,'Copy as needed')+f'''<div style="display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px"><div style="border-bottom: 1px solid #1a1a1a; height: 26px">Section</div><div style="border-bottom: 1px solid #1a1a1a; height: 26px">Folio layout</div><div style="border-bottom: 1px solid #1a1a1a; height: 26px">Own fillers</div><div style="border-bottom: 1px solid #1a1a1a; height: 26px">Own fronts a e o y</div></div>{body}'''
# ---------- assemble
P=[]   # (file, title, w, h, pad, body, gap, fs)
P.append(('Rules-2.dc.html','2 Rules, part 2',794,1123,'40px 56px',rules2,9,14.5))
P.append(('Example.dc.html','3 Worked example',794,1123,'44px 48px',example(),12,15))
for i,grp in enumerate(PP):
    body=head('The same rules, section by section',4+i,'Passages')+PINTRO+''.join(passage(s) for s in grp)+(trial if len(grp)==1 else '')
    P.append((f'Passages-{i+1}.dc.html',f'{4+i} Passages: '+', '.join(NAME[s] for s in grp),794,1123,'40px 52px',body,12,15))
n=9
for s,nm in SEC:
    P.append((f'Words-{s}.dc.html',f'{n} {nm} word list',1123,794,'30px 44px',words_page(s,n),9,14)); n+=1
    if s=='baths': P.append(('Words-baths-other.dc.html',f'{n} Baths, three word lists',1123,794,'30px 44px',baths_other(n),9,14)); n+=1
    P.append((f'Dice-{s}.dc.html',f'{n} {nm} dice tables',1123,794,'34px 44px',dice_page(s,n),10,14)); n+=1
P.append(('Log.dc.html',f'{n} Throw log',794,1123,'44px 48px',logpage(n),12,15)); assert n==TOTAL,n
for f,ti,w,h,pad,body,gap,fs in P: open(O+f,'w').write(board(ti.split(' ',1)[1],w,h,pad,body,gap,fs))
# update page 1's cross-references to the final page numbers
m=open(O+'Main.dc.html').read()
for a,b in [('Page 1 of 26','Page 1 of 28'),('(pages 7 to 25) and a worked passage (pages 4 to 6)','(pages 9 to 27) and a worked passage (pages 4 to 8)'),('throw log (page 26)','throw log (page 28)')]:
    if a in m: m=m.replace(a,b)
open(O+'Main.dc.html','w').write(m)
# canvas.json: reading order left to right, row by row
idx=json.load(open(O+'canvas.json')); boards={'Main.dc.html':idx['boards']['Main.dc.html']}; order=['Main.dc.html']
rows=[['Main.dc.html']+[p[0] for p in P if p[2]==794 and p[0]!='Log.dc.html'],[p[0] for p in P if p[2]==1123]]
x=874; y=0
for f,ti,w,h,*_ in P:
    if w==794 and f!='Log.dc.html':
        boards[f]=dict(x=x,y=0,w=w,h=h,title=ti,print='fixed',paper='a4'); x+=w+80
land=[p for p in P if p[2]==1123]; y=1123+120
for r in range(0,len(land),6):
    x=0
    for f,ti,w,h,*_ in land[r:r+6]: boards[f]=dict(x=x,y=y,w=w,h=h,title=ti,print='fixed',paper='a4'); x+=w+80
    y+=794+120
lg=[p for p in P if p[0]=='Log.dc.html'][0]; boards['Log.dc.html']=dict(x=0,y=y,w=794,h=1123,title=lg[1],print='fixed',paper='a4')
for f,*_ in P: order.append(f)
idx['boards']=boards; idx['order']=order; json.dump(idx,open(O+'canvas.json','w'),ensure_ascii=False)
print(len(boards),'artboards')
# PDF and a fit measure (each page drawn alone in headless Chrome)
if '--pdf' in sys.argv:
    os.makedirs(B+'materials_v1/r',exist_ok=True); pdfs=[]
    allp=[('Main.dc.html',)+(None,)]+[(p[0],) for p in P]
    for (f,*_) in allp:
        b=boards[f]; w,h=b['w'],b['h']; src=open(O+f).read()
        x_=src.replace('<script src="./support.js"></script>','').replace('<x-dc>','').replace('</x-dc>','').replace('<helmet>','').replace('</helmet>','')
        x_=re.sub(r'<script type="text/x-dc".*?</script>','',x_,flags=re.S).replace('</style>',f'@page{{size:{w}px {h}px;margin:0}}</style>',1)
        x_=x_.replace('</body>','<script>document.fonts.ready.then(()=>{const r=document.querySelector("body>div");let b=0,m=0;r.querySelectorAll("*").forEach(e=>{const q=e.getBoundingClientRect();b=Math.max(b,q.bottom);m=Math.max(m,q.right)});document.body.dataset.bottom=Math.round(b)+" right "+Math.round(m)})</script></body>')
        p_=B+'materials_v1/r/'+f.replace('.dc.html',''); open(p_+'.html','w').write(x_); c=['google-chrome','--headless=new','--no-sandbox','--disable-gpu',f'--window-size={w},{h}','--virtual-time-budget=8000']; u='file://'+p_+'.html'
        mm=re.search(r'data-bottom="([^"]+)"',subprocess.run(c+['--dump-dom',u],capture_output=True,text=True).stdout); print(f'{f:28s} content bottom {mm and mm.group(1)} of {h} x {w}')
        subprocess.run(c+['--no-pdf-header-footer','--print-to-pdf='+p_+'.pdf',u],capture_output=True); pdfs.append(p_+'.pdf')
    subprocess.run(['pdfunite',*pdfs,B+'materials_v1/Scribe_materials_Baseline_v1.pdf'],check=True)
