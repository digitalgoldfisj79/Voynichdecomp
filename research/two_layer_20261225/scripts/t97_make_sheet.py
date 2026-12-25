"""T97: the two-sided hand-trial sheet for the T96 build, from work/t97_sheet.json; worked example made by the printed rules."""
import json, html, re, subprocess
B='/home/claude/fresh_20261223/'; src=open(B+'scripts/t75_make_sheet.py').read(); ns={}; exec(src[src.index("HEAD = '''"):src.index('e = html.escape')],ns)
HEAD=ns['HEAD'].replace("h2{{margin:0 0 5px",".g2{{color:#555;font-weight:400}}\nh2{{margin:0 0 4px").replace('padding:2px 5px','padding:1px 5px').replace('font-size:14px;line-height:18px','font-size:13.5px;line-height:16px').replace('gap: 16px','gap: 10px').replace('font-size: 14.5px; line-height: 19px','font-size: 14px; line-height: 17.5px').replace('padding: 44px 48px','padding: 34px 46px').replace('margin-bottom:4px','margin-bottom:3px'); HEAD=HEAD.replace('.t .g th',".n{{font-size:13px}}.n th,.n td{{padding:1px 3px}}\n.t .g th"); TAIL=ns['TAIL']
D=json.load(open(B+'work/t97_sheet.json')); T1,FI,F=D['T1'],D['fill'],D['fronts']; N=len(T1); e=html.escape; dash=lambda x:x or '–'; IX={t['en']:t['n']-1 for t in T1}; de=lambda q:T1[IX[q]]['de'].split(',')[0]; TALL=re.compile('[ktpf]')
rowof=lambda w:w[-1] if w[-1] in 'ynrl' else 'other'
def work(words,dice,para=False):
    """the printed rules, one line; returns a row a vord"""
    out=[];prev=None;pf=ps=None;owe=False;it=iter(words);dc=iter(dice);todo=len(words)
    while todo or owe:
        if owe: q=None;t=FI;nm='(filler)';note='';owe=False
        else:
            q=next(it);todo-=1;i=IX[q];low=bool(prev and TALL.search(prev));i=(i+low)%N;t=T1[i];nm=de(q);note=f'line {IX[q]+1}'+(f', tall letter before: use {i+1}. ' if low else '. ')
        if q and t['whole']: w=t['sign'];out.append((nm,'none',note+'Whole, no throw','',''  ,w));pf=ps='d' if w=='daiin' else None;prev=w;continue
        d=next(dc);s=t['sign'];tot=sum(d);tab=lambda r:F[f"{r}|{'e' if s[0]=='e' else 'rest'}"][tot-2];u=(t['y'] if prev and prev.endswith('y') else t['o'])
        if prev is None: fr=ps=tab('para' if para else 'line');why=f'New line row, total {tot}'
        elif d[0]==d[1]<=3 and pf is not None: fr=pf;why=f'Low double: last front again'
        elif d[0]>=5 and u: fr=ps=u.replace('–','');why=f'First die {d[0]}: usual front, {"after y" if prev.endswith("y") else "other"}'
        elif d[0]<=3 and d[1]==6 and ps: x=tab(rowof(prev));fr=x+ps;why=f'{d[0]}-6: table 2 gives {dash(x)}, add last front {ps}';ps=x
        else: fr=ps=tab(rowof(prev));why=f'Table 2, last vord ends in {rowof(prev)}, total {tot}'
        w=fr+s;assert w not in('daiin','s')
        if q and tot==7: owe=True;why+='. Total 7: filler next'
        out.append((nm,f'{d[0]} + {d[1]}',note+why,dash(fr),s,w));prev,pf=w,fr
    return out
if __name__=='__main__':
    ex=work(['root','leaf','boil','take','wine','heals'],[(1,2),(4,4),(2,2),(5,4),(4,3),(6,2)]); [print(x) for x in ex]
    exr=''.join('<tr>'+f'<th scope="row" style="font-weight: 400">{e(a)}</th><td style="font-weight: 400">{e(b)}</td><td style="font-weight: 400; white-space: normal">{e(c)}</td><td>{e(d)}</td><td>{e(f)}</td><td>{e(g)}</td></tr>' for a,b,c,d,f,g in ex)
    bar=lambda r:f'<div style="display: flex; justify-content: space-between; align-items: baseline; border-bottom: 2px solid #1a1a1a; padding-bottom: 4px">\n<h1 style="margin: 0; font-size: 25px; line-height: 29px; font-weight: 700">Hand trial: two tables, two dice</h1>\n<div style="font-size: 13px">{r}</div>\n</div>\n'
    key=['y','n','r','l','other','line','para'];lab={'y':'y','n':'n','r':'r','l':'l','other':'anything else','line':'New line','para':'New paragraph'};t2=''
    for i,k in enumerate(key):
        for j,q in enumerate(('e','rest')): t2+=f'<tr{" class=" + chr(34) + "g" + chr(34) if i%2==0 else ""}><th scope="row">{lab[k] if j==0 else "<br>"}</th><th scope="row">{"with e" if q=="e" else "other"}</th>'+''.join(f'<td>{e(dash(v))}</td>' for v in F[f'{k}|{q}'])+'</tr>'
    front=HEAD.format(title='Hand trial, side 1: rules and table 2')+bar('Side 1 of 2. You need two dice, a pen and a clock.')+f'''<div>
<h2>Writing one vord. Lay both sides out side by side.</h2>
<ol>
<li><b>Find the line.</b> Find the word in <b>table 1</b> (side 2). Look at the vord you have just written: if it has a <b>k, t, p or f</b> anywhere in it, use the line <b>one lower</b>. The first vord of a line never moves down. Below line {N} is line 1.</li>
<li><b>Take everything from that line.</b> Its bold letters are the <b>ending</b>. If it says “write whole”, write it and go on, with no throw.</li>
<li><b>Throw both dice to get the front.</b>
<div style="margin: 2px 0 0 4px"><b>First vord of a line:</b> read <b>table 2</b> on the total, in the New line or New paragraph row.<br><b>1-1, 2-2 or 3-3:</b> the same front as the last vord.<br><b>First die 5 or 6:</b> the <b>usual front</b> from table 1: “After y” if the last vord ends in y, else “Other”. Blank: use table 2.<br><b>1-6, 2-6 or 3-6:</b> table 2, then add the last vord’s front after it.<br><b>Anything else:</b> table 2 on the total.</div></li>
<li><b>Write front and ending together.</b> A dash means no front.</li>
<li><b>If the dice total 7, the next vord is a filler.</b> It stands for nothing; if you have just written the last word of a line, it ends the line. Its ending is always <b>{FI['sign']}</b>, on any line; throw for its front as usual (usual front: <b>{dash(FI['y'])}</b> after y, <b>{dash(FI['o'])}</b> after other). A 7 on a filler does not start another.</li>
</ol>
</div>
<div>
<h2>Table 2: the fronts. Pick the row by the last letter of the last vord, then by how the ending starts.</h2>
<table class="t">
<thead><tr><th scope="col" style="width: 15%">Last vord ends in</th><th scope="col" style="width: 12%">Ending starts</th>{"".join(f'<th scope="col" style="width: 6.6%">{t}</th>' for t in range(2,13))}</tr></thead>
<tbody>{t2}</tbody>
</table>
</div>
<div>
<h2>Worked example, one line</h2>
<table class="t">
<thead><tr><th scope="col" style="width: 10%">Word</th><th scope="col" style="width: 8%">Dice</th><th scope="col" style="width: 54%">Why</th><th scope="col" style="width: 8%">Front</th><th scope="col" style="width: 9%">Ending</th><th scope="col" style="width: 11%">Write</th></tr></thead>
<tbody>{exr}</tbody>
</table>
</div>
<div style="display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 26px">
<div><h2>Rare cases</h2>If a throw makes daiin or s by accident, throw again. The last front after daiin is d; after s there is none, so use table 2. When adding a front to one that was itself added to, add only its first part.</div>
<div><h2>Reading back</h2>daiin and s are whole words. Otherwise strike out everything up to the last k, t, p, f, ch or sh, then on to the next a, o, e or y. The rest is the ending. An ending of just {FI['sign']} is a filler: skip it. If the vord before it in the line has k, t, p or f, go one line back up.</div>
</div>
'''+TAIL
    def col(xs,uf):
        h='<thead><tr><th scope="col">Line</th><th scope="col">Word</th><th scope="col">Ending</th>'+('<th scope="col">After y</th><th scope="col">Other</th>' if uf else '')+'</tr></thead>'; b=''
        for t in xs:
            b+=f'<tr><td style="font-weight: 400; color: #555">{t["n"]}</td><th scope="row" style="font-weight: 400">{e(t["de"].split(",")[0])} <span class="g2">{e(t["en"])}</span></th><td>{e(t["sign"])}</td>'
            if uf: b+='<td colspan="2" style="font-weight: 400">write whole</td>' if t['whole'] else f'<td>{e(t["y"]) or "<br>"}</td><td>{e(t["o"]) or "<br>"}</td>'
            b+='</tr>'
        return f'<table class="t n">{h}<tbody>{b}</tbody></table>'
    P=[de(q) for q in D['passage']]; L=[P[9*i:9*i+9] for i in range(4)]; print(L)
    pas=''.join(f'<tr><th scope="row">{i+1}</th><td style="font-weight: 400">{e(", ".join(l))}</td><td><br></td></tr>' for i,l in enumerate(L))+'<tr><th scope="row">5</th><td style="font-weight: 400">No dice: just copy out your own line 4 again</td><td><br></td></tr>'
    al=lambda s:s.lower().replace('ö','o').replace('ä','a').replace('ü','u').replace('ß','ss'); W=sorted(((w.strip(),t['n']) for t in T1 for w in t['de'].split(',')),key=lambda x:al(x[0])); R=-(-len(W)//6)
    find=''.join(f'<div><span style="width: 86px">{e(w)}</span><b>{n}</b></div>' for w,n in W)
    back=HEAD.format(title='Hand trial, side 2: table 1 and the passage')+bar('Side 2 of 2')+f'''<div>
<h2>Table 1: the {N} words, commonest first. Only lines 1 to {max(t['n'] for t in T1 if t['y'] or t['o'])} have usual fronts.</h2>
<div style="display: grid; grid-template-columns: 41% 28% 27.6%; justify-content: space-between">
{col(T1[:26],True)}
{col(T1[26:52],False)}
{col(T1[52:],False)}
</div>
</div>
<div>
<h2>The passage: camomile, from the Gart der Gesundheit, 1485. Time each line.</h2>
<table class="t">
<thead><tr><th scope="col" style="width: 6%">Line</th><th scope="col" style="width: 80%">Words, in order (line 1 starts a new paragraph)</th><th scope="col" style="width: 14%">Min : sec</th></tr></thead>
<tbody>{pas}</tbody>
</table>
</div>
<div>
<h2>Word finder: which line of table 1</h2>
<div class="list" style="grid-template-rows: repeat({R}, auto); grid-template-columns: repeat(6, minmax(0, 1fr)); font-size: 13px; line-height: 15.5px">{find}</div>
</div>
<div style="font-size: 13px; color: #444">Please note where you hesitate, where you go wrong, and whether the word finder or the “one line lower” rule costs the most time. This tests how easy the method is. It is not a reading of the manuscript.</div>
'''+TAIL
    O=B+'handtrial_v3/project/'; open(O+'Main.dc.html','w').write(front); open(O+'Back.dc.html','w').write(back); pdfs=[]
    for n in('Main','Back'):
        H=open(O+n+'.dc.html').read(); hel=re.search(r'<helmet>(.*?)</helmet>',H,re.S).group(1); body=re.search(r'</helmet>(.*?)</x-dc>',H,re.S).group(1); p=B+f'work/t97_{n}'
        open(p+'.html','w').write('<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Hand trial</title>'+hel+'<style>@page{size:A4;margin:0}html,body{height:1122px;overflow:hidden;-webkit-print-color-adjust:exact;print-color-adjust:exact}</style></head><body>'+body+'<script>var r=document.body.firstElementChild,b=0,w=0;[...r.children].forEach(function(c){b=Math.max(b,c.getBoundingClientRect().bottom)});r.querySelectorAll("td,th,.list div").forEach(function(c){w=Math.max(w,c.scrollWidth-c.clientWidth,c.getBoundingClientRect().right-748)});document.documentElement.setAttribute("data-bottom",b+" over "+w)</script></body></html>')
        c=['google-chrome','--headless=new','--no-sandbox','--disable-gpu','--window-size=794,1123','--virtual-time-budget=8000']; u='file://'+p+'.html'
        print(n,'content ends at px',re.search(r'data-bottom="([^"]+)"',subprocess.run(c+['--dump-dom',u],capture_output=True,text=True).stdout).group(1),'of 1123'); subprocess.run(c+['--no-pdf-header-footer','--print-to-pdf='+p+'.pdf',u],capture_output=True); pdfs.append(p+'.pdf')
    subprocess.run(['pdfunite',*pdfs,B+'Hand_trial_sheet_tall_letter_rule.pdf'],check=True)
