"""T116: the hand-trial sheets. Every entry comes from work/t116_print_SEC.json and work/t116_demo.json; nothing typed by hand but the rules, the glosses and the English."""
import json,html,subprocess,re,os
B='/home/claude/fresh_20261223/'; O=B+'handtrial_v4/project/'; E=html.escape
SEC=[('herbalA','Herbal A'),('pharma','Pharma'),('herbalB','Herbal B'),('stars','Stars (recipes)'),('bathing','Quire 13 (baths)'),('sky','Sky (circles)')]
T={s:json.load(open(B+f'work/t116_print_{s}.json')) for s,_ in SEC}; D=json.load(open(B+'work/t116_demo.json'))
GL=dict(x.split('=') for x in '''ader=vein|arznei=medicine|auge=eye|bad=bath|baden=bathe|bauch=belly|baum=tree|bedeuten=mean|benehmen=take away|beschreiben=describe|blatt=leaf|blume=flower|blut=blood|bringen=bring|buch=book|böse=bad|capitel=chapter|darnach=after that|dienstag=Tuesday|ding=thing|donnerstag=Thursday|ende=end|erde=earth|essen=eat|essich=vinegar|feucht=moist|feuchte=moistness|feuchtigkeit=moisture|frau=woman|freitag=Friday|frisch=fresh, cool|frucht=fruit|geben=give|gehen=go|geschwür=sore|gesund=healthy|glied=limb|gott=God|grad=degree|grosz=great|gut=good|harn=urine|haupt=head|heilen=heal|heisz=hot|heiszen=be called|helfen=help|himmel=heaven|hitze=heat|honig=honey|jahr=year|kalt=cold|kommen=come|krank=sick|kraut=herb|kälte=cold (the)|land=land|lassen=let|leber=liver|legen=lay on|leib=body|leute=people|liegen=lie|loth=lot (weight)|luft=air|machen=make|magen=stomach|meister=master|mensch=person|merken=note|milch=milk|minute=minute|mischen=mix|mittag=noon|mittwoche=Wednesday|monat=month|mond=moon|montag=Monday|natur=nature|nehmen=take|nennen=name|nutzen=use|pflaster=plaster|pfund=pound|planet=planet|pulver=powder|rose=rose|rot=red|saft=juice|sagen=say|salben=anoint|same=seed|samstag=Saturday|schaden=harm|schreiben=write|schwitzen=sweat|schädlich=harmful|siech=ill|siechtum=illness|sieden=boil|sonne=sun|sonntag=Sunday|speise=food|sprechen=say|statt=place|stern=star|stoszen=pound (to)|stunde=hour|sucht=disease|tag=day|theil=part|thun=do|treiben=drive|trinken=drink|trocken=dry|tugend=virtue|vermengen=mix in|vertreiben=drive out|vierteil=quarter|wachsen=grow|warm=warm|wasser=water|weh=pain|wein=wine|weisz=white|windig=windy|wissen=know|wurzel=root|zeichen=sign|zeit=time|öl=oil'''.split('|'))
NOUN=set('ader arznei auge bad bauch baum blatt blume blut buch capitel dienstag ding donnerstag ende erde essich feuchte feuchtigkeit frau freitag frucht geschwür glied gott grad harn haupt himmel hitze honig jahr kraut kälte land leber leib leute loth luft magen meister mensch milch minute mittag mittwoche monat mond montag natur pflaster pfund planet pulver rose saft same samstag schaden siechtum sonne sonntag speise statt stern stunde sucht tag theil tugend vierteil wasser wein wurzel zeichen zeit öl'.split())
def ger(w): w=w.replace('sz','ß'); return w[0].upper()+w[1:] if w in NOUN or w.replace('ß','sz') in NOUN else w
EN={'herbalA':'The masters say this herb is of a hot nature. Whoever has great heat, let him take this herb and lay it in vinegar and put it on the place where the heat is; it takes it away without doubt.',
'pharma':'But if the illness has come from cold, give him this noble medicine, which is often tried: take apple juice and wormwood juice and wine, of each alike a pound, mixed together, and give it to the sick man.',
'herbalB':'The masters say this herb is hot and dry in the third degree. The master Isaac says that the juice of this herb, mixed with rose water and laid on the head, drives out the pain in it.',
'stars':'Mercury, the planet, is tempered in its nature: if it comes to a good one it is good, if it comes to a bad one it is bad. Mercury makes the person receptive in his body and after his body.',
'bathing':'And whoever bathes in measure, the bath brings him natural heat and good moisture. No one should drink cold wine or water, or anything else that is cold, in the bath.',
'sky':'The day, he says, is the sun’s rising over the earth. In the first hour of Sunday the planet Sun rules, so it is called Sunday. In the first hour of Monday the Moon rules, so it is called Monday.'}
SRC={'herbalA':'Gart der Gesundheit, 1487, ch. 69','pharma':'Ortolf, Arzneibuch','herbalB':'Gart der Gesundheit, 1487, ch. 72','stars':'Health book, 1443 (Swabian)','bathing':'Health book, 1443 (Swabian)','sky':'Mainau book of nature, end of the 14th c.'}
CSS='''body{margin:0;background:#fff}a{color:#1a1a1a}a:hover{color:#444}
h2{margin:0 0 3px;font-size:16px;line-height:20px;font-weight:700}h3{margin:0;font-size:15px;line-height:19px;font-weight:700}p{margin:0}
table{border-collapse:separate;border-spacing:0;width:100%}th,td{text-align:left;white-space:nowrap;border-bottom:1px solid #cfcfcf;padding:0 4px}thead th{border-bottom:2px solid #1a1a1a}
.w{font-size:12.5px;line-height:15.4px}.w td{font-weight:600}.w th{font-weight:400}.f{font-size:12px;line-height:15.3px}.f th,.f td{padding:0 1.5px}.f small{font-size:10.5px;letter-spacing:-.2px}.f td{font-weight:600}.f th{font-weight:400}.g td,.g th{background:#ececec}.g2{color:#555}
.v{font-size:15.5px;line-height:21.5px}.v u{font-weight:700;text-decoration-thickness:2px;text-underline-offset:2px}ul{margin:0;padding-left:18px}li{margin-bottom:2px}'''
def board(title,w,h,pad,body,gap=10): return f'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{E(title)}</title>
<script src="./support.js"></script>
</head>
<body>
<x-dc>
<helmet>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@400;600;700&display=swap">
<style>
{CSS}
</style>
</helmet>
<div style="width: {w}px; height: {h}px; box-sizing: border-box; padding: {pad}; background: #ffffff; color: #1a1a1a; font-family: 'Source Sans 3', 'Helvetica Neue', Arial, sans-serif; font-size: 14.5px; line-height: 18.5px; display: flex; flex-direction: column; gap: {gap}px">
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
def head(h1,r): return f'<div style="display: flex; justify-content: space-between; align-items: baseline; border-bottom: 2px solid #1a1a1a; padding-bottom: 3px"><h1 style="margin: 0; font-size: 24px; line-height: 28px; font-weight: 700">{h1}</h1><div style="font-size: 13px">{r}</div></div>'
rules=head('One set of rules, six sections','Page 1 of 10. The rules are the same for every section.')+'''
<p>You need two dice you can tell apart (one <b>light</b>, one <b>dark</b>), a pen, a clock, this page, one section’s table sheet, and that section’s German passage (pages 2 to 4).</p>
<div><h2>Before you start</h2><ul>
<li><b>Mark your notes.</b> In the passage, mark each word that is on the section’s word list. Those are your notes. Everything else is dropped.</li>
<li><b>This page’s own fillers.</b> Throw three times. Filler table, row “after a vord in y”, dark die; light die odd: the first six, even: the last six. A dash: take the row’s first entry.</li>
<li><b>This page’s own fronts.</b> Throw once for each kind of ending (a, e, o, y). Fronts table, row “after anything else”. A total of 7: throw again.</li></ul></div>
<div><h2>First throw: what comes next. Read the light die.</h2>
<table style="font-size: 14.5px; line-height: 19px"><tbody>
<tr class="g"><th scope="row" style="width: 8%"><b>5 or 6</b></th><td style="white-space: normal">The <b>next note</b>. Its ending is on the word list.</td></tr>
<tr><th scope="row"><b>4</b></th><td style="white-space: normal">A <b>filler</b> ending. Filler table, first six, by the dark die.</td></tr>
<tr class="g"><th scope="row"><b>3</b></th><td style="white-space: normal">The same, last six.</td></tr>
<tr><th scope="row"><b>2</b></th><td style="white-space: normal">The ending of the <b>vord right above</b>, if it is one of the ten fillers. If not, or no line above: as 4.</td></tr>
<tr class="g"><th scope="row"><b>1</b></th><td style="white-space: normal">One of <b>this page’s own fillers</b>. Dark 1–2 the first, 3–4 the second, 5–6 the third.</td></tr></tbody></table>
<ul style="margin-top: 4px"><li><b>Last vord of a line,</b> and any vord once your notes have run out: always a filler. 5 counts as 4, 6 as 3.</li>
<li><b>First vord of a paragraph:</b> 2 counts as 4, 1 as 3.</li>
<li><b>A dash in the filler table</b> is a bare vord: throw again, write the bare vord the dark die shows, and go on.</li></ul></div>
<div><h2>Second throw: the front. Read both dice.</h2><ul>
<li><b>Fronts table.</b> Row: what stands before, then the first letter of your ending. Column: light die, then dark die. A dash means no front.</li>
<li><b>Total 7:</b> this page’s own front for that kind of ending. (First vord of a paragraph: turn the dark die upside down and read the table.)</li>
<li><b>A double:</b> the same front as the last vord. Use the table instead if that would write the same vord twice, if the last vord was bare, or if this is the first vord of a line.</li></ul></div>
<div><h2>Write front and ending as one vord. Then the space.</h2><p>About two times in three, <b>leave out the space</b> between the last vord and this one when the two together are 7 glyphs or fewer (ch, sh, ckh, cth, cph, cfh count as one) and either:</p><ul>
<li>the last vord is a filler of 4 glyphs or fewer ending in o, l, r or y, and this one starts with a bench or tall sign; or</li>
<li>the last vord ends in l or r, and this one is a filler of 5 glyphs or fewer with no bench or tall sign in it.</li></ul>
<p>Never after a bare vord, never the first two vords of a paragraph, never more than two together. The pair counts as one vord of the line.</p></div>
<div><h2>Reading back</h2><p>In each vord find the last bench or tall sign (ch, sh, k, t, p, f, ckh, cth, cph, cfh). From there go to the first a, o, e or y: the <b>ending</b> starts there and stops after the first l, r, n, m, s, y or g. On the word list: a note. One of the ten fillers: skip it. No ending: a bare vord, skip it. Letters left over: a second ending, read the same way.</p></div>
<div style="display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; font-size: 14.5px"><div style="border-bottom: 1px solid #1a1a1a; height: 30px">Section</div><div style="border-bottom: 1px solid #1a1a1a; height: 30px">Started</div><div style="border-bottom: 1px solid #1a1a1a; height: 30px">Stopped</div><div style="border-bottom: 1px solid #1a1a1a; height: 30px">Vords written</div><div style="border-bottom: 1px solid #1a1a1a; height: 30px">Own fillers</div><div style="border-bottom: 1px solid #1a1a1a; height: 30px">Own fronts: a, e, o, y</div></div>
<p>Write 20 to 30 vords and note the time. The question is yours to answer: could a trained scribe keep this up for a whole page?</p>'''
def block(s,name):
    d=D[s]; W=T[s]['words']['0']; on=set(); q=list(d['words']); raw=[]
    k=0
    for x,(l,p) in zip(d['raw'],d['lemma']):
        if k<len(q) and l==q[k] and p in('noun','verb','adj'): raw.append(f'<b>{E(x)}</b>'); k+=1
        else: raw.append(E(x))
    assert k==len(q),(s,k,len(q))
    # note vords: underline the ending the reader finds
    import sys; sys.path.insert(0,B+'scripts'); import t116_scribe as S
    def show(w):
        out=''; rest=w; first=True
        while True:
            st,e,r=S.reader(rest); pre=rest[:st]; out+=E(pre)
            if e!='-': out+=(f'<u>{E(e)}</u>' if e not in T[s]['fillers'] else E(e))
            else: out+=E(rest[st:]); break
            if not r: break
            rest=r
        assert re.sub('<[^>]+>','',out)==w,(w,out); return out
    bl='<br>'.join(' '.join(show(w) for w in l) for l in d['out'] if l); rl='<br>'.join(E(' '.join(l)) for l in d['real'] if l)
    seen=[]; [seen.append((w,e)) for w,e in zip(d['words'],d['notes']) if (w,e) not in seen]
    lost=', '.join(dict.fromkeys(x for l,x in d['lost'])); nt=', '.join(f'{E(ger(w))} <b>{E(e)}</b>' for w,e in seen)
    return f'''<div style="border-top: 1px solid #1a1a1a; padding-top: 5px; display: flex; flex-direction: column; gap: 7px; font-size: 15px; line-height: 19px"><h2 style="margin: 0; font-size: 19px; line-height: 23px">{name}</h2>
<p><b>German:</b> {' '.join(raw)}. <span class="g2">{SRC[s]}</span></p><p class="g2">{EN[s]}</p>
<p><b>Notes and their endings:</b> {nt}. <b>Dropped:</b> {E(lost)}.</p>
<div class="v"><h3>Written by the rules</h3>{bl}</div><div class="v"><h3>Real lines, folio {d['folio']}</h3>{rl}</div></div>'''
def six(n,ss): return head('The same rules in six sections',f'Page {n} of 10')+(f'<p>Bold German words are on that section’s word list. In the lines written by the rules, <u style="font-weight: 700">underlined</u> endings carry a note; everything else says nothing. First throws, no second try. Real lines are the first paragraph with enough room, on a folio the tables were not counted on.</p>' if n==2 else '')+''.join(block(s,nm) for s,nm in ss)
ROW=[('para','First of paragraph'),('line','First of line'),('y','After a vord in y'),('other','After anything else')]
def table(s,name,n):
    t=T[s]; W=t['words']['0']; pairs=sorted(zip(W,t['strip']),key=lambda x:x[0].translate(str.maketrans('äöü','aou'))); cols=5; per=12
    wl=''.join('<table class="w"><tbody>'+''.join(f'<tr{" class=g" if i%2==0 else ""}><th scope="row">{E(ger(w))} <span class="g2">{E(GL[w])}</span></th><td style="width: 26%">{E(e)}</td></tr>'.replace('class=g','class="g"') for i,(w,e) in enumerate(pairs[c*per:(c+1)*per]))+'</tbody></table>' for c in range(cols))
    dash=lambda x:'–' if x in('','-') else f'<small>{E(x)}</small>' if len(x)>6 else E(x)
    ft='<table class="f"><thead><tr><th scope="col" style="width: 22%">Light die</th><th scope="colgroup" colspan="6">4: first six</th><th scope="colgroup" colspan="6">3: last six</th></tr><tr><th scope="col">Dark die</th>'+''.join(f'<th scope="col">{i%6+1}</th>' for i in range(12))+'</tr></thead><tbody>'+''.join(f'<tr{" class=~g~" if i%2==0 else ""}><th scope="row">{nm}</th>'.replace('~','"')+''.join(f'<td>{dash(x)}</td>' for x in t['ft'][r])+'</tr>' for i,(r,nm) in enumerate(ROW))+'</tbody></table>'
    bare='<table class="f"><thead><tr>'+''.join(f'<th scope="col">{i}</th>' for i in range(1,7))+'</tr></thead><tbody><tr>'+''.join(f'<td>{E(x)}</td>' for x in t['bare'])+'</tr></tbody></table>'
    fr='<table class="f"><thead><tr><th scope="col">Light die</th><th></th>'+''.join(f'<th scope="colgroup" colspan="6">{x}</th>' for x in('1 or 2','3 or 4','5 or 6'))+'</tr><tr><th scope="col">Standing before</th><th scope="col">Ending</th>'+''.join(f'<th scope="col">{i%6+1}</th>' for i in range(18))+'</tr></thead><tbody>'
    for i,(r,nm) in enumerate(ROW):
        for j,k in enumerate('aeoy'): fr+=f'<tr{" class=~g~" if i%2==0 else ""}>'.replace('~','"')+f'<th scope="row">{nm if j==0 else "<br>"}</th><th scope="row"><b>{k}</b></th>'+''.join(f'<td>{dash(x)}</td>' for x in t['fronts'][f'{r}|{k}'])+'</tr>'
    fr+='</tbody></table>'
    extra=' Pools list shown; the figures-in-tubes and f79–80 folios use other words on the same endings.' if s=='bathing' else ''
    return head(f'{name}: the tables',f'Page {n} of 10. Print on its own and lay it beside the passage.')+f'<div><h2>Word list: {len(W)} words and their endings</h2><div style="display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 12px">{wl}</div><p style="font-size: 12px; line-height: 15px" class="g2">Source: {E(", ".join(b.replace("bath ","bath pages of ").replace("GART 1487 full","Gart der Gesundheit 1487") for b in t["books"]["0"]))}.{extra}</p></div><div style="display: grid; grid-template-columns: 74% 24%; gap: 2%"><div><h2>Filler table. The ten fillers: {", ".join(t["fillers"])}</h2>{ft}</div><div><h2>Bare vords, by the dark die</h2>{bare}</div></div><div><h2>Fronts table</h2>{fr}</div>'
if __name__=='__main__':
    P=[('Main','Rules',794,1123,'30px 44px',rules,8),('SixA','Six sections, 1',794,1123,'36px 44px',six(2,SEC[:2]),14),('SixB','Six sections, 2',794,1123,'36px 44px',six(3,SEC[2:4]),14),('SixC','Six sections, 3',794,1123,'36px 44px',six(4,SEC[4:]),14)]+[('Tables-'+s,nm+' tables',1123,794,'26px 30px',table(s,nm,5+i),8) for i,(s,nm) in enumerate(SEC)]
    pdfs=[]; os.makedirs(B+'handtrial_v4/r',exist_ok=True)
    for f,t,w,h,pad,body,gap in P:
        src=board(t,w,h,pad,body,gap); open(O+f+'.dc.html','w').write(src)
        x=src.replace('<script src="./support.js"></script>','').replace('<x-dc>','').replace('</x-dc>','').replace('<helmet>','').replace('</helmet>',''); x=re.sub(r'<script type="text/x-dc".*?</script>','',x,flags=re.S).replace('</style>',f'@page{{size:{w}px {h}px;margin:0}}</style>',1)
        x=x.replace('</body>','<script>document.fonts.ready.then(()=>{const r=document.querySelector("body>div");let b=0,m=0;r.querySelectorAll("*").forEach(e=>{const q=e.getBoundingClientRect();b=Math.max(b,q.bottom);m=Math.max(m,q.right)});document.body.dataset.bottom=Math.round(b)+" right "+Math.round(m)})</script></body>')
        p=B+'handtrial_v4/r/'+f; open(p+'.html','w').write(x); c=['google-chrome','--headless=new','--no-sandbox','--disable-gpu',f'--window-size={w},{h}','--virtual-time-budget=8000']; u='file://'+p+'.html'
        m=re.search(r'data-bottom="([^"]+)"',subprocess.run(c+['--dump-dom',u],capture_output=True,text=True).stdout); print(f,'bottom',m and m.group(1),'of',h,w); subprocess.run(c+['--no-pdf-header-footer','--print-to-pdf='+p+'.pdf',u],capture_output=True); pdfs.append(p+'.pdf')
    subprocess.run(['pdfunite',*pdfs,B+'Hand_trial_six_sections.pdf'],check=True)
