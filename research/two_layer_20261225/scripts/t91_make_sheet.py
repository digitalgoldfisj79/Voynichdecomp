"""T91: writes the two-sided German sheet from work/t91_sheet.json, with a worked example made by the printed rules, and prints it to PDF."""
import json, html, re, subprocess
B = '/home/claude/fresh_20261223/'; src = open(B + 'scripts/t75_make_sheet.py').read(); ns = {}
exec(src[src.index("HEAD = '''"):src.index('e = html.escape')], ns); HEAD, TAIL = ns['HEAD'].replace("h2{{margin:0 0 5px", ".g2{{color:#555;font-weight:400}}\nh2{{margin:0 0 5px"), ns['TAIL']
D = json.load(open(B + 'work/t91_sheet.json')); IT = {x[0]: x for x in D['top'] + D['rest']}; F = D['fronts']; e = html.escape
def tab(row, sign, t): return F[f"{row}|{'e' if sign[0] == 'e' else 'rest'}"][t - 2]
rowof = lambda w: w[-1] if w[-1] in 'ynrl' else 'other'; dash = lambda x: x or '–'
ex, prev, pf = [], None, None
for i, (word, d) in enumerate([('Wurzel', (3, 4)), ('nehmen', None), ('trinken', (2, 2)), ('Hitze', (6, 3)), ('sieden', (1, 6)), ('Kälte', None), ('Blatt', (4, 1))]):
    nm, en, s, whole, uy, uo = IT[word]
    if whole: w, how, fr, sg = s, 'written whole, no throw', '', ''; pf2 = 'd' if s == 'daiin' else None
    else:
        t = sum(d); sg = s
        if i == 0: fr = tab('line', s, t); how = f'first vord: New line row, total {t}'
        elif d[0] == d[1] <= 3: fr = pf; how = f'low double: last front again ({pf})'
        elif d[0] >= 5: fr = uy if prev.endswith('y') else uo; how = f'first die {d[0]}: usual front, after {"y" if prev.endswith("y") else "other"}'; assert fr and fr != '–'
        elif d[0] <= 3 and d[1] == 6: f1 = tab(rowof(prev), s, t); fr = f1 + pf; how = f'{d[0]} and 6: table 2 at {t} gives {dash(f1)}, then last front {pf}'
        else: fr = tab(rowof(prev), s, t); how = f'table 2, row “anything else”, total {t}'; assert rowof(prev) == 'other'
        w = fr + s; pf2 = fr
    ex.append((f'{word}', f'{d[0]} + {d[1]}' if d else 'none', how, dash(fr) if not whole else '', sg, w)); prev, pf = w, pf2
half = (len(D['top']) + 1) // 2
def top(xs): return ''.join(f'<tr><th scope="row" style="font-weight: 400">{e(n)} <span class="g2">{e(g)}</span></th><td>{e(s)}</td>' + ('<td colspan="2" style="font-weight: 400">write it whole</td>' if wh else f'<td>{e(a) or "<br>"}</td><td>{e(b) or "<br>"}</td>') + '</tr>' for n, g, s, wh, a, b in xs)
thead = '<thead><tr><th scope="col" style="width: 48%">Word</th><th scope="col" style="width: 18%">Sign</th><th scope="col" style="width: 16%">After y</th><th scope="col" style="width: 18%">After other</th></tr></thead>'
rest = ''.join(f'<div><span style="width: 158px">{e(n)} <i class="g2" style="font-style: normal">{e(g)}</i></span><b>{e(s)}</b></div>' for n, g, s, *_ in D['rest'])
exr = ''.join(f'<tr><th scope="row" style="font-weight: 400">{e(a)}</th><td style="font-weight: 400">{e(b)}</td><td style="font-weight: 400; white-space: normal">{e(c)}</td><td>{e(d)}</td><td>{e(f)}</td><td>{e(g)}</td></tr>' for a, b, c, d, f, g in ex)
bar = lambda r: f'<div style="display: flex; justify-content: space-between; align-items: baseline; border-bottom: 2px solid #1a1a1a; padding-bottom: 5px">\n<h1 style="margin: 0; font-size: 26px; line-height: 30px; font-weight: 700">Two tables, two dice: German list</h1>\n<div style="font-size: 13px">{r}</div>\n</div>\n'
front = HEAD.format(title='German list, two tables, two dice: front').replace('gap: 16px', 'gap: 13px').replace('padding:2px 5px', 'padding:1px 5px').replace('.t{width:100%', '.t{width:100%').replace('font-size:14px;line-height:18px', 'font-size:14px;line-height:17px') + bar('Side 1 of 2. You need two dice, a pen, a clock and paper.') + f'''<div>
<h2>Writing one vord</h2>
<ol>
<li>Find the next word in <b>table 1</b>. Its bold letters are its <b>sign</b>.</li>
<li><b>nehmen</b> is always <b>daiin</b> and <b>Kälte</b> is always <b>s</b>. Write them whole, with no throw.</li>
<li><b>First vord of a line:</b> throw, add the dice, and read <b>table 2</b> (side 2) in the New line or New paragraph row.</li>
<li><b>Any other vord:</b> throw and look at the dice.
<div style="margin: 3px 0 0 4px">1-1, 2-2 or 3-3: use the same front as the last vord.<br>First die 5 or 6: use the word’s <b>usual front</b> in table 1: “after y” if the last vord ended in y, otherwise “after other”. Blank: read table 2.<br>1-6, 2-6 or 3-6: read table 2, then write the last front again after it.<br>Anything else: read table 2 on the total.</div></li>
<li>Write front and sign together as one vord. A dash means no front.</li>
<li><b>Two rare cases.</b> If a throw makes daiin for another word, throw again. If you need the last front straight after daiin it is d; after s there is none, so just read table 2.</li>
</ol>
</div>
<div>
<h2>Worked example, one line</h2>
<table class="t">
<thead><tr><th scope="col" style="width: 12%">Word</th><th scope="col" style="width: 10%">Dice</th><th scope="col" style="width: 47%">Why</th><th scope="col" style="width: 10%">Front</th><th scope="col" style="width: 9%">Sign</th><th scope="col" style="width: 12%">Write</th></tr></thead>
<tbody>{exr}</tbody>
</table>
</div>
<div>
<h2>Table 1: the {len(D['top'])} commonest words, with their usual fronts</h2>
<div style="display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 28px">
<table class="t">{thead}<tbody>{top(D['top'][:half])}</tbody></table>
<table class="t">{thead}<tbody>{top(D['top'][half:])}</tbody></table>
</div>
</div>
<div style="display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 28px">
<div><b>To read a vord back:</b> daiin and s are whole words. Otherwise strike out everything up to the last k, t, p, f, ch or sh, then on to the next a, o, e or y. What is left is the sign.</div>
<div><b>What to time:</b> each line of the passage on side 2. Line 5 is a plain copy of your own line 4, to show how much of the time is just the writing.</div>
</div>
<div style="font-size: 13px; color: #444">The other {len(D['rest'])} words are on side 2 and have no usual front. This tests how easy the method is. It is not a reading of the manuscript.</div>
''' + TAIL
key = ['y', 'n', 'r', 'l', 'other', 'line', 'para']; lab = {'y': 'in y', 'n': 'in n', 'r': 'in r', 'l': 'in l', 'other': 'in anything else', 'line': 'New line', 'para': 'New paragraph'}; t2 = ''
for i, k in enumerate(key):
    for j, q in enumerate(('e', 'rest')):
        t2 += f'<tr{" class=" + chr(34) + "g" + chr(34) if i % 2 == 0 else ""}><th scope="row">{lab[k] if j == 0 else "<br>"}</th><th scope="row">{"with e" if q == "e" else "other"}</th>' + ''.join(f'<td>{e(dash(v))}</td>' for v in F[f'{k}|{q}']) + '</tr>'
P = D['passage']; pas = ''.join(f'<tr><th scope="row">{n + 1}</th><td style="font-weight: 400">{e(", ".join(P[9*n:9*n+9]))}</td><td><br></td></tr>' for n in range(4)) + '<tr><th scope="row">5</th><td style="font-weight: 400">No dice: just copy out your own line 4 again</td><td><br></td></tr>'
rows = -(-len(D['rest']) // 3)
back = HEAD.format(title='German list, two tables, two dice: back').replace('gap: 16px', 'gap: 13px') + bar('Side 2 of 2') + f'''<div>
<h2>Table 2: the fronts. Row = last letter of the last vord. Upper line if the sign starts with e.</h2>
<table class="t" style="font-size: 13.5px; line-height: 17px">
<thead><tr><th scope="col" style="width: 15%">Last vord ended</th><th scope="col" style="width: 10%">Sign starts</th>{"".join(f'<th scope="col" style="width: 6.8%">{t}</th>' for t in range(2, 13))}</tr></thead>
<tbody>{t2}</tbody>
</table>
</div>
<div>
<h2>The passage: maidenhair fern, from the Gart der Gesundheit, 1485. Time each line.</h2>
<table class="t">
<thead><tr><th scope="col" style="width: 6%">Line</th><th scope="col" style="width: 80%">Words, in order (line 1 starts a new paragraph)</th><th scope="col" style="width: 14%">Min : sec</th></tr></thead>
<tbody>{pas}</tbody>
</table>
</div>
<div>
<h2>Table 1: the other {len(D['rest'])} words, in alphabetical order</h2>
<div class="list" style="grid-template-rows: repeat({rows}, auto); grid-template-columns: repeat(3, minmax(0, 1fr)); font-size: 13.5px; line-height: 15.5px">{rest}</div>
</div>
''' + TAIL
O = B + 'handtrial_de/project/'; open(O + 'Main.dc.html', 'w').write(front); open(O + 'Back.dc.html', 'w').write(back)
pdfs = []
for n in ('Main', 'Back'):
    H = open(O + n + '.dc.html').read(); hel = re.search(r'<helmet>(.*?)</helmet>', H, re.S).group(1); body = re.search(r'</helmet>(.*?)</x-dc>', H, re.S).group(1); p = B + f'work/t91_{n}'
    open(p + '.html', 'w').write('<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Hand trial, German list</title>' + hel + '<style>@page{size:A4;margin:0}html,body{height:1122px;overflow:hidden;-webkit-print-color-adjust:exact;print-color-adjust:exact}</style></head><body>' + body + '<script>var r=document.body.firstElementChild,b=0;[...r.children].forEach(function(c){b=Math.max(b,c.getBoundingClientRect().bottom)});document.documentElement.setAttribute("data-bottom",b)</script></body></html>')
    c = ['google-chrome', '--headless=new', '--no-sandbox', '--disable-gpu', '--window-size=794,1123', '--virtual-time-budget=8000']; u = 'file://' + p + '.html'
    print(n, 'content ends at px', re.search(r'data-bottom="([\d.]+)"', subprocess.run(c + ['--dump-dom', u], capture_output=True, text=True).stdout).group(1), 'of 1123'); subprocess.run(c + ['--no-pdf-header-footer', '--print-to-pdf=' + p + '.pdf', u], capture_output=True); pdfs.append(p + '.pdf')
subprocess.run(['pdfunite', *pdfs, B + 'Hand_trial_sheet_German.pdf'], check=True); [print(x) for x in ex]
