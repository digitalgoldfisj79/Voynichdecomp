"""Writes the two-sided sheet (Main = front, Back = back) from work/t75_sheet.json, and a worked example made by the T74 rules."""
import json, html, sys
exec(open('/home/claude/fresh_20261223/scripts/t74_two_cols.py').read().split("os.makedirs(BASE + 'work/t74_txt'")[0])
D = json.load(open(BASE + 'work/t75_sheet.json')); IT = {x[0]: x for x in D['top'] + D['rest']}; F = D['fronts']
def tab(row, sign, t): return F[f"{row}|{'e' if sign[0] == 'e' else 'rest'}"][t - 2]
def row_after(w): e = glyphs(w)[-1]; return e if e in ('y', 'n', 'r', 'l') else 'other'
ex, prev, pf = [], None, None
for i, (word, d) in enumerate([('root', (3, 4)), ('cook', (5, 2)), ('drink', (1, 6)), ('leaf', (2, 2)), ('heat', (6, 3)), ('seed', (4, 1))]):
    nm, s, uy, uo = IT[word]; t = sum(d)
    if i == 0: fr = tab('line', s, t); how = f'first vord: New line row, total {t}'
    elif d[0] == d[1] and d[0] <= 3: fr = pf; how = 'low double: same front again'
    elif d[0] >= 5:
        u = uy if prev.endswith('y') else uo; col = 'after y' if prev.endswith('y') else 'after other'
        if u: fr = u; how = f'first die {d[0]}: usual front, {col}'
        else: fr = tab(row_after(prev), s, t); how = f'first die {d[0]}: usual front ({col}) blank, so table 2 at {t}'
    elif d[0] <= 3 and d[1] == 6: f1 = tab(row_after(prev), s, t); fr = f1 + pf; how = f'{d[0]} and 6: table 2 at {t} gives {f1 or "–"}, then last front {pf}'
    else: fr = tab(row_after(prev), s, t); how = f'table 2, row {row_after(prev)}, total {t}'
    w = fr + s; assert split(w) == (fr, s), w; ex.append((word, f'{d[0]} + {d[1]}', how, fr or '–', s, w)); prev, pf = w, fr
print(ex)
HEAD = '''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title}</title>
<script src="./support.js"></script>
</head>
<body>
<x-dc>
<helmet>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@400;600;700&display=swap">
<style>
body{{margin:0;background:#fff}}
a{{color:#1a1a1a}}a:hover{{color:#444}}
h2{{margin:0 0 5px;font-size:16px;line-height:20px;font-weight:700}}
.t{{width:100%;border-collapse:separate;border-spacing:0;overflow:clip;font-size:14px;line-height:18px}}
.t th,.t td{{padding:2px 5px;text-align:left;white-space:nowrap;border-bottom:1px solid #cfcfcf}}
.t td{{font-weight:600}}
.t thead th{{border-bottom:2px solid #1a1a1a}}
.t .g th,.t .g td{{background:#ececec}}
.list{{display:grid;grid-auto-flow:column;grid-template-columns:repeat(4,minmax(0,1fr));font-size:13.5px;line-height:17px}}
.list div{{white-space:nowrap}}
.list span{{display:inline-block;width:88px}}
ol{{margin:0;padding-left:20px}}
li{{margin-bottom:4px}}
</style>
</helmet>
<div style="width: 794px; height: 1123px; box-sizing: border-box; padding: 44px 48px; background: #ffffff; color: #1a1a1a; font-family: 'Source Sans 3', 'Helvetica Neue', Arial, sans-serif; font-size: 14.5px; line-height: 19px; display: flex; flex-direction: column; gap: 16px">
'''
TAIL = '''</div>
</x-dc>
<script type="text/x-dc" data-dc-script data-props='{"$preview":{"width":794,"height":1123}}'>
class Component extends DCLogic {
renderVals() {
return {};
}
}
</script>
</body>
</html>
'''
e = html.escape
top = ''.join(f'<tr><th scope="row" style="font-weight: 400">{e(n)}</th><td>{e(s)}</td><td>{e(a) or "<br>"}</td><td>{e(b) or "<br>"}</td></tr>' for n, s, a, b in D['top'])
rest = ''.join(f'<div><span>{e(n)}</span><b>{e(s)}</b></div>' for n, s, a, b in D['rest'])
exr = ''.join(f'<tr><th scope="row" style="font-weight: 400">{e(a)}</th><td style="font-weight: 400">{e(b)}</td><td style="font-weight: 400; white-space: normal">{e(c)}</td><td>{e(d)}</td><td>{e(f)}</td><td>{e(g)}</td></tr>' for a, b, c, d, f, g in ex)
front = HEAD.format(title='Two tables, two dice: front') + f'''<div style="display: flex; justify-content: space-between; align-items: baseline; border-bottom: 2px solid #1a1a1a; padding-bottom: 5px">
<h1 style="margin: 0; font-size: 26px; line-height: 30px; font-weight: 700">Two tables, two dice</h1>
<div style="font-size: 13px">Side 1 of 2. You need two dice, a pen, a clock and a blank sheet.</div>
</div>
<div>
<h2>Writing one vord</h2>
<ol>
<li>Find the next word in <b>table 1</b>. Its bold letters are its <b>sign</b>.</li>
<li><b>First vord of a line:</b> throw, add the dice, and read <b>table 2</b> (side 2) in the New line or New paragraph row.</li>
<li><b>Any other vord:</b> throw and look at the dice.
<div style="margin: 3px 0 0 4px">1-1, 2-2 or 3-3: use the same front as the last vord.<br>First die 5 or 6: use the item’s <b>usual front</b> in table 1, the “after y” column if the last vord ended in y, otherwise “after other”. Blank: read table 2.<br>1-6, 2-6 or 3-6: read table 2, then write the last front again after it.<br>Anything else: read table 2 on the total.</div></li>
<li>Write front and sign together as one vord. A dash means no front.</li>
</ol>
</div>
<div>
<h2>Worked example, one line</h2>
<table class="t">
<thead><tr><th scope="col" style="width: 11%">Word</th><th scope="col" style="width: 10%">Dice</th><th scope="col" style="width: 47%">Why</th><th scope="col" style="width: 10%">Front</th><th scope="col" style="width: 9%">Sign</th><th scope="col" style="width: 13%">Write</th></tr></thead>
<tbody>{exr}</tbody>
</table>
</div>
<div style="display: grid; grid-template-columns: 290px minmax(0, 1fr); gap: 24px">
<div>
<h2>Table 1: the 20 commonest</h2>
<table class="t">
<thead><tr><th scope="col" style="width: 34%">Word</th><th scope="col" style="width: 22%">Sign</th><th scope="col" style="width: 22%">Usual after y</th><th scope="col" style="width: 22%">Usual after other</th></tr></thead>
<tbody>{top}</tbody>
</table>
</div>
<div style="display: flex; flex-direction: column; gap: 14px; padding-top: 25px">
<div><b>The other 84 items</b> have no usual front. They are on side 2, under the passage.</div>
<div><b>To read a vord back:</b> strike out everything up to its last k, t, p, f, ch or sh, then on to the next a, o, e or y. What is left is the sign.</div>
<div><b>What to time:</b> each line of the passage on side 2. Line 5 is a plain copy of your own line 4, to show how much of the time is just the writing.</div>
<div style="font-size: 13px; color: #444">Dealt from counts of the Herbal B pages to test whether a scribe can work this easily. Not a reading of the manuscript.</div>
</div>
</div>
''' + TAIL
key = ['y', 'n', 'r', 'l', 'other', 'line', 'para']; lab = {'y': 'in y', 'n': 'in n', 'r': 'in r', 'l': 'in l', 'other': 'in anything else', 'line': 'New line', 'para': 'New paragraph'}
t2 = ''
for i, k in enumerate(key):
    for j, q in enumerate(('e', 'rest')):
        cells = ''.join(f'<td>{e(v) or "–"}</td>' for v in F[f'{k}|{q}']); t2 += f'<tr{" class=\"g\"" if i % 2 == 0 else ""}><th scope="row">{lab[k] if j == 0 else "<br>"}</th><th scope="row">{"with e" if q == "e" else "other"}</th>{cells}</tr>'
P = D['passage']; lines = [P[i:i + 9] for i in range(0, 36, 9)]
pas = ''.join(f'<tr><th scope="row">{n + 1}</th><td style="font-weight: 400">{e(", ".join(l))}</td><td><br></td></tr>' for n, l in enumerate(lines)) + '<tr><th scope="row">5</th><td style="font-weight: 400">No dice: just copy out your own line 4 again</td><td><br></td></tr>'
back = HEAD.format(title='Two tables, two dice: back') + f'''<div style="display: flex; justify-content: space-between; align-items: baseline; border-bottom: 2px solid #1a1a1a; padding-bottom: 5px">
<h1 style="margin: 0; font-size: 26px; line-height: 30px; font-weight: 700">Two tables, two dice</h1>
<div style="font-size: 13px">Side 2 of 2</div>
</div>
<div>
<h2>Table 2: the fronts. Row for the last letter of the last vord; upper line if the sign starts with e. Read across to the total.</h2>
<table class="t" style="font-size: 13.5px">
<thead><tr><th scope="col" style="width: 15%">Last vord ended</th><th scope="col" style="width: 9%">Sign starts</th>{"".join(f'<th scope="col" style="width: 6.9%">{t}</th>' for t in range(2, 13))}</tr></thead>
<tbody>{t2}</tbody>
</table>
</div>
<div>
<h2>The passage: Rose, from a medieval verse herbal. Time each line.</h2>
<table class="t">
<thead><tr><th scope="col" style="width: 6%">Line</th><th scope="col" style="width: 79%">Words, in order (line 1 starts a new paragraph)</th><th scope="col" style="width: 15%">Min : sec</th></tr></thead>
<tbody>{pas}</tbody>
</table>
</div>
<div>
<h2>Table 1: the other 84 items (no usual fronts)</h2>
<div class="list" style="grid-template-rows: repeat(17, auto); grid-template-columns: repeat(5, minmax(0, 1fr)); line-height: 16px">{rest}</div>
</div>
''' + TAIL
open(BASE + 'handtrial/project/Main.dc.html', 'w').write(front); open(BASE + 'handtrial/project/Back.dc.html', 'w').write(back)
c = json.load(open(BASE + 'handtrial/project/canvas.json')); c['boards']['Main.dc.html']['title'] = 'Side 1 (A4)'; c['boards']['Back.dc.html'] = {'x': 874, 'y': 0, 'w': 794, 'h': 1123, 'title': 'Side 2 (A4)', 'print': 'fixed', 'paper': 'a4'}; c['order'] = ['Main.dc.html', 'Back.dc.html']; c['launch'] = {'view': 'canvas'}
json.dump(c, open(BASE + 'handtrial/project/canvas.json', 'w'))
