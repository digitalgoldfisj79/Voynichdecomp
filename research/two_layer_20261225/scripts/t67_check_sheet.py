"""Reads the sheet itself (not the build) and checks every cell, the example, the passage; then writes the passage from the sheet and reads it back by the sheet's own strike-out rule."""
import re, json, html, random
D = json.load(open('/home/claude/fresh_20261223/work/t67_sheet.json')); H = open('/home/claude/fresh_20261223/handtrial/project/Main.dc.html').read()
items = re.findall(r'<div><span>([^<]+)</span><b>([a-z]+)</b></div>', H); assert [list(x) for x in items[:20]] == D['top'] and [list(x) for x in items[20:]] == D['rest']; print('list: 104 of', len(items), 'entries match')
tb = [re.findall(r'<table.*?</table>', H, flags=re.S)[k] for k in range(3)]; rows = [[html.unescape(re.sub('<[^>]+>', '', c)) for c in re.findall(r'<t[hd][^>]*>(.*?)</t[hd]>', r)] for r in re.findall(r'<tr.*?</tr>', tb[1], flags=re.S)]
key = ['y', 'n', 'r', 'l', 'other', 'line', 'para']; F = {}; bad = 0
assert rows[0][2:] == [str(i) for i in range(2, 13)]
for i, r in enumerate(rows[1:]):
    k = key[i // 2] + ('|e' if i % 2 == 0 else '|rest'); assert r[1] == ('with e' if i % 2 == 0 else 'other'); v = ['' if c == '–' else c for c in r[2:]]; bad += v != D['fronts'][k]; F[k] = v
print('fronts: 14 rows, mismatches', bad)
ps = [html.unescape(re.sub('<[^>]+>', '', c)) for r in re.findall(r'<tr.*?</tr>', tb[2], flags=re.S)[1:5] for c in re.findall(r'<td[^>]*>(.*?)</td>', r)[:1]]; words = [w for p in ps for w in p.split(', ')]; assert words == D['passage']; print('passage:', len(words), 'words match,', [len(p.split(', ')) for p in ps])
exr = [re.findall(r'<t[hd][^>]*>(.*?)</t[hd]>', r) for r in re.findall(r'<tr.*?</tr>', tb[0], flags=re.S)[1:]]; assert [[r[0], r[3], r[4]] for r in exr] == [[e[0], e[3], e[4]] for e in D['example']]; print('example matches')
L = dict(items); inv = {v: k for k, v in L.items()}; assert len(inv) == 104
def back(v):
    """the sheet's rule, on plain letters"""
    m = max([x.end() for x in re.finditer(r'ch|sh|k|t|p|f', v)], default=0); j = next(i for i in range(m, len(v)) if v[i] in 'aoey'); return v[j:]
ok = n = 0
for sd in range(500):
    R = random.Random(sd)
    for a, ln in enumerate(ps):
        prev = pf = None
        for w in ln.split(', '):
            s = L[w]; d = (R.randint(1, 6), R.randint(1, 6))
            if d[0] == d[1] <= 3 and pf is not None: f = pf
            else: f = F[('para' if a == 0 else 'line') + ('|e' if s[0] == 'e' else '|rest') if prev is None else (prev[-1] if prev[-1] in 'ynrl' else 'other') + ('|e' if s[0] == 'e' else '|rest')][sum(d) - 2]
            prev, pf = f + s, f; n += 1; ok += inv.get(back(prev)) == w
            if sd == 0: print(prev, end=' ')
        if sd == 0: print()
print('read back by the printed rule:', ok, 'of', n)
allp = sum(back(f + s) == s for k, v in F.items() for f in v for s in L.values() if (s[0] == 'e') == k.endswith('|e')); print('every front with every sign it can meet:', allp, 'of', sum(1 for k, v in F.items() for f in v for s in L.values() if (s[0] == 'e') == k.endswith('|e')))
