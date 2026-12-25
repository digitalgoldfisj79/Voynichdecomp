"""Reads the printed sheet only, checks it against the build tables, then simulates a scribe from it and reads back by the printed rule."""
import re, json, html, random, sys
exec(open('/home/claude/fresh_20261223/scripts/t74_two_cols.py').read().split("os.makedirs(BASE + 'work/t74_txt'")[0])
A = open(BASE + 'handtrial/project/Main.dc.html').read(); B = open(BASE + 'handtrial/project/Back.dc.html').read()
cells = lambda r: [html.unescape(re.sub('<[^>]+>', '', c)).strip() for c in re.findall(r'<t[hd][^>]*>(.*?)</t[hd]>', r)]
tabs = lambda h: [[cells(r) for r in re.findall(r'<tr.*?</tr>', t, flags=re.S)] for t in re.findall(r'<table.*?</table>', h, flags=re.S)]
TA, TB = tabs(A), tabs(B)
L = {}; U = {}
for r in TA[1][1:]: L[r[0]] = r[1]; U[r[1]] = (r[2], r[3])
for n, s in re.findall(r'<div><span>([^<]+)</span><b>([a-z]+)</b></div>', A + B): L[html.unescape(n)] = s; U[s] = ('', '')
l1, l2, u2, nu = leaves10(S['A'], PL, 5, 6, 2)
assert len(L) == 104 and set(L.values()) == set(l1.values()); assert all(U[s] == (u2.get((s, True), ''), u2.get((s, False), '')) for s in l1.values())
key = ['y', 'n', 'r', 'l', 'other', 'line', 'para']; F = {}
for i, r in enumerate(TB[0][1:]):
    k = key[i // 2]; q = 'e' if i % 2 == 0 else 'rest'; v = ['' if x == '–' else x for x in r[2:]]; assert v == [l2[(k, q)][(t,)] for t in range(2, 13)], (k, q); F[(k, q)] = v
words = [w for r in TB[1][1:5] for w in r[1].split(', ')]; print('sheet matches build: 104 items, 14 usual fronts, 14 table-2 rows; passage', len(words), 'words')
inv = {s: n for n, s in L.items()}
def back_(v):
    m = max([x.end() for x in re.finditer(r'ch|sh|k|t|p|f', v)], default=0); return v[next(i for i in range(m, len(v)) if v[i] in 'aoey'):]
ok = n = 0; kinds = collections.Counter()
for sd in range(500):
    R = random.Random(sd)
    for a in range(4):
        prev = pf = None
        for i, w in enumerate(words[9 * a: 9 * a + 9]):
            s = L[w]; q = 'e' if s[0] == 'e' else 'rest'; d = (R.randint(1, 6), R.randint(1, 6)); t = d[0] + d[1]; rw = ('para' if a == 0 else 'line') if i == 0 else (prev[-1] if prev[-1] in 'ynrl' else 'other')
            if i == 0: fr = F[(rw, q)][t - 2]; kinds['line start'] += 1
            elif d[0] == d[1] <= 3: fr = pf; kinds['repeat'] += 1
            elif d[0] >= 5 and U[s][0 if prev.endswith('y') else 1]: fr = U[s][0 if prev.endswith('y') else 1]; kinds['usual'] += 1
            elif d[0] <= 3 and d[1] == 6: fr = F[(rw, q)][t - 2] + pf; kinds['double'] += 1
            else: fr = F[(rw, q)][t - 2]; kinds['table 2'] += 1
            v = fr + s; n += 1; ok += inv.get(back_(v)) == w; prev, pf = v, fr
print('read back by the printed rule:', ok, 'of', n, '|', dict(kinds))
