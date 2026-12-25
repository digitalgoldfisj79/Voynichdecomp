"""T91: reads the printed German sheet only, checks it against the frozen build, then works it 500 times with simulated dice and reads back by the printed rule."""
import re, html, random, pickle, collections
B = '/home/claude/fresh_20261223/'; A, K = (open(B + f'handtrial_de/project/{n}.dc.html').read() for n in ('Main', 'Back')); l1, l2, u2, fx, PL, CN = pickle.load(open(B + 'work/t90_tables_herbalA.pkl', 'rb'))
strip = lambda c: html.unescape(re.sub('<[^>]+>', '', c)).strip(); cells = lambda r: re.findall(r'<t[hd][^>]*>(.*?)</t[hd]>', r, re.S); tabs = lambda h: [[cells(r) for r in re.findall(r'<tr.*?</tr>', t, re.S)] for t in re.findall(r'<table.*?</table>', h, re.S)]
TA, TB = tabs(A), tabs(K); word = lambda c: strip(re.sub(r'<(span|i) class="g2".*?</\1>', '', c)); L, U, W = {}, {}, {}
for tb in TA[1:3]:
    for r in tb[1:]:
        n, s = word(r[0]), strip(r[1])
        if len(r) == 3: W[n] = s
        else: L[n] = s; U[n] = (strip(r[2]), strip(r[3]))
for n, s in re.findall(r'<div><span style="width: 158px">(.*?)</span><b>([a-z]+)</b></div>', K): L[word(n)] = s; U[word(n)] = ('', '')
assert len(L) + len(W) == 104 and set(L.values()) == set(l1.values()) and sorted(W.values()) == sorted(fx.values()); SH = lambda s, y: (u2[(s, y)] or '–') if (s, y) in u2 else ''
assert all(U[n] == (SH(s, True), SH(s, False)) for n, s in L.items()) and sum(bool(x) for u in U.values() for x in u) == len(u2)
key = ['y', 'n', 'r', 'l', 'other', 'line', 'para']; F = {}
for i, r in enumerate(TB[0][1:]):
    k, q = key[i // 2], 'e' if i % 2 == 0 else 'rest'; v = ['' if strip(x) == '–' else strip(x) for x in r[2:]]; assert v == [l2[(k, q)][(t,)] for t in range(2, 13)]; F[(k, q)] = v
P = [strip(r[1]).split(', ') for r in TB[1][1:5]]; print('sheet matches the build: 104 words,', sum(bool(x) for u in U.values() for x in u), 'usual fronts, 14 table-2 rows; passage', [len(x) for x in P], 'all listed', all(w in L or w in W for l in P for w in l), '| whole', W)
inv = {s: n for n, s in L.items()}; iw = {s: n for n, s in W.items()}
def read(v):
    if v in iw: return iw[v]
    m = max([x.end() for x in re.finditer(r'ch|sh|k|t|p|f', v)], default=0); return inv.get(v[next(i for i in range(m, len(v)) if v[i] in 'aoey'):])
ok = n = 0; c = collections.Counter(); look = 0
for sd in range(500):
    R = random.Random(sd)
    for a, line in enumerate(P):
        prev = pf = None
        for i, w in enumerate(line):
            n += 1
            if w in W: v = W[w]; pf = 'd' if v == 'daiin' else None; c['whole'] += 1
            else:
                s = L[w]; q = 'e' if s[0] == 'e' else 'rest'; rw = ('para' if a == 0 else 'line') if i == 0 else (prev[-1] if prev[-1] in 'ynrl' else 'other')
                while True:
                    d = (R.randint(1, 6), R.randint(1, 6)); t2 = F[(rw, q)][sum(d) - 2]; u = U[w][0 if i and prev.endswith('y') else 1] if i else ''
                    if i and d[0] == d[1] <= 3 and pf is not None: fr, k = pf, 'repeat'
                    elif i and d[0] >= 5 and u: fr, k = u.replace('–', ''), 'usual'
                    elif i and d[0] <= 3 and d[1] == 6 and pf: fr, k = t2 + pf, 'double'
                    else: fr, k = t2, 'line start' if i == 0 else 'table 2'
                    v = fr + s
                    if v not in iw: break
                    c['thrown again'] += 1
                c[k] += 1; pf = fr
            ok += read(v) == w; prev = v
print('read back by the printed rule:', ok, 'of', n, '|', {k: f'{v/n:.1%}' for k, v in c.items()})
ex = [[strip(x) for x in r] for r in TA[0][1:]]; print('worked example reads back:', [read(r[-1]) == r[0] for r in ex])
