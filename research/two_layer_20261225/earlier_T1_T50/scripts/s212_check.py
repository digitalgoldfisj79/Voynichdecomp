"""T33 check with separate code and a separate estimator: reads ZL3b and the space table afresh; no ridge, no scores.
weight = projection of (share of each two-glyph opening after these spaces - ordinary share) on (share at line starts - ordinary share), each two-glyph opening weighted by 1 / pooled share; pages resampled.  Same for two-glyph endings and line ends.
Usage: python3 s212_check.py"""
import re, pickle, collections, json, numpy as np
A = re.compile(r'c[ktpf]h|ch|sh|[a-z]'); W = '/home/claude/work/'
rows = pickle.load(open(W + 's76_breaks.pkl', 'rb'))['rows']; mk = pickle.load(open(W + 's76_mymarks.pkl', 'rb'))
herbal = set(); txt = collections.defaultdict(list); H = {}
for l in open('/home/claude/ext2/voynich-units/data/voynich-units/ZL3b.txt', encoding='utf-8', errors='replace'):
    m = re.match(r'<(f\w+)>\s+<!(.*)>', l)
    if m: H[m.group(1)] = dict(re.findall(r'\$(\w)=(\S)', m.group(2).replace('>', ' '))); continue
    m = re.match(r'<(f\w+)\.(\w+),.P\w>\s+(.*)', l)
    if m: txt[m.group(1)].append((m.group(2), m.group(3)))
want = json.load(open(W + 'T33_pages.json')) if False else None
def words(t):
    """vords and, for each gap, whether a drawing sits in it"""
    t = re.sub(r'<!.*?>', '', t); t = t.replace('<->', ' # ').replace('<~>', ' # '); t = re.sub(r'<.*?>', '', t); t = re.sub(r'\[([^:\]]*):[^\]]*\]', r'\1', t); t = re.sub(r'\{([^}]*)\}', lambda m: re.sub('[^a-z]', '', m.group(1)), t); t = re.sub(r"@\d+;?", '?', t); w, draw, pend = [], [], False
    for x in re.split(r'[.,\s]+', t):
        if x == '#': pend = True; continue
        x = re.sub('[^a-z]', '', x)
        if not x: continue
        if w: draw.append(pend)
        w.append(x); pend = False
    return w, draw
def study(pages, seed=1):
    by = collections.defaultdict(dict)
    for r in rows:
        if r['f'] in pages and 'P' in r['u']: by[(r['f'], r['ln'])][r['i']] = r
    S = []; bad = 0
    for p in pages:
        for ln, t in txt[p]:
            b = by.get((p, int(ln) if ln.isdigit() else ln)); w, d = words(t)
            if not b: continue
            n = len(b)
            if len(w) != n + 1: bad += 1; continue
            if '<%>' not in t: S.append((p, 'start', None, w[0], None))
            if '<$>' not in t: S.append((p, 'end', w[-1], None, None))
            for i in range(1, n - 1):
                r = b[i]
                if r['kind'] == 0 and mk.get((p, r['ln'], i)) == 1 and re.fullmatch('[a-z]+', r['L']) and re.fullmatch('[a-z]+', r['R']): S.append((p, 'draw' if d[i] else 'in', r['L'], r['R'], min(r['w'], 3)))
    I = [s for s in S if s[1] == 'in']; y = np.array([s[4] for s in I]); e = y - np.median(y); cats = [[s[0] for s in I], [A.findall(s[2])[-1] for s in I], [A.findall(s[3])[0] for s in I]]
    for _ in range(12):
        for c in cats: g = collections.defaultdict(list); [g[k].append(j) for j, k in enumerate(c)]; [e.__setitem__(v, e[v] - np.median(e[v])) for v in g.values()]
    top = e >= np.quantile(e, .8); rg = np.random.default_rng(seed); P = sorted(pages); pi = {p: k for k, p in enumerate(P)}; out = {}
    for side, ref in (('after', 'start'), ('before', 'end')):
        f = (lambda s: tuple(A.findall(s[3])[:2])) if side == 'after' else (lambda s: tuple(A.findall(s[2])[-2:]))
        grp = {'ordinary': [s for s, t in zip(I, top) if not t], 'wide': [s for s, t in zip(I, top) if t], 'draw': [s for s in S if s[1] == 'draw'], 'edge': [s for s in S if s[1] == ref]}; c = collections.Counter(f(s) for k in ('ordinary', 'edge') for s in grp[k]); ks = [k for k, n in c.items() if n >= 10]; ix = {k: j for j, k in enumerate(ks)}; C = {}
        for k, v in grp.items():
            M = np.zeros((len(P), len(ks) + 1)); [M.__setitem__((pi[s[0]], ix.get(f(s), len(ks))), M[pi[s[0]], ix.get(f(s), len(ks))] + 1) for s in v]; C[k] = M
        def wt(sel, k):
            q = {a: C[a][sel].sum(0) / C[a][sel].sum() for a in ('ordinary', 'edge', k)}; d = q['edge'] - q['ordinary']; v = (q['edge'] + q['ordinary']) / 2 + 1e-4; return ((q[k] - q['ordinary']) * d / v).sum() / (d * d / v).sum()
        al = np.arange(len(P)); B = rg.integers(0, len(P), (1000, len(P)))
        for k in ('wide', 'draw'): b = np.array([wt(s, k) for s in B]); out[f'{side} {k}'] = [float(wt(al, k)), float(b.std()), *map(float, np.quantile(b, [.025, .975])), len(grp[k])]
    return out, len(I), int(sum(s[1] == 'draw' for s in S)), bad
if __name__ == '__main__':
    pages = {'herbal A': pickle.load(open(W + 'T33_herbal_pages.pkl', 'rb')), 'hands 2 and 3': {p for p, h in H.items() if h.get('H') in ('2', '3') and h.get('L') == 'B'}}; OUT = {}
    for nm, P in pages.items():
        o, n, d, bad = study(P); OUT[nm] = o; print(f'{nm}: {n} spaces inside lines, {d} at drawings taken out, {bad} lines not matched'); [print(f'   vord {k:14s} {v[0]:+.2f} (SE {v[1]:.2f}; 95% {v[2]:+.2f} to {v[3]:+.2f}; {v[4]})') for k, v in o.items()]
    json.dump(OUT, open(W + 'T33_check.json', 'w'), indent=1)
