import sys; sys.argv = ['x', 'none']
exec(open('/home/claude/fresh_20261223/scripts/t61_run.py').read().split("\nout = {}")[0])
rng = random.Random(6262)
def op(w):
    g = glyphs(w); q = g[0] == 'q'; h = g[1:] if q else g
    if len(h) > 1 and h[0] == 'o' and h[1] in ('k', 't'): return ('q' if q else '') + 'o' + h[1]
    return None
def byfolio(sel, types):
    d = {}
    for f, p in P.items():
        if sel(p):
            ws = [w for lo in p['loci'] if lo['type'] in types for s in lo['segs'] for x in s for w in x.split(',') if w and ok(w)]
            if ws: d[f] = ws
    return d
TF = {'zodiac': byfolio(lambda p: p['I'] == 'Z', 'C'), 'bathing': byfolio(lambda p: p['I'] == 'B', 'P'), 'stars': byfolio(lambda p: p['I'] == 'H' and p['L'] == 'A', 'P'), 'pharma': byfolio(lambda p: p['I'] == 'P', 'P')}
LF = {g: collections.defaultdict(list) for g in GR}
for g in GR:
    for x in GR[g]:
        if ok(x[4][0]): LF[g][x[0]].append(x[4][0])
def sh(d, keys, pages=None): ws = [w for f in (pages or d) for w in d[f]]; return sum(op(w) in keys for w in ws) / len(ws)
def se(d, keys): v = [sh(d, keys, rng.choices(list(d), k=len(d))) for _ in range(1000)]; return float(np.std(v, ddof=1))
ALL = ('ok', 'ot', 'qok', 'qot'); out = {}
for g in GR:
    a, b = sh(LF[g], ALL), sh(TF[g], ALL); s = (se(LF[g], ALL) ** 2 + se(TF[g], ALL) ** 2) ** .5; l = collections.Counter(op(w) for f in LF[g] for w in LF[g][f]); t = collections.Counter(op(w) for f in TF[g] for w in TF[g][f]); nl, nt = sum(l.values()), sum(t.values())
    kt = lambda c: (c['ok'] + c['qok']) / max(1, sum(c[k] for k in ALL)); ksd = [np.mean([rng.random() < kt(t) for _ in range(sum(l[k] for k in ALL))]) for _ in range(2000)]
    print(f"{g:8s} labels {nl} on {len(LF[g])} pages: ok {l['ok']/nl:.0%} ot {l['ot']/nl:.0%} qok {l['qok']/nl:.0%} qot {l['qot']/nl:.0%} | text {nt}: ok {t['ok']/nt:.0%} ot {t['ot']/nt:.0%} qok {t['qok']/nt:.0%} qot {t['qot']/nt:.0%}\n         all four together: labels {a:.1%}, text {b:.1%}, difference {a-b:+.1%} (SE {s:.1%}, ratio {(a-b)/s:+.1f}), times {a/b:.1f} | k share: labels {kt(l):.0%}, text {kt(t):.0%} (SD {np.std(ksd):.0%}, ratio {(kt(l)-kt(t))/np.std(ksd):+.1f})")
    out[g] = dict(labels=dict(l), text=dict(t), diff=a - b, se=s, k=(kt(l), kt(t)))
    # free choice: remainders after both
    for nm, W in (('labels', [w for f in LF[g] for w in LF[g][f]]), ('text', [w for f in TF[g] for w in TF[g][f]])):
        X = [(op(w), ''.join(glyphs(w)[2:])) for w in W if op(w) in ('ok', 'ot')]; X = [x for x in X if x[1]]
        def both(X): d = collections.defaultdict(set); [d[r].add(o) for o, r in X]; return sum(len(v) == 2 for v in d.values())
        o = both(X); n0 = []
        for _ in range(2000): k = rng.sample([x[0] for x in X], len(X)); n0.append(both(list(zip(k, [x[1] for x in X]))))
        sd = np.std(n0, ddof=1); rep = sum(v > 1 for v in collections.Counter(r for _, r in X).values())
        print(f"         ok/ot free? {nm}: {len(X)} vords, {rep} remainders seen twice or more, {o} after both; shuffled {np.mean(n0):.1f} (SD {sd:.1f}, ratio {(o-np.mean(n0))/sd if sd else 0:+.1f})"); out[g]['free_' + nm] = (len(X), rep, o, float(np.mean(n0)), float(sd))
# strip ok/ot: is the rest like text?
print('\nlabels with ok-/ot- taken off, most common remainders:'); 
for g in GR: c = collections.Counter(''.join(glyphs(w)[2:]) for f in LF[g] for w in LF[g][f] if op(w) in ('ok', 'ot')); print(f"  {g}: {c.most_common(14)}")
R = collections.Counter(''.join(glyphs(w)[2:]) for g in GR for f in LF[g] for w in LF[g][f] if op(w) in ('ok', 'ot')); print('labels both forms in all sections:', [(r, sum(1 for g in GR for f in LF[g] for w in LF[g][f] if w == 'ok' + r), sum(1 for g in GR for f in LF[g] for w in LF[g][f] if w == 'ot' + r)) for r, _ in R.most_common(16)])
Z = {f: collections.Counter(op(w) for w in v) for f, v in LF['zodiac'].items()}; print('zodiac page: ok, ot, all', [(f, c['ok'], c['ot'], sum(c.values())) for f, c in Z.items()])
# where text puts fresh starts
def pos(sel):
    d = collections.defaultdict(list)
    for f, p in P.items():
        if not sel(p): continue
        for lo in p['loci']:
            if lo['type'] != 'P': continue
            for si, s in enumerate(lo['segs']):
                ws = [w for x in s for w in x.split(',') if w]
                for i, w in enumerate(ws):
                    if not ok(w): continue
                    e = glyphs(ws[i - 1])[-1] if i else None; d['after a drawing' if (i == 0 and si) else ('paragraph start' if i == 0 and lo['first'] else 'line start' if i == 0 else 'after -y' if e == 'y' else 'after -n or -r' if e in 'nr' else 'after other')].append(op(w))
    return d
for nm, sel in (('language A text', lambda p: p['L'] == 'A'), ('language B text', lambda p: p['L'] == 'B')):
    d = pos(sel); print(nm); [print(f"   {k:16s} n {len(v):5d}: ok/ot {np.mean([x in ('ok', 'ot') for x in v]):.1%}, qok/qot {np.mean([x in ('qok', 'qot') for x in v]):.1%}") for k, v in d.items()]
pickle.dump(out, open('/home/claude/fresh_20261223/work/t62_okot.pkl', 'wb'))
