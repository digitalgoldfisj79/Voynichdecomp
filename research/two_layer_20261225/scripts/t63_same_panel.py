import sys, io, contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(open('/home/claude/fresh_20261223/scripts/t62_okot.py').read())
rng = random.Random(6363); Q = {}
for ln in open(F, encoding='latin-1').read().splitlines():
    m = re.match(r'<(f\w+)>\s+<!(.*)>', ln)
    if m: h = dict(re.findall(r'\$(\w)=(\w+)', m.group(2))); Q[m.group(1)] = (h.get('Q'), h.get('B'))
lab = collections.defaultdict(list); sub = collections.defaultdict(collections.Counter)
for f, I, Lg, t, ws in L:
    if ok(ws[0]): lab[f].append(ws[0]); sub[f][t] += 1
other = {f: [w for lo in p['loci'] if lo['type'] != 'L' for s in lo['segs'] for x in s for w in x.split(',') if w and ok(w)] for f, p in P.items()}
def sec(f): return {'Z': 'zodiac', 'B': 'bathing', 'P': 'pharma', 'A': 'astronomy', 'C': 'Rosettes' if f.startswith('fRos') or f.startswith('f85v') or f.startswith('f86v') else 'cosmology'}.get(P[f]['I'], P[f]['I'])
R = collections.defaultdict(list)
for f, ls in lab.items():
    if len(ls) < 5: continue
    by = collections.defaultdict(list); [by[min(len(glyphs(w)), 8)].append(w) for w in other[f]]; use = [w for w in ls if len(by[min(len(glyphs(w)), 8)]) >= 3]
    if len(use) < 3: R[sec(f)].append((f, len(ls), 0, None, None, None, None)); continue
    a = np.mean([op(w) in ('ok', 'ot') for w in use]); b = np.mean([np.mean([op(x) in ('ok', 'ot') for x in by[min(len(glyphs(w)), 8)]]) for w in use]); c = np.mean([op(w) is not None for w in use]); d = np.mean([np.mean([op(x) is not None for x in by[min(len(glyphs(w)), 8)]]) for w in use]); R[sec(f)].append((f, len(ls), len(use), a, b, c, d))
print('labels against other writing on the same panel, matched for length in glyphs; panels with 5 or more labels')
for s, v in R.items():
    u = [x for x in v if x[2]]; n = np.array([x[2] for x in u]); e = np.array([x[3] - x[4] for x in u]); g = np.array([x[5] - x[6] for x in u])
    if not len(u): print(s, 'no panel can be matched', [(x[0], x[1]) for x in v]); continue
    bs = [rng.choices(range(len(u)), k=len(u)) for _ in range(4000)]; se = lambda z: np.std([np.average(z[i], weights=n[i]) for i in bs], ddof=1) if len(u) > 1 else float('nan'); E, G = np.average(e, weights=n), np.average(g, weights=n); sh = collections.defaultdict(list); [sh[Q[x[0]]].append((x[3] - x[4], x[2])) for x in u]
    print(f"{s:10s} {len(u)} panels on {len(sh)} sheets, {n.sum()} labels: ok/ot labels {np.average([x[3] for x in u], weights=n):.0%} other {np.average([x[4] for x in u], weights=n):.0%} excess {E:+.1%} (SE {se(e):.1%}, ratio {E/se(e):+.1f}; {sum(e > 0)} of {len(u)} panels positive) | with q- forms {G:+.1%} (SE {se(g):.1%}, ratio {G/se(g):+.1f}) | by sheet {[f'{np.average([a for a, _ in z], weights=[b for _, b in z]):+.0%}' for z in sh.values()]}")
    if s in ('astronomy', 'Rosettes', 'cosmology'): print('            ', [(x[0], x[2], f'{x[3]:.0%} v {x[4]:.0%}', dict(sub[x[0]])) for x in u])
