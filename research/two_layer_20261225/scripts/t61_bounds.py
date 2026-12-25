import sys; sys.argv = ['x', 'none']
exec(open('/home/claude/fresh_20261223/scripts/t61_run.py').read().split("\nout = {}")[0])
rng = random.Random(6162); out = {}
for g in GR:
    lab = first(g); T = [w for l in TX[g] for w in l if ok(w)]; n = len(lab); res = {}
    def pool(key, types=False):
        d = collections.defaultdict(list)
        for w in (sorted(set(T)) if types else T): d[key(w)].append(w)
        return d
    k1 = lambda w: glyphs(w)[0]; k2 = lambda w: tuple(glyphs(w)[:2]); nul = [auc1(lab, [rng.choice(T) for _ in lab], i, True) for i in range(30)]; ns = float(np.std(nul, ddof=1)); bar = float(np.percentile(nul, 95)); line = f"{g:8s} n {n} (null SD {ns:.3f}, 95% point {bar:.3f})"
    for nm, d, k in (('as text', None, None), ('b1 same first glyph', pool(k1), k1), ('b2 same first two', pool(k2), k2), ('b3 same first glyph, rare as likely', pool(k1, True), k1)):
        a = []
        for i in range(20):
            use = [w for w in lab if d is None or len(d[k(w)]) >= 3]; a.append(auc1(use, [rng.choice(T if d is None else d[k(w)]) for w in use], i))
        res[nm] = a; line += f" | {nm} {np.mean(a):.3f}"
    top = {s for s, _ in collections.Counter(split(w)[1] for w in T if split(w)[1]).most_common(15)}; d = pool(k1); use = [w for w in lab if d[k1(w)]]; o = np.mean([split(w)[1] in top for w in use]); s = [np.mean([split(rng.choice(d[k1(w)]))[1] in top for w in use]) for _ in range(500)]
    res['b4'] = (float(o), float(np.mean(s)), float(np.std(s, ddof=1))); print(line + f"\n         b4 common signs: labels {o:.1%}, matched text {np.mean(s):.1%} (SD {np.std(s, ddof=1):.1%}, ratio {(o - np.mean(s)) / np.std(s, ddof=1):+.1f})", flush=True); out[g] = res
c = [x[4][0] for x in GR['pharma'] if x[3] == 'Lc' and ok(x[4][0])]; f = [x[4][0] for x in GR['pharma'] if x[3] == 'Lf' and ok(x[4][0])]
pr = lambda v: f"n {len(v)}, opens o {np.mean([w[0] == 'o' for w in v]):.0%}, front ok/ot {np.mean([split(w)[0] in ('ok', 'ot') for w in v]):.0%}, glyphs {np.mean([len(glyphs(w)) for w in v]):.2f}, different {len(set(v)) / len(v):.2f}"
gp = [np.mean([len(glyphs(w)) for w in q[:len(c)]]) - np.mean([len(glyphs(w)) for w in q[len(c):]]) for q in (rng.sample(c + f, len(c + f)) for _ in range(5000))]; dl = np.mean([len(glyphs(w)) for w in c]) - np.mean([len(glyphs(w)) for w in f])
print('b5 containers:', pr(c), '\n   fragments: ', pr(f), f"\n   length difference {dl:+.2f} glyphs, null SD {np.std(gp):.2f}, ratio {dl / np.std(gp):+.1f} |", collections.Counter(split(w)[0] for w in c).most_common(6), collections.Counter(split(w)[0] for w in f).most_common(8))
S = collections.Counter(split(w)[1] for w in first('pharma')); A_ = collections.Counter(split(w)[1] for w, v in list(AT.items()) + list(BT.items()) for _ in range(v)); print('b6 pharma labels: different signs', len(S), 'of', sum(S.values()), '| used once', sum(v == 1 for v in S.values()), '| label vords whose sign is found in paragraph text anywhere', f"{sum(v for s, v in S.items() if A_[s]) / sum(S.values()):.0%}", '| commonest', S.most_common(10))
m = sum(len(l) for l in TX['pharma']); Tp = [w for l in TX['pharma'] for w in l if ok(w)]; print('same number of pharma text vords: different signs', np.mean([len({split(w)[1] for w in rng.sample(Tp, 224)}) for _ in range(200)]))
pickle.dump(out, open('/home/claude/fresh_20261223/work/t61_bounds.pkl', 'wb'))
