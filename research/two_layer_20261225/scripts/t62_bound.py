import sys, io, contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(open('/home/claude/fresh_20261223/scripts/t62_okot.py').read())
rng = random.Random(6263); NS_ = 5000
for g in GR:
    pg = {f: [op(w) for w in v if op(w) in ('ok', 'ot')] for f, v in LF[g].items()}; pg = {f: v for f, v in pg.items() if v}; al = [x for v in pg.values() for x in v]; p = np.mean([x == 'ok' for x in al])
    def spread(v): return sum(len(x) * (np.mean([y == 'ok' for y in x]) - p) ** 2 for x in v)
    def cut(s): o, j = [], 0; [o.append(s[j:(j := j + len(v))]) for v in pg.values()]; return o
    obs = spread(pg.values()); nu = [spread(cut(rng.sample(al, len(al)))) for _ in range(NS_)]
    ag = lambda vs: sum(a == b for v in vs for a, b in zip(v, v[1:])); m = sum(len(v) - 1 for v in pg.values()); a = ag(pg.values()); na = [ag([rng.sample(v, len(v)) for v in pg.values()]) for _ in range(NS_)]
    print(f"{g:8s} {len(al)} ok/ot labels, ok {p:.0%} | page spread {obs:.2f}, shuffled {np.mean(nu):.2f} (SD {np.std(nu):.2f}, ratio {(obs-np.mean(nu))/np.std(nu):+.1f}, chance {np.mean([x >= obs for x in nu]):.4f}) | neighbours agree {a}/{m}, shuffled in page {np.mean(na):.1f} (SD {np.std(na):.1f}, ratio {(a-np.mean(na))/np.std(na) if np.std(na) else 0:+.1f})")
Z = [(f, [op(w) for w in v if op(w) in ('ok', 'ot')]) for f, v in LF['zodiac'].items()]; e = [x for f, v in Z[:5] for x in v]; l = [x for f, v in Z[5:] for x in v]; d = np.mean([x == 'ok' for x in l]) - np.mean([x == 'ok' for x in e]); al = e + l; best = lambda s: max(abs(np.mean([x == 'ok' for x in s[:c]]) - np.mean([x == 'ok' for x in s[c:]])) for c in cuts)
cuts = np.cumsum([len(v) for _, v in Z])[1:-1].tolist(); nu = [best(rng.sample(al, len(al))) for _ in range(NS_)]
print(f"zodiac first five pages ({', '.join(f for f, _ in Z[:5])}): ok {e.count('ok')} ot {e.count('ot')}; the rest: ok {l.count('ok')} ot {l.count('ot')}; difference {d:.0%}; best cut anywhere {best(al):.0%}, shuffled {np.mean(nu):.0%} (SD {np.std(nu):.0%}, ratio {(best(al)-np.mean(nu))/np.std(nu):+.1f})")
T = [(f, collections.Counter(op(w) for w in v)) for f, v in TF['zodiac'].items()]; h = lambda x: (sum(c['ok'] for _, c in x), sum(c['ot'] for _, c in x)); print('ring text on the same pages, ok/ot: first five', h([x for x in T if x[0] in [f for f, _ in Z[:5]]]), 'rest', h([x for x in T if x[0] not in [f for f, _ in Z[:5]]]))
tot = collections.Counter(op(w) for g in GR for v in LF[g].values() for w in v); n = sum(tot.values()); print('all four sections:', n, dict(tot), f"ok or ot {(tot['ok'] + tot['ot']) / n:.0%}")
