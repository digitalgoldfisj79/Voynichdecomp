"""T47: where the length pairing lives. Lag-1 correlation of vord length (characters) in reading order, as written and after shuffles that keep or destroy line membership.  Usage: python3 -I s380_pairing.py"""
import os, re, json, pickle, random, numpy as np
os.chdir('/home/claude'); okw = lambda w: re.fullmatch(r'[a-z]+', w) is not None; rnd = random.Random(20261223); NS = 200
def lag1(x): x = np.asarray(x, float); return float(np.corrcoef(x[:-1], x[1:])[0, 1])
def load(f): return [[[len(w) for w in l['vords'] if okw(w)] for l in p['lines']] for p in pickle.load(open(f, 'rb'))['BUILT']]
def flat(P): return [x for pg in P for ln in pg for x in ln]
def study(P):
    base = lag1(flat(P)); out = dict(vords=len(flat(P)), lines=sum(len(pg) for pg in P), as_written=base)
    def inside():  return [[rnd.sample(ln, len(ln)) for ln in pg] for pg in P]
    def lines():   return [rnd.sample(pg, len(pg)) for pg in P]
    def page():
        Q = []
        for pg in P: w = [x for ln in pg for x in ln]; rnd.shuffle(w); it = iter(w); Q.append([[next(it) for _ in ln] for ln in pg])
        return Q
    for name, f in (('vords shuffled inside each line', inside), ('lines shuffled inside each page', lines), ('vords shuffled inside each page', page)):
        v = [lag1(flat(f())) for _ in range(NS)]; out[name] = dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)), share_kept=float(np.mean(v) / base))
    res = [x - np.mean(ln) for pg in P for ln in pg for x in ln if len(ln) > 1]; out['line means taken off'] = lag1(res)
    a, b, c, d = [], [], [], []
    for pg in P:
        for i, ln in enumerate(pg):
            a += ln[:-1]; b += ln[1:]
            if i + 1 < len(pg) and ln and pg[i + 1]: c.append(ln[-1]); d.append(pg[i + 1][0])
    out['pairs inside a line'] = dict(r=float(np.corrcoef(a, b)[0, 1]), n=len(a)); out['pairs across a line break'] = dict(r=float(np.corrcoef(c, d)[0, 1]), n=len(c))
    lm = [np.mean(ln) for pg in P for ln in pg if len(ln) >= 3]; out['line mean length: SD across lines'] = float(np.std(lm)); n = [len(ln) for pg in P for ln in pg if len(ln) >= 3]
    ex = [float(np.std([np.mean(rnd.sample(flat(P), k)) for k in n])) for _ in range(50)]; out['line mean length: SD expected if lines were random draws'] = dict(mean=float(np.mean(ex)), sd=float(np.std(ex, ddof=1)))
    pos = {}
    for pg in P:
        for ln in pg:
            if len(ln) >= 4: [pos.setdefault(k, []).append(v) for k, v in (('first', ln[0]), ('second', ln[1]), ('middle', float(np.mean(ln[2:-1])) if len(ln) > 3 else ln[2]), ('last', ln[-1]))]
    out['mean length by place in line'] = {k: round(float(np.mean(v)), 3) for k, v in pos.items()}; return out
R = {'language B herbal (real)': study(load('work/T37/real_herbalB.pkl')), 'herbal A (real)': study(load('work/T37/real_herbalA.pkl'))}
for name, tags in (('DESK draw 0 (both halves)', ('kab_0', 'kba_0')), ('V9 from halves draw 0', ('hab_0', 'hba_0'))): R[name] = study([pg for t in tags for pg in load(f'work/T41/build_{t}.pkl')])
json.dump(R, open('work/T47/pairing.json', 'w'), indent=1)
for k, v in R.items():
    print(f"\n{k}: {v['vords']} vords, {v['lines']} lines | as written {v['as_written']:+.3f}")
    for s in ('vords shuffled inside each line', 'lines shuffled inside each page', 'vords shuffled inside each page'): print(f"   {s:34s} {v[s]['mean']:+.3f} (SD {v[s]['sd']:.3f})  kept {100 * v[s]['share_kept']:.0f}%")
    print(f"   line means taken off {v['line means taken off']:+.3f} | inside a line {v['pairs inside a line']['r']:+.3f} (n {v['pairs inside a line']['n']}) | across a line break {v['pairs across a line break']['r']:+.3f} (n {v['pairs across a line break']['n']})")
    print(f"   SD of line means {v['line mean length: SD across lines']:.3f} against {v['line mean length: SD expected if lines were random draws']['mean']:.3f} (SD {v['line mean length: SD expected if lines were random draws']['sd']:.3f}) if random | by place {v['mean length by place in line']}")
