"""K3-H2 Phase 2: V3 on held-out Voynich sections + slot-recombination shape control. Reuses k3_gate machinery (no V2).
Usage: python3 -I k3_phase2.py KEYDIR LAT_HERBAL.pkl SLIM.json OUT.pkl"""
import sys, os, re, json, random, pickle, collections, statistics as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'k3_gate.py')).read()
keydir, latp, slim, outp = sys.argv[1:5]
sys.argv = ['x', keydir, latp, 'NONE', slim, '0', '/dev/null']
head = src.split("def both(tokens, Kx, idx):")[0]
OUTP_KEEP = outp
exec(head)                                   # K, vocab, use, band_shuffle, NULLK, IDX_T, IDX_N, SZ_T, SZ_N
def cov(tokens, Kx, idx): return sum(1 for _, c in E.decrypt(tokens, Kx, idx) if c) / len(tokens)
def v3(tokens):
    oc = cov(tokens, K, IDX_T); nc = [cov(tokens, k, i) for k, i in zip(NULLK, IDX_N)]
    mx, my = st.mean(SZ_N), st.mean(nc)
    b = sum((x - mx) * (y - my) for x, y in zip(SZ_N, nc)) / sum((x - mx) ** 2 for x in SZ_N); a = my - b * mx
    res = [y - (a + b * x) for x, y in zip(SZ_N, nc)]; sd = st.pstdev(res); e = oc - (a + b * SZ_T)
    return dict(cov=oc, effect=e, sd=sd, ratio=e / sd, tail=(1 + sum(r >= e for r in res)) / (1 + len(res)))
FINALS = ['aiiin','aiin','ain','oiin','iin','in','eedy','edy','dy','eey','ey','y','ol','al','or','ar','am','l','r','m','s','o','d']
def split(w):
    for f in FINALS:
        if w.endswith(f) and len(w) > len(f): return w[:-len(f)], f
    return w, None
def recombine(W, seed):
    r = random.Random(seed); parts = [split(w) for w in W]
    tails = [t for h, t in parts if t is not None]; r.shuffle(tails); it = iter(tails)
    return [h + next(it) if t is not None else h for h, t in parts]
d = json.load(open(slim)); fnum = lambda f: int(re.match(r'f(\d+)', f).group(1))
def sect(pred):
    W = []
    for fol in sorted(d['pages'], key=fnum):
        if not pred(fol): continue
        for ln, rec in d['pages'][fol].items():
            t = rec.get('t', {}).get('ZLZB')
            if t: W += [w for w in re.split(r'[ .]+', t) if w and re.fullmatch(r'[a-z]+', w)]
    return W
R = {}
for name, pred in (('B_stars', lambda f: 103 <= fnum(f) <= 116), ('A_herbal_even', lambda f: 1 <= fnum(f) <= 57 and f != 'f57v' and fnum(f) % 2 == 0), ('pharma', lambda f: fnum(f) in (88, 89, 99, 100, 101, 102)),
                   ('train_herbal_odd', lambda f: 1 <= fnum(f) <= 57 and f != 'f57v' and fnum(f) % 2 == 1)):
    W = sect(pred); real = v3(W); recs = [v3(recombine(W, s)) for s in range(1, 21)]
    re_e = [x['effect'] for x in recs]
    R[name] = dict(N=len(W), real=real, recomb=recs)
    print(f"{name:14s} N={len(W):6d}  real: cov {real['cov']:.4f} effect {real['effect']:+.4f} SD {real['sd']:.4f} ratio {real['ratio']:6.2f} tail {real['tail']:.3f}"
          f" | recombined effects: median {st.median(re_e):+.4f} min {min(re_e):+.4f} max {max(re_e):+.4f}  real>all: {real['effect'] > max(re_e)}", flush=True)
pickle.dump(R, open(OUTP_KEEP, "wb"))
