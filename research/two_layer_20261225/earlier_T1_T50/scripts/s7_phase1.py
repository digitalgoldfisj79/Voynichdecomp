"""AGREE Phase 1 variant 2 (VMS SEALED). Usage: python3 -I s7_phase1.py GART ENIKEL LATINPKL OUTPKL"""
import sys, os, re, random, pickle, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s7_agree as A, k3_engine as E3
from german_norm import dehyphen, norm_de
K3G = E3.load('key_g3'); K3L = E3.load('key_k3')
ART = {'der', 'die', 'das', 'den', 'dem', 'des', 'daz'}
def de_lines(path):
    L = []
    for line in dehyphen(open(path, encoding='utf-8').read()).split('\n'):
        if '<<PAGE>>' in line: continue
        ws = [norm_de(w) for w in re.split(r'[\s·/]+', line)]
        ws = [w for w in ws if w and re.search(r'[aeiouy]', w)]
        if ws: L.append(ws)
    return L
def gfin(w):
    if w.endswith('en'): return 'en'
    if w.endswith('er'): return 'er'
    c = w[-1]; return c if c in 'enrstm' else ('V' if c in 'aiouy' else 'C')
def enc_lines(lines, K): return [c for c in (E3.encrypt(L, K) for L in lines) if c]
def blocks(lines, size, k, rng):
    """k random contiguous windows of whole lines totalling ~size tokens."""
    cum = np.cumsum([len(L) for L in lines]); out = []
    if cum[-1] <= size: return [lines] * k
    for _ in range(k):
        s = rng.randrange(0, len(lines)); e = s; t = 0
        while t < size:
            t += len(lines[e % len(lines)]); e += 1
        out.append([lines[i % len(lines)] for i in range(s, e)])
    return out
VSIZE = 10382; NB = 20; R = 300
def evaluate(name, lines, rng, R=300, **kw):
    Z, E, N = [], [], []
    for b in blocks(lines, VSIZE, NB, rng):
        r = A.run(b, R=R, seed=rng.randrange(1 << 30), **kw); Z.append(r['Z']); E.append(r['effect']); N.append(r['n'])
    Z = np.array(Z); res = dict(arm=name, medZ=float(np.median(Z)), minZ=float(Z.min()), maxZ=float(Z.max()), det=float((Z >= 3).mean()),
                                medEffect=float(np.median(E)), medN=float(np.median(N)), Z=Z.tolist(), E=E)
    print(f"  {name:34s} n_A~{res['medN']:6.0f}  median Z {res['medZ']:6.2f} [{res['minZ']:6.2f},{res['maxZ']:6.2f}]  detect(Z>=3) {res['det']:.2f}  median effect {res['medEffect']:.4f} bits", flush=True)
    return res
def main():
    GART, EN, LAT, OUT = sys.argv[1:5]
    rng = random.Random(20261221); out = {}
    for tag, path in (('DEV  Gart 1487', GART), ('HELD Enikel 1397', EN)):
        print(f'\n{tag}'); raw = de_lines(path); P = enc_lines(raw, K3G)
        arms = {}
        arms['raw German, articles (info)'] = evaluate('raw German, articles (info)', raw, rng, is_A=lambda w: w in ART, fin=gfin, within_line=False)
        arms['P  G3-enciphered'] = evaluate('P  G3-enciphered', P, rng)
        arms['N1 line-shuffled'] = evaluate('N1 line-shuffled', A.line_shuffle(P, rng), rng)
        arms['N2a echo p=0.25'] = evaluate('N2a shuffled + echo p=0.25', A.echo(A.line_shuffle(P, rng), 0.25, rng), rng)
        arms['N2b echo p=0.50'] = evaluate('N2b shuffled + echo p=0.50', A.echo(A.line_shuffle(P, rng), 0.50, rng), rng)
        sc = A.self_citation(P[:300], 22000, rng)
        arms['N3 self-citation'] = evaluate('N3 self-citation (seeded from P)', sc, rng)
        out[tag] = arms
    lat = pickle.load(open(LAT, 'rb')); LL = [lat[i:i + 8] for i in range(0, len(lat), 8)]
    print('\nINFO Latin'); out['INFO Latin'] = {'K3 Latin': evaluate('K3-enciphered Latin (info)', enc_lines(LL, K3L), rng)}
    pickle.dump(out, open(OUT, 'wb'))

if __name__ == '__main__':
    main()
