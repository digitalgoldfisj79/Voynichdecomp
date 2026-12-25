"""Control: dictionary coverage of real Voynich herbal words under K1 vs keys with the Voynich-side codes shuffled
within each table (same structure, same code inventory, wrong assignment). Seeded.
Usage: python3 -I k1_control.py KEYDIR LATIN_EXPANDED.pkl SLIM.json NSHUF"""
import sys, os, pickle, random, collections, copy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import k1_engine as E
keydir, lat, slim, ns = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
K = E.load(keydir); vocab = collections.Counter(pickle.load(open(lat, 'rb')))
VW, lines = E.vms_herbal(slim)
def coverage(K):
    idx = E.build_index(vocab, K)
    res = E.decrypt(VW, K, idx)
    tok = sum(1 for v, c in res if c) / len(res)
    f9 = [w for (f, l), ws in lines.items() if f == 'f9v' for w in ws]
    r9 = E.decrypt(f9, K, idx)
    return tok, sum(1 for v, c in r9 if c) / len(r9)
def shuffle(K, rng):
    S = copy.deepcopy(K)
    for name in ('onset', 'gal', 'end'):
        items = [x for x in S[name] if x[0] != 'VOWEL']; codes = [c for _, c in items]; rng.shuffle(codes)
        S[name] = [(l, c) for (l, _), c in zip(items, codes)] + [x for x in S[name] if x[0] == 'VOWEL']
        if name in ('gal', 'end'): S[name].sort(key=lambda x: -len(x[0]))
    nom = {l: c for l, c in S['nom'].items() if not c.endswith('+')}; codes = list(nom.values()); rng.shuffle(codes)
    S['nom'] = {**{l: c for l, c in S['nom'].items() if c.endswith('+')}, **dict(zip(nom, codes))}
    return S
real = coverage(K); rng = random.Random(20261221)
sh = [coverage(shuffle(K, rng)) for _ in range(ns)]
import statistics as st
for i, lab in enumerate(['all herbal tokens', 'f9v tokens']):
    xs = [s[i] for s in sh]
    m, sd = st.mean(xs), st.pstdev(xs)
    print(f"{lab:18s} K1 {real[i]:.3f}   shuffled mean {m:.3f}  SD {sd:.3f}  effect {real[i]-m:+.3f}  ratio {(real[i]-m)/sd if sd else float('nan'):.2f}  rank {1+sum(x>=real[i] for x in xs)}/{ns+1}")
pickle.dump(dict(real=real, shuf=sh), open('/home/claude/work/k1_control.pkl', 'wb'))
