"""s6 PHASE 1 (known-answer, VMS SEALED): does a closed class of d+ending words (German articles) predict the ENDING of the next word?
Statistic: I(closed-class form ; next-word final class), bias-corrected by permuting next-words among closed-class tokens.
Positive control = real German. Negative = same German with word order shuffled within each line.
Power = detection rate when the closed class is subsampled to the VMS's d-word count.
Usage: python3 -I s6_article_agreement.py GART ENIKEL OUTPKL"""
import sys, os, re, math, random, pickle, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from german_norm import dehyphen, norm_de
ART = {'der', 'die', 'das', 'den', 'dem', 'des', 'daz'}
def gfin(w):
    if w.endswith('en'): return 'en'
    if w.endswith('er'): return 'er'
    c = w[-1]
    return c if c in 'enrstm' else ('V' if c in 'aiouy' else 'C')
def lines_of(path):
    L = []
    for line in dehyphen(open(path, encoding='utf-8').read()).split('\n'):
        if '<<PAGE>>' in line: continue
        ws = [norm_de(w) for w in re.split(r'[\s·/]+', line)]
        ws = [w for w in ws if w and re.search(r'[aeiouy]', w)]
        if ws: L.append(ws)
    return L
def pairs(L):
    P = []
    flat = [w for ws in L for w in ws]       # running text: verse/prose lines continue the sentence
    for a, b in zip(flat, flat[1:]):
        if a in ART: P.append((a, gfin(b)))
    return P
def mi(P):
    n = len(P); A = collections.Counter(a for a, _ in P); B = collections.Counter(b for _, b in P); J = collections.Counter(P)
    return sum(c / n * math.log2(c * n / (A[a] * B[b])) for (a, b), c in J.items())
def perm_null(P, R, rng):
    a = [x for x, _ in P]; b = [y for _, y in P]; out = []
    for _ in range(R):
        rng.shuffle(b); out.append(mi(list(zip(a, b))))
    return out
def score(P, R, rng):
    m = mi(P); nl = perm_null(P, R, rng); mu = sum(nl) / R; sd = (sum((x - mu) ** 2 for x in nl) / (R - 1)) ** .5
    return dict(n=len(P), mi=m, null_mu=mu, null_sd=sd, effect=m - mu, ratio=(m - mu) / sd)
def shuffled(L, rng):
    return [rng.sample(ws, len(ws)) for ws in L]
def power(P, k, reps, rng, R=100):
    hits = 0; ratios = []
    for _ in range(reps):
        s = score(rng.sample(P, k), R, rng); ratios.append(s['ratio']); hits += s['ratio'] >= 3
    ratios.sort(); return dict(k=k, detect_rate_ratio_ge3=hits / reps, median_ratio=ratios[len(ratios) // 2])
rng = random.Random(20261221); res = {}
for name, path in (('GART_dev', sys.argv[1]), ('ENIKEL_heldout', sys.argv[2])):
    L = lines_of(path); P = pairs(L)
    pos = score(P, 300, rng); neg = score(pairs(shuffled(L, rng)), 300, rng)
    pw = power(P, 1000, 200, rng)
    tab = collections.Counter(P); arts = collections.Counter(a for a, _ in P)
    res[name] = dict(pos=pos, neg=neg, power=pw)
    print(f'\n{name}: closed-class tokens {pos["n"]}')
    print(f'  POSITIVE real order : MI {pos["mi"]:.4f}  null {pos["null_mu"]:.4f}±{pos["null_sd"]:.4f}  effect {pos["effect"]:.4f}  ratio {pos["ratio"]:.1f}')
    print(f'  NEGATIVE line-shuffle: MI {neg["mi"]:.4f}  null {neg["null_mu"]:.4f}±{neg["null_sd"]:.4f}  effect {neg["effect"]:.4f}  ratio {neg["ratio"]:.1f}')
    print(f'  POWER at k=1000 closed-class tokens: detection rate (ratio>=3) {pw["detect_rate_ratio_ge3"]:.2f}, median ratio {pw["median_ratio"]:.1f}')
    for a in sorted(arts, key=lambda x: -arts[x]):
        row = {b: tab[(a, b)] / arts[a] for b in ('en', 'e', 'er', 'n', 's', 't', 'm', 'r', 'V', 'C')}
        print(f'   {a:4s} n={arts[a]:5d}  next ends: ' + '  '.join(f'{b} {v*100:4.0f}' for b, v in row.items()))
pickle.dump(res, open(sys.argv[3], 'wb'))
