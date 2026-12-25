# post-hoc bounds for T65 (not registered as tests; descriptive). New seed, so also a rerun of the chosen dose.
import sys, io, contextlib
_s = open('/home/claude/fresh_20261223/scripts/t65_leaf_reuse.py').read().split("\nif JB == 'dev':")[0]; SXX = int(sys.argv[1]); sys.argv = ['x', 'none']; exec(_s)
rng = random.Random(777); nr = np.random.default_rng(777)
SECS = {'B herbal': [('A', 'B'), ('B', 'A')], 'herbal A': [('X', 'Y'), ('Y', 'X')], 'bathing': [('bath', 'stars')], 'stars': [('stars', 'bath')]}
sec, parts = list(SECS.items())[SXX]; real = {on: plain(S[on]) for on, _ in parts}
def leafpages(W, on):
    d = collections.OrderedDict()
    for f, ws in mkp(W, on): d.setdefault(re.match(r'f\d+|fRos', f).group(0), []).extend(ws)
    return d
def cut(W, n):
    """front tie between leaves, every leaf cut to its first n vords; weighted over halves; None if fewer than 4 leaves long enough"""
    r = m = 0
    for on, _ in parts:
        d = [(k, ws[:n]) for k, ws in leafpages(W, on).items() if len(ws) >= n]
        if len(d) < 4: continue
        w = sum(len(x) for _, x in d); r += w * tie(d, 0)[0]; m += w
    return r / m if m else None
def beyond(W):
    r = m = 0
    for on, _ in parts: pg = mkp(W, on); w = sum(len(x) for _, x in pg); a = tie(pg, 0); r += w * np.array([a[0], a[2]]); m += w
    return r / m
def kinds(W):
    o = []
    for on, _ in parts:
        ws = [w for _, x in mkp(W, on) for w in x]; sp = [split(w) for w in ws]; sg = collections.Counter(s for _, s in sp if s); fr = collections.Counter(f for f, s in sp if s)
        o.append([len(set(ws)), len(sg), len(fr), sum(c for _, c in sg.most_common(20)) / sum(sg.values()), sum(c for _, c in fr.most_common(10)) / sum(fr.values()), len(ws)])
    return np.array(o, float).sum(0) / np.array([1, 1, 1, len(parts), len(parts), 1])
ents = [rng.sample(ENT, len(ENT)) for _ in range(10)]
arms = {'manuscript': [real]}
for nm, a in (('as it was', ('none', 'kind', 'same')), ('S6 strict', ('S6', 'both', 'same'))): arms[nm] = draws5(*a, parts, ents)[0]
print('==', sec, '| vords a leaf, median', np.median([len(x) for on, _ in parts for x in leafpages(real, on).values()]))
for nm, Ws in arms.items():
    t = [ties(W, parts) for W in Ws]; c = {n: [cut(W, n) for W in Ws] for n in (120, 240, 480)}; b = np.mean([beyond(W) for W in Ws], 0); k = np.mean([kinds(W) for W in Ws], 0)
    print(f"{nm:11s} front tie {np.mean([x[1] for x in t]):.3f} repeats over shuffle {np.mean([x[4] for x in t]):+.2%} | first n vords of each leaf: " + ', '.join(f"{n}: " + ('-' if v[0] is None else f"{np.mean(v):.3f}") for n, v in c.items()) + f" | beyond leaf {b[1]/b[0]:.0%} | different vords {k[0]:.0f}, signs {k[1]:.0f}, fronts {k[2]:.0f}; 20 commonest signs {k[3]:.0%}, 10 commonest fronts {k[4]:.0%} of {k[5]:.0f} vords", flush=True)
