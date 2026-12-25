# descriptive: cut each front before its LAST tall sign or bench: opener + mark. Lists taken from the OTHER half, scored here.
import sys
_s = open('/home/claude/fresh_20261223/scripts/t65_leaf_reuse.py').read().split("\nif JB == 'dev':")[0]; sys.argv = ['x', 'none']; exec(_s)
rng = random.Random(9); SECS = {'B herbal': [('A', 'B'), ('B', 'A')], 'herbal A': [('X', 'Y'), ('Y', 'X')], 'bathing': [('bath', 'stars')], 'stars': [('stars', 'bath')]}
def cutp(f):
    g = glyphs(f); k = [i for i, x in enumerate(g) if x in MARK]
    return (''.join(g[:k[-1]]), ''.join(g[k[-1]:])) if k else (f, '')
fronts = lambda on: [f for f, s in (split(w) for _, x in mkp({on: plain(S[on])}, on) for w in x) if s]
print('marks:', sorted(MARK)); ex = collections.Counter()
for sec, parts in SECS.items():
    R = collections.defaultdict(lambda: np.zeros(4)); tot = nd = 0
    for on, frm in parts:
        F, G = fronts(on), fronts(frm); tot += len(F); nd += len(set(F)); cells = {v for r in leaves2(S[frm], PL, 'K2', 'S11')[1].values() for v in r.values()}
        a, b = collections.Counter(cutp(f)[0] for f in G), collections.Counter(cutp(f)[1] for f in G); wh = collections.Counter(G)
        arms = {f'leaf as built ({len(cells)} fronts)' if False else 'leaf as built': cells}
        for k in (11, 18, 30): A, B = {x for x, _ in a.most_common(k)}, {x for x, _ in b.most_common(k)}; arms[f'{k} openers x {k} marks'] = {x + y for x in A for y in B}; arms[f'{2*k} whole fronts'] = {x for x, _ in wh.most_common(2 * k)}
        for n, st in arms.items(): R[n] += [sum(f in st for f in F), len(set(F) & st), len(st), 0]
    print(f"{sec}: {tot} fronts, {nd} different | " + ' | '.join(f"{n}: {v[0]/tot:.0%} of fronts, {v[1]:.0f} different" for n, v in R.items()))
