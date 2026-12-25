# descriptive look: what are the manuscript's fronts outside the ones the leaf holds?
import sys
_s = open('/home/claude/fresh_20261223/scripts/t65_leaf_reuse.py').read().split("\nif JB == 'dev':")[0]; sys.argv = ['x', 'none']; exec(_s)
rng = random.Random(9)
SECS = {'B herbal': [('A', 'B'), ('B', 'A')], 'herbal A': [('X', 'Y'), ('Y', 'X')], 'bathing': [('bath', 'stars')], 'stars': [('stars', 'bath')]}
for sec, parts in SECS.items():
    n = inn = two = twos = 0; ex = collections.Counter(); tot = collections.Counter(); tp = [0, 0, 0]
    for on, frm in parts:
        cells = {v for r in leaves2(S[frm], PL, 'K2', 'S11')[1].values() for v in r.values()}; two_ = {a + b for a in cells for b in cells if a and b}
        W = {on: plain(S[on])}; fr = [f for f, s in (split(w) for _, x in mkp(W, on) for w in x) if s]; d = set(fr)
        n += len(fr); inn += sum(f in cells for f in fr); two += sum(f not in cells and f in two_ for f in fr); tp = [tp[0] + len(d), tp[1] + len(d & cells), tp[2] + len((d - cells) & two_)]
        # chance bar: same out-of-leaf fronts with their glyphs shuffled inside each front
        out = [f for f in fr if f not in cells]; sh = []
        for _ in range(20):
            c = 0
            for f in out: g = glyphs(f); rng.shuffle(g); c += ''.join(g) in two_
            sh.append(c)
        twos += np.mean(sh); ex.update(f for f in out if f not in two_)
    print(f"{sec:9s} fronts written {n} | on the leaf {inn/n:.0%} | not on it but exactly two of the leaf's fronts in a row {two/n:.0%} (glyphs shuffled {twos/n:.0%}) | neither {1-(inn+two)/n:.0%} | different fronts {tp[0]}: on leaf {tp[1]}, two in a row {tp[2]}, neither {tp[0]-tp[1]-tp[2]} | commonest neither {[k for k, _ in ex.most_common(12)]}")
