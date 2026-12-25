# descriptive: which of the classifier's eight measures move; and how the join and line rows depend on who picks the first glyph
import sys, pickle
_s = open('/home/claude/fresh_20261223/scripts/t65_leaf_reuse.py').read().split("\nif JB == 'dev':")[0]; sys.argv = ['x', 'none']; exec(_s)
N = ['mean length', 'length spread', 'length pairing', 'types', 'one-offs', 'glyph h1', 'glyph h2', 'top glyph']
SECS = [('B herbal', [('A', 'B'), ('B', 'A')]), ('herbal A', [('X', 'Y'), ('Y', 'X')]), ('bathing', [('bath', 'stars')]), ('stars', [('stars', 'bath')])]
for i, (sec, parts) in enumerate(SECS):
    R = pickle.load(open(f'/home/claude/fresh_20261223/work/t66_held_{i}.pkl', 'rb')); J = joiner(parts); X = chunks(J({on: plain(S[on]) for on, _ in parts}), 120)
    print('==', sec, 'gap from the manuscript in its own chunk SDs (one build each)')
    for nm in ('present', 'chosen T7A', 'naive cut'):
        Y = chunks(J(R[nm]['sample']), 120); print(f"  {nm:11s}", ' '.join(f"{n} {d:+.1f}" for n, d in zip(N, (Y.mean(0) - X.mean(0)) / X.std(0, ddof=1))))
