import sys
_s = open('/home/claude/fresh_20261223/scripts/t65_leaf_reuse.py').read().split("\nif JB == 'dev':")[0]; sys.argv = ['x', 'none']; exec(_s)
def cutp(f):
    g = glyphs(f); k = [i for i, x in enumerate(g) if x in MARK]
    return (''.join(g[:k[-1]]), ''.join(g[k[-1]:])) if k else (f, None)
R = collections.defaultdict(collections.Counter)
for f, lines in S['A']:
    for para, ln in lines:
        for i, w in enumerate(ln):
            if not re.fullmatch(r'[a-wyz]+', w): continue
            fr, sg = split(w)
            if sg is None: continue
            o, m = cutp(fr); r = row_of(ln[i-1] if i else None, i == 0, para); q = KIND['K2'](sg)
            R['opener ' + r][o + ('.' if m is None else '+')] += 1; R['all ' + q][o + ('.' if m is None else '+')] += 1
            if m is not None: R['mark ' + r][m] += 1; R['mark kind ' + q][m] += 1; R['mark after ' + (o or '-')][m] += 1
for k, c in sorted(R.items()):
    if sum(c.values()) > 25: print(f"{k:16s} n {sum(c.values()):4d}", ' '.join(f"{a}:{b/sum(c.values()):.0%}" for a, b in c.most_common(11)))
