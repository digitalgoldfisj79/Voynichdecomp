import sys
_s = open('/home/claude/fresh_20261223/scripts/t65_leaf_reuse.py').read().split("\nif JB == 'dev':")[0]; sys.argv = ['x', 'none']; exec(_s)
it = [x for *_, e in ENT for x in stream(e, P104, set())]; W = sum(len(e) for *_, e in ENT); print('entries', len(ENT), 'source words', W, 'items carried', len(it), round(len(it)/W, 3))
L = sum(len(re.sub(r'[^a-zA-Zꝯꝑꝓꝙꝫꝰꝭꝛ]', '', w)) for *_, e in ENT for w, t in e); print('letters roughly', L)
for k in S: print(k, len(S[k]), 'pages', sum(len(l) for _, ls in S[k] for _, l in ls), 'vords')
print(sorted({f for k in ('A','B','bath','stars') for f, _ in S[k]}, key=fkey))
pg = pages; allB = [f for f, p in pg.items() if p['L'] == 'B']; print('all language B pages in ZL3b', len(allB), collections.Counter(pg[f]['I'] for f in allB)); print(pg[allB[0]].keys())
