import sys
_s = open('/home/claude/fresh_20261223/scripts/t65_leaf_reuse.py').read().split("\nif JB == 'dev':")[0]; sys.argv = ['x', 'none']; exec(_s)
c = collections.Counter(x for *_, e in ENT for x in stream(e, P104, set())); tot = sum(c.values()); top = [k for k, _ in c.most_common(24)]
for n in (12, 16, 20, 24): print(n, 'commonest entries carry', round(sum(v for _, v in c.most_common(n)) / tot, 3))
rows = []
for s, k, e in ENT:
    st = stream(e, P104, set())
    if 34 <= len(st) <= 60: rows.append((s, k, len(st), len(set(st)), np.mean([x in top for x in st]), st))
for r in sorted(rows): print(r[0], r[1], r[2], r[3], round(r[4], 2))
print(collections.Counter(s for s, *_ in ENT))
W = plain(S['B']); print('median vords a line, half B:', np.median([len(l) for p in W for l in p]))
