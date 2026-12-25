import sys
exec(open('/home/claude/fresh_20261223/scripts/t82_a74.py').read().split("os.makedirs(BASE + 'work/t74_txt'")[0])
print('pages', len(ALLP), 'vords in layout', NEED, SK, [len(HK[k][h]) for k in SK for h in (0, 1)]); print('overlap of folios between halves', {fol(p[0]) for p in HK['herbal A'][0]} & {fol(p[0]) for p in HK['herbal A'][1]})
for h in (0, 1):
    c = collections.Counter(split(w)[1] for _, ls in HK['herbal A'][h] for _, l in ls for w in l if re.fullmatch(r'[a-wyz]+', w)); n = c.pop(None, 0); v = sorted(c.values(), reverse=True); print('half', h, 'signs', len(c), 'vords with no sign', n, 'uses at line 104 / 150', v[103] if len(v) > 103 else None, v[149] if len(v) > 149 else None)
print([p[0] for p in ALLP][:12], '...', [p[0] for p in ALLP][-8:])
