"""T16-d influence: is the hand 1 role reading carried by one vord?  Usage: python3 -I s113_hand1_influence.py OUTJSON"""
import sys
OUTH = sys.argv[1]; sys.argv = ['s102', 'none', '/dev/null']; exec(open('scripts/s102_lean.py').read())
res = {}; RA = box_rows(lambda h: h.get('$L') == 'A' and h.get('$H') == '1'); F = Fit(RA); Lz = F.leans(); full = roletest(Lz, F, nperm=5000, seed=51); jk = []
for w in sorted(Lz): d = {k: v for k, v in Lz.items() if k != w}; r = roletest(d, F, nperm=1000, seed=3); jk.append((r['E'], r['p'], w))
jk.sort(); res['all vords'] = full; res['leave one vord out: E range'] = [jk[0][0], jk[-1][0]]; res['largest p when one vord is left out'] = max(j[1] for j in jk); res['three vords whose removal weakens it most'] = [list(j) for j in jk[-3:]]; res['three whose removal strengthens it most'] = [list(j) for j in jk[:3]]
print('all', full); print('leave-one-out E range', res['leave one vord out: E range'], 'largest p', res['largest p when one vord is left out']); print('weakens most', res['three vords whose removal weakens it most']); print('strengthens most', res['three whose removal strengthens it most'])
for tag, drop in (('without dy', {'dy'}), ('without the three most influential', {j[2] for j in jk[-3:]}), ('without dy and the three most influential', {'dy'} | {j[2] for j in jk[-3:]})):
    d = {k: v for k, v in Lz.items() if k not in drop}; r = roletest(d, F, nperm=5000, seed=80); rb = roletest(d, F, comp=BEF, nperm=5000, seed=81); r1 = roletest(d, F, within='first_1', nperm=5000, seed=82); r2 = roletest(d, F, within='last_1', nperm=5000, seed=83); c = cv(d)
    res[tag] = dict(dropped=sorted(drop), lean=r, gap_before=rb, same_first_glyph=r1, same_last_glyph=r2, share_lean={k: c[k] for k in ('first_1', 'last_1', 'last_2', 'role')}); print(tag, sorted(drop), 'lean', (r['E'], r['null_sd'], r['p'], r['reading']), '| before', (rb['E'], rb['p']), '| same first', (r1['E'], r1['p']), '| same last', (r2['E'], r2['p']), '| shares', res[tag]['share_lean'])
res['reading'] = 'ONE VORD' if (res['without dy']['lean']['E'] > -0.07 or res['without dy']['lean']['p'] > 0.05) else 'NOT ONE VORD'; print(res['reading'])
json.dump(res, open(OUTH, 'w'), indent=1)
