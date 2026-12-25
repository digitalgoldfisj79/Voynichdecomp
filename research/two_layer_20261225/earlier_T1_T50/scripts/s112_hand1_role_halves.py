"""T16-d: does the hand 1 (language A, box widths) role reading hold in two disjoint halves of the pages?  Usage: python3 -I s112_hand1_role_halves.py OUTJSON"""
import sys
OUTG = sys.argv[1]; sys.argv = ['s102', 'none', '/dev/null']; exec(open('scripts/s102_lean.py').read())
res = {}; RA = box_rows(lambda h: h.get('$L') == 'A' and h.get('$H') == '1'); fk = lambda f: (int(re.match(r'f(\d+)', f).group(1)), f); pages = sorted({x['f'] for x in RA}, key=fk); half = {f: j % 2 for j, f in enumerate(pages)}
F = Fit(RA); Lz = F.leans(); res['all pages'] = dict(pages=len(pages), breaks=len(RA), vords=len(Lz), lean=roletest(Lz, F, nperm=5000, seed=51), gap_after=roletest(Lz, F, comp=AFT, nperm=5000, seed=52), gap_before=roletest(Lz, F, comp=BEF, nperm=5000, seed=53), share_lean=cv(Lz), share_before=cv(Lz, BEF)); print('all', {k: (v['E'], v['null_sd'], v['p'], v['reading']) for k, v in res['all pages'].items() if isinstance(v, dict) and 'E' in v})
H = []
for h in (0, 1):
    R = [x for x in RA if half[x['f']] == h]; Fh = Fit(R); Lh = Fh.leans(); H.append(Lh); r = roletest(Lh, Fh, nperm=5000, seed=60 + h); rb = roletest(Lh, Fh, comp=BEF, nperm=5000, seed=62 + h)
    res[f'half {h + 1}'] = dict(pages=sum(1 for f in pages if half[f] == h), breaks=len(R), vords=len(Lh), lean=r, gap_before=rb, share_lean=cv(Lh)); print('half', h + 1, res[f'half {h + 1}']['pages'], len(R), len(Lh), 'lean', (r['E'], r['null_sd'], r['p'], r['reading']), 'before', (rb['E'], rb['null_sd'], rb['p']), 'shares', {k: res[f'half {h + 1}']['share_lean'][k] for k in ('first_1', 'last_1', 'role')})
res['agreement of leans between the halves'] = agree(H[0], H[1], nperm=5000, seed=70); res['agreement of gap before between the halves'] = agree(H[0], H[1], BEF, None, nperm=5000, seed=71); print('between halves', res['agreement of leans between the halves'], res['agreement of gap before between the halves'])
a, b = res['half 1']['lean'], res['half 2']['lean']; res['reading'] = 'HOLDS' if all(r['E'] <= -0.07 and r['p'] <= 0.05 for r in (a, b)) else 'FAILS' if any(r['E'] > -0.03 for r in (a, b)) else 'INCONCLUSIVE'; print('reading', res['reading'])
o = sorted(Lz, key=lambda w: ROLE[w]['role']); fm = lambda w: [w, round(ROLE[w]['role'], 1), round(Lz[w][0], 3), round(Lz[w][1], 3), round(LEAN(Lz[w]), 3), F.nL[w], F.nR[w]]; res['most tail-like (vord, role, gap after, gap before, lean, n left, n right)'] = [fm(w) for w in o[:10]]; res['most head-like'] = [fm(w) for w in o[-10:]]
print('tail-like', res['most tail-like (vord, role, gap after, gap before, lean, n left, n right)']); print('head-like', res['most head-like'])
json.dump(res, open(OUTG, 'w'), indent=1)
