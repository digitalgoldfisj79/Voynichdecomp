"""T16 bound: position along the line (ten bands) and physical width both in the layout model.  Usage: python3 -I s105_position_bound.py OUTJSON"""
import sys
OUTC = sys.argv[1]; sys.argv = ['s103', '/dev/null']; src = open('scripts/s103_lean_bounds.py').read().split("res = {}; rng = np.random.default_rng(505)")[0].replace("OUTB = sys.argv[1]; ", ""); exec(src)
_dumx = dumx; POS = {}
def dumx(vals, minn):                      # the page block is the first one built: append the position bands to it
    M, lv = _dumx(vals, minn)
    if POS.get('on') and POS.get('n') == len(vals) and POS.get('first'):
        POS['first'] = False; q = np.minimum((POS['p'] * 10).astype(int), 9); M = np.column_stack([M, _dumx(list(q), 1)[0]])
    return M, lv
def fit(R, m, cls):
    POS.update(on=True, n=len(R), first=True, p=np.array([x['i'] / (x['n'] + 1) for x in R])); F = cls(R, m=m); POS['on'] = False; return F
res = {}; rng = np.random.default_rng(606); F = fit(ALL, 20, FitW); Lz = F.leans(); pr = present(F, Lz, rng)
res['hands 2 and 3, ink, width and line position in the model'] = dict(vords=len(Lz), present={k: v for k, v in pr.items()}, share_after=cv(Lz, AFT), share_lean=cv(Lz), gap_after_by_first_glyph=byfirst(Lz, F), role=roletest(Lz, F, nperm=5000, seed=31),
    across_hands={nm: agree(fit([x for x in ALL if x['H'] == '2'], 15, FitW).leans(), fit([x for x in ALL if x['H'] == '3'], 15, FitW).leans(), f, None, nperm=5000, seed=32) for nm, f in (('lean', LEAN), ('gap after', AFT))})
o = res['hands 2 and 3, ink, width and line position in the model']; print('spread', {k: (v['excess_sd'], v['z']) for k, v in o['present'].items() if 'excess_sd' in v}); print('share of gap after', o['share_after']); print('share of lean', o['share_lean']); print('gap after by first glyph', o['gap_after_by_first_glyph']); print('role', o['role']); print('across hands', {k: (v['rho'], v['z'], v['reading']) for k, v in o['across_hands'].items()})
json.dump(res, open(OUTC, 'w'), indent=1)
