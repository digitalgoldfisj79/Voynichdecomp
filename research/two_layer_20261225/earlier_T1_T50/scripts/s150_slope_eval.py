"""T27: the row-test counts (frozen s147 measure) on a built text.   Usage: python3 -I s150_slope_eval.py BUILDPKL [NSH]"""
import sys, json, numpy as np
PK = sys.argv[1]; NSH = int(sys.argv[2]) if len(sys.argv) > 2 else 200; src = open('scripts/s147_row_test.py').read().split("rg = np.random.default_rng(20262600")[0]; ns = {'__name__': 'R'}; keep = sys.argv; sys.argv = ['x', 'real']; exec(compile(src, 's147', 'exec'), ns); sys.argv = keep
rg = np.random.default_rng(7); ln = ns['built'](PK); out = {cd: ns['measure'](ln, ns['CODERS'][cd], rg, NSH) for cd in ('K', 'F')}; json.dump(out, open(PK.replace('.pkl', '_slope.json'), 'w'))
print(' | '.join(f"{cd}: R1 {out[cd]['R1']['effect']:+.4f} ({out[cd]['R1']['z']:+.1f} SD) R1b {out[cd]['R1b']['effect']:+.4f} ({out[cd]['R1b']['z']:+.1f})" for cd in out))
