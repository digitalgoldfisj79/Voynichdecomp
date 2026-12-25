"""T22 helper: for built texts, the start-against-sheet and start-against-page figures (T20/T21 statistic) and the first-glyph page link.   Usage: python3 -I s135_sheet_check.py PKL [PKL ...]"""
import sys, json, pickle, numpy as np
P = sys.argv[1:]; src = open('scripts/s131_start_units.py').read().split("def profiles(R):")[0]; sys.argv = ['s131']; exec(src); code, cmi = ns['code'], ns['cmi']; b0 = load(20261222); pk = b0['parse_key']; out = {}
for p in P:
    B = pickle.load(open(p, 'rb')); Rb = toks2([(names[i], [(ln['pf'], ln['vords']) for ln in pg['lines']]) for i, pg in enumerate(B['BUILT'])], pk); rs = np.random.default_rng(20262100); C = code([r[2] for r in Rb]); pg = code([r[0] for r in Rb]); S = code([r[3] for r in Rb], [r[4] for r in Rb])
    out[p] = dict(start_x_sheet=cmi(C, S, code([W[r[0]]['sheet'] for r in Rb]), rs), start_x_page=cmi(C, S, pg, rs), first_glyph_x_page=cmi(code([r[6] for r in Rb]), np.zeros(len(Rb), dtype=np.int64), pg, rs)); print(p.split('/')[-1], {k: (v['excess'], v['z']) for k, v in out[p].items()}, flush=True)
json.dump(out, open('work/s135_last.json', 'w'), indent=1)
