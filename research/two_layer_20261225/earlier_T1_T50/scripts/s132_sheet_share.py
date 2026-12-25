"""T21 follow-up: how much of the start's page signal is the sheet?  T20's statistic (excess conditional information over starts dealt again inside groups).
S1 start x sheet | follower, place;  S2 start x page | sheet, follower;  S3 start x sheet | whole rest of the vord, place.   Usage: python3 -I s132_sheet_share.py"""
import sys, json, numpy as np
src = open('scripts/s131_start_units.py').read().split("def profiles(R):")[0]; exec(src); code, cmi = ns['code'], ns['cmi']
def three(R, rs):
    C = code([r[2] for r in R]); sh = code([W[r[0]]['sheet'] for r in R]); pg = code([r[0] for r in R])
    return dict(S1=cmi(C, code([r[3] for r in R], [r[4] for r in R]), sh, rs), S2=cmi(C, code([W[r[0]]['sheet'] for r in R], [r[3] for r in R]), pg, rs), S3=cmi(C, code([r[8] for r in R], [r[4] for r in R]), sh, rs), A=cmi(C, code([r[3] for r in R], [r[4] for r in R]), pg, rs))
src2 = open('scripts/s131_start_units.py').read(); plant_src = 'def plant(R, tau, unit, rg):' + src2.split('def plant(R, tau, unit, rg):')[1].split("\nres = {'pairs'")[0]; import math, collections; exec(plant_src)
res = {}; rg = np.random.default_rng(20262000)
for unit in ('sheet', 'page'):
    z = [three(plant(R, 0.5, unit, rg), np.random.default_rng(20262010 + d)) for d in range(5)]; res[f'planted {unit} taste 0.5'] = {k: dict(excess=round(float(np.mean([x[k]['excess'] for x in z])), 4), z=round(float(np.mean([x[k]['z'] for x in z])), 1)) for k in ('A', 'S1', 'S2', 'S3')}; print('planted', unit, res[f'planted {unit} taste 0.5'], flush=True)
res['herbal A'] = three(R, np.random.default_rng(20262020)); print('HERBAL A', {k: (v['excess'], v['null_sd'], v['z']) for k, v in res['herbal A'].items()}); json.dump(res, open('work/s132_sheet_share.json', 'w'), indent=1)
