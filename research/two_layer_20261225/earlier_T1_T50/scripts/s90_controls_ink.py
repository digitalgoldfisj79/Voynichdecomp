"""T14 Phase 1 controls: (1) move a box edge by a few px and see whether the ink reading follows; (2) remove k image columns inside the break and see whether the reading falls by k.
Contacts under test removed first.  Usage: python3 -I s90_controls_ink.py dev|heldout OUTJSON"""
import sys, csv, json, pickle, subprocess, os
import numpy as np
MODE, OUT = sys.argv[1], sys.argv[2]; K = pickle.load(open('work/T14_key.pkl', 'rb')); PG = json.load(open('work/T14_pages_scale.json')); FIVE = ['f79v', 'f81r', 'f82v', 'f106r', 'f107v']
usable = [f for f, p in PG.items() if p['cw'] >= 13 and p.get('gaps')]; rest = [f for f in usable if f not in FIVE]; PAGES = set(FIVE) | set(rest[0::2]) if MODE == 'dev' else set(rest[1::2])
ids = [i for i, k in K.items() if k['f'] in PAGES and not (k['lg'] in ('r', 's') and k['fg'] in ('a', 'o'))]; idf = f'work/T14_ids_{MODE}.json'; json.dump(ids, open(idf, 'w'))
def run(tag, *a):
    p = f'work/T14_ctl_{MODE}_{tag}.csv'
    if not os.path.exists(p): subprocess.run([sys.executable, '-I', 'scripts/s87_measure_ink.py', p, idf] + [str(x) for x in a], check=True, capture_output=True)
    return {int(r['id']): {k: float(v) for k, v in r.items() if k != 'id'} for r in csv.DictReader(open(p))}
base = run('base', 0, 0, 0); res = {'breaks': len(ids)}; cw = {i: PG[K[i]['f']]['cw'] for i in ids}
print(MODE, 'breaks', len(ids)); print('1. box edge moved (px): change in reading, in letter widths')
for tag, sr, sl in (('right box 3 px left', -3, 0), ('right box 6 px left', -6, 0), ('right box 6 px right', 6, 0), ('left box 6 px right', 0, 6), ('left box 6 px left', 0, -6)):
    s = run(f'sr{sr}_sl{sl}', sr, sl, 0); res[tag] = {}
    for v in ('E1', 'E4', 'E5'):
        d = np.array([(s[i][v + '_gap'] - base[i][v + '_gap']) / cw[i] for i in ids if i in s and s[i][v + '_gap'] == s[i][v + '_gap'] and base[i][v + '_gap'] == base[i][v + '_gap']])
        res[tag][v] = dict(mean=round(float(d.mean()), 4), median=round(float(np.median(d)), 4), share_changed=round(float((np.abs(d) > 0.06).mean()), 4)); print(f"   {tag:22s} {v}: mean {d.mean():+.3f}, median {np.median(d):+.3f}, readings changed {100 * (np.abs(d) > 0.06).mean():.1f}%")
print('2. k image columns removed inside the break: fall in reading (px), breaks with E4 gap of k + 3 px or more')
for k in (1, 2, 3, 4, 6):
    s = run(f'cut{k}', 0, 0, k); res[f'cut {k}'] = {}
    for v in ('E1', 'E4', 'E5'):
        d = np.array([base[i][v + '_gap'] - s[i][v + '_gap'] for i in ids if i in s and base[i]['E4_gap'] >= k + 3 and s[i][v + '_gap'] == s[i][v + '_gap'] and base[i][v + '_gap'] == base[i][v + '_gap']])
        res[f'cut {k}'][v] = dict(n=len(d), mean=round(float(d.mean()), 3), exact=round(float((d == k).mean()), 4)); print(f"   {k} px, {v}: n {len(d)}, mean fall {d.mean():.2f}, exactly {k} in {100 * (d == k).mean():.1f}%")
json.dump(res, open(OUT, 'w'), indent=1)
