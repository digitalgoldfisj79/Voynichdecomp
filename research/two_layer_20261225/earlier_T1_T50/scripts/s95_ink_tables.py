"""T14: re-read every reported figure from the result files; write the summary table, the joined break list and the recovery pickle.  Usage: python3 -I s95_ink_tables.py"""
import json, csv, pickle, os
t = json.load(open('work/s91_ink_test.json')); f = json.load(open('work/s93_followups.json')); b = json.load(open('work/s94_bounds.json')); dv, hd = json.load(open('work/s89_dev_v1.json')), json.load(open('work/s89_heldout.json')); cd, ch = json.load(open('work/s90_dev.json')), json.load(open('work/s90_heldout.json'))
os.makedirs('out/ink', exist_ok=True); rows = []
def line(n, r):
    if 'n_c' in r and 'D' in r: rows.append([n, r['n_c'], r['median_c'], r['n_m'], r['median_m'], r['D'], r['se_D'], r['D_over_se'], round(100 * r['tail_c'], 1), round(100 * r['tail_m'], 1), r['reading'], r['route']]); print(f"{n}: {r['n_c']} at {r['median_c']} against {r['n_m']} at {r['median_m']}; D {r['D']:+.3f} (SE {r['se_D']}, {r['D_over_se']}); tail {100 * r['tail_c']:.1f}% / {100 * r['tail_m']:.1f}%; {r['reading']} {r['route']}")
for k in ('1 PRIMARY a after -r against o after -r', '2 a after -s against o after -s', '1 on the five December folia (ink partly seen before)', '1 on all usable pages'): line(k, t[k])
for k, r in t['bounds'].items(): line('test 1, ' + k, r)
for k, r in t['after other last glyphs'].items(): line('a- against o- ' + k, r)
print('same left-hand vord', t['bounds']['same left-hand vord']['D'], t['bounds']['same left-hand vord']['se_D'], len(t['bounds']['same left-hand vord']['vords'])); print('specific', t['specific to -r?']); print('split', t['box difference split (means): box = ink + right box edge + left box edge']); print('power', t['power: share of 60 draws read NARROW when every break is narrowed by this much (letter widths)']); print('plain outside test', t['plain breaks outside the test contacts'])
print('F1', {k: f['F1'][k] for k in ('ch-a', 'o-ch', 'o-a', 'reading')}); print(f['F1']['medians']); print('F2', f['F2 reading'], f['F2 (letter widths against ch- vords)']['a-'], f['F2 (letter widths against ch- vords)']['o-'], f['F2 o- minus a- before, all else equal']); print('F3', f['F3'])
for k in ('all breaks', 'marked certain only', 'hand 2', 'hand 3'): L, R = b[k]['left_count'], b[k]['right_count']; print(k, '| two to seven glyphs: left', round(L['7'][0] - L['2'][0], 3), 'right', round(R['7'][0] - R['2'][0], 3), '| before a-', b[k]['before_a'], '| o minus a', b[k]['o_minus_a'])
print(b['ch- minus a- after -y against after r, s, n, l, d']); print(b['scale (ink, primary pages)'])
for nm, d in (('dev', dv), ('held out', hd)): print(nm, {v: (d[v]['doubtful against plain']['D'], d[v]['doubtful against plain']['se'], d[v]['doubtful against plain']['auc'], d[v]['doubtful against plain']['median_c'], d[v]['doubtful against plain']['median_m'], d[v]['rank correlation with atlas width (information only)']) for v in ('E1', 'E4')})
for nm, d in (('dev', cd), ('held out', ch)): print(nm, 'box shift 6 px, E4:', {k: (d[k]['E4']['mean'], d[k]['E4']['share_changed']) for k in d if k.startswith(('right box 6', 'left box 6'))}, '| cuts', {k: d[k]['E4']['exact'] for k in d if k.startswith('cut')})
with open('out/ink/T14_summary.csv', 'w', newline='') as fh: w = csv.writer(fh); w.writerow(['test', 'breaks', 'median ink gap', 'comparison breaks', 'comparison median', 'D', 'SE', 'D in SEs', 'very tight %', 'comparison very tight %', 'reading', 'route']); w.writerows(rows)
K = pickle.load(open('work/T14_key.pkl', 'rb')); PG = json.load(open('work/T14_pages_scale.json')); n = 0
with open('out/ink/T14_breaks_with_ink.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['folio', 'line', 'left vord (box source)', 'right vord (box source)', 'hand', 'ZL mark (0 none, 1 plain, 2 doubtful)', 'ink gap px at width 1700', 'ink gap in page letter widths', 'box gap in page letter widths', 'atlas width (local)'])
    for r in sorted(csv.DictReader(open('work/T14_ink_v2.csv')), key=lambda r: (K[int(r['id'])]['f'], K[int(r['id'])]['line'], K[int(r['id'])]['i'])):
        k = K[int(r['id'])]; c = PG[k['f']]['cw']
        if c < 13 or r['E4_gap'] == 'nan': continue
        w.writerow([k['f'], k['line'], k['L'], k['R'], k['H'], k['mark'], int(float(r['E4_gap'])), round(float(r['E4_gap']) / c, 3), round(k['box_page'], 3), k['box_w']]); n += 1
print('breaks written with ink', n); pickle.dump(dict(test=t, followups=f, bounds=b, phase1_dev=dv, phase1_heldout=hd, controls_dev=cd, controls_heldout=ch), open('work/T14_results.pkl', 'wb'))
