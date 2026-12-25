"""T13: re-read every reported figure from the result files and write the summary table and README.  Usage: python3 -I s81_width_tables.py"""
import json, csv, pickle
p2 = json.load(open('work/s77_phase2.json')); p1 = json.load(open('work/s77_phase1_v3.json')); sb = json.load(open('work/s78_spaceblind.json')); bd = json.load(open('work/s79_bounds.json')); lp = json.load(open('work/s80_line_position.json'))
M = 'B, hands 2 and 3'; rows = []
def line(label, r, cell): rows.append([cell, label, r['n_c'], r['median_c'], r['n_m'], r['median_m'], r['D'], r['se_D'], r['D_over_se'], round(100 * r['tail_c'], 1), round(100 * r['tail_m'], 1), r['reading']]); return f"{cell} | {label}: n {r['n_c']} median {r['median_c']} against n {r['n_m']} median {r['median_m']}; D {r['D']:+.3f} (SE {r['se_D']}, {r['D_over_se']} SEs); very tight {100 * r['tail_c']:.1f}% against {100 * r['tail_m']:.1f}%; {r['reading']}"
for cell in (M, 'B, hand 2', 'B, hand 3', 'A, hand 1'):
    for k in ('a after -r', 'a after -r (marked certain only)', 'a after -s', 'a after -s (marked certain only)', 'l after -y', 'q after -y'):
        if k in p2[cell]: print(line(k + ' against ' + p2[cell][k]['comparison'], p2[cell][k], cell))
print('B against A:', p2['B against A (difference of D)'])
print('inside-word reference:', p2['inside-word reference (same two letters inside one word box)']); print('inside-word overall:', p2['inside-word gaps overall'], '| plain medians', {c: p2[c]['median_plain'] for c in (M, 'A, hand 1')})
print('scale position:', {k: p2[M][k]['scale_position'] for k in ('a after -r', 'a after -s', 'l after -y', 'q after -y')}, '| median percentile:', {k: (p2[M][k]['median_pct_c'], p2[M][k]['median_pct_m']) for k in ('a after -r', 'a after -s', 'l after -y', 'q after -y')})
print('power (frozen run):', p2['power: share of 60 draws read NARROW when this share of breaks is replaced by inside-word gaps']); print('power (extension):', bd['C'])
for cell in (M, 'B, hand 2', 'B, hand 3', 'A, hand 1'):
    for k, r in bd['A'][cell].items():
        if k.startswith('after -r'): print(line('minimal pair, ' + k, r, cell))
for k, r in bd['B'].items():
    if isinstance(r, dict): c, lab = k.split(' | ', 1); print(line('box-source words, ' + lab, r, c))
print('box gaps', bd['B']['gaps'], 'file width reproduced', bd['B']['file_width_reproduced_share'])
for cell in (M, 'A, hand 1'):
    for k, r in lp[cell].items():
        if isinstance(r, dict) and 'reading' in r: print(line(k, r, cell))
    print(cell, 'line end:', lp[cell]['plain breaks, median width by place from the line end'], lp[cell]['share in the last two breaks of a line'])
print('space-blind:')
for k, v in sb.items(): a, b, r = v['A, hand 1'], v[M], v['B against A']; print(f"  {k}: A {100 * a['P']:.2f}% of {a['X_tokens']} (inside {a['within']}, across {a['across_plain']}+{a['across_doubtful']}, share across {a['share_across']}); B {100 * b['P']:.2f}% of {b['X_tokens']} (inside {b['within']}, across {b['across_plain']}+{b['across_doubtful']}, share across {b['share_across']}); R {r['R']} (log {r['log_R']}, SE {r['se']}, {r['ratio']} SEs) {r['reading']}; hand 2 {100 * v['B, hand 2']['P']:.1f}%, hand 3 {100 * v['B, hand 3']['P']:.1f}%")
print('descriptive by vord:', bd['descriptive']['a after -r by right-hand vord'], bd['descriptive']['o after -r by right-hand vord'])
print('by first glyph:', p2['by first glyph of the right vord (B, hands 2 and 3)']); print('by last glyph:', p2['by last glyph of the left vord (B, hands 2 and 3)'])
with open('out/widths/T13_summary.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['cell', 'test', 'breaks', 'median width', 'comparison breaks', 'comparison median', 'D', 'SE', 'D in SEs', 'very tight %', 'comparison very tight %', 'reading']); w.writerows(rows)
pickle.dump(dict(phase1=p1, phase2=p2, spaceblind=sb, bounds=bd, line_position=lp), open('work/T13_results.pkl', 'wb'))
