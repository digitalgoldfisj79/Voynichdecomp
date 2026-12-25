"""T16-c: re-read every bound figure from the result files; write the bounds table; refresh the recovery pickle.  Usage: python3 -I s111_bound_tables.py"""
import json, csv, pickle
L = lambda n: json.load(open(f'work/{n}.json')); o, b7, sh, by, ga, pw, rl = L('s106_order'), L('s107_bounds'), L('s108_shift'), L('s109_beyond'), L('s110_gallows'), L('s102_power'), L('s102_real'); rows = []
for k, v in o.items():
    if 'contrast_excess' in v: rows.append(['T15 order contrast: ' + k, v['contrast_excess'], v['se'], v['ratio'], v['reading']]); print('order', k, v['contrast_excess'], v['se'], v['ratio'], v['reading'])
c1 = b7['C1 null for the first-glyph share (127 vords)']
for k, v in c1.items(): rows.append([f'C1 first-glyph share of {k}', v['share'], v['shuffled_refits']['sd'], v['shuffled_refits']['z'], f"labels permuted z {v['labels_permuted']['z']}; refits mean {v['shuffled_refits']['mean']}, max {v['shuffled_refits']['max']}"]); print('C1', k, v)
c2 = b7['C2 all breaks: gap after bench-initial against q/o/d-initial left vords']
for k, v in c2.items():
    if isinstance(v, dict) and 'contrast' in v: rows.append(['C2 ' + k, v['contrast'], v['se'], v['ratio'], f"{v['breaks']} breaks"]); print('C2', k, v['contrast'], v['se'], v['ratio'])
print('C2 reading', c2['reading']); c3 = b7['C3 language A against B on box widths']
for k in ('B pages, box widths', 'B pages, box widths, within lines', 'language A, hand 1, box widths', 'language A, hand 1, box widths, within lines'): v = c3[k]; rows.append(['C3 ' + k, v['contrast'], v['se'], v['ratio'], f"{v['breaks']} breaks"]); print('C3', k, v['contrast'], v['se'], v['ratio'])
print('C3 power', c3['power in language A: B box effect planted'], c3['reading']); a, bb = c3['language A, hand 1, box widths'], c3['B pages, box widths']; print('C3 margin', round(bb['contrast'] / 2 - (a['contrast'] + 2 * a['se']), 4))
for k, v in sh['quantiles of the layout residual: bench minus q/o/d'].items(): rows.append([f'shift: {k} percentile, bench minus q/o/d', v[0], v[1], round(v[0] / v[1], 1), '']); print('quantile', k, v)
print('tight', sh['tight breaks']['shares'], sh['tight breaks']['regression']['contrast'], sh['tight breaks']['regression']['se']); print('doubtful', sh['doubtful marks']['shares'], sh['doubtful marks']['regression']['contrast'], sh['doubtful marks']['regression']['se'], sh['doubtful marks']['regression']['ratio']); print('letter width px', sh['letter width in pixels (median over pages)'], 'so 0.0881 lw =', round(0.0881 * sh['letter width in pixels (median over pages)'], 2), 'px')
for k, v in by.items(): print('beyond', k, v)
g = ga['pooled, layout']; print('gallows', g['coefficients'], g['first_glyph_contrast_without_gallows'], g['first_glyph_contrast_with_gallows'], g['gallows_contrast_in_bench'], g['gallows_contrast_in_qod'], g['reading']); print('gallows shares', ga['leave-one-out share of the gap after, 127 vords'])
for nm in ('first_glyph_contrast_without_gallows', 'first_glyph_contrast_with_gallows', 'gallows_contrast_in_bench', 'gallows_contrast_in_qod'): rows.append(['gallows 2x2, layout: ' + nm.replace('_', ' '), g[nm][0], g[nm][1], g[nm][2], g['reading']])
r = rl['R role test']['lean, primary role']; print('role', r['E'], r['null_sd'], r['p'], r['reading'], '| planted 0.15:', pw['lean set by role, E -0.15']['role'])
with open('out/roles/T16c_first_glyph_bounds.csv', 'w', newline='') as fh: w = csv.writer(fh); w.writerow(['test', 'estimate', 'SE or null SD', 'ratio or z', 'note']); w.writerows(rows)
P = pickle.load(open('work/T16_results.pkl', 'rb')); P.update(order_bound=o, first_glyph_bounds=b7, shift=sh, beyond_first_glyph=by, gallows=ga); pickle.dump(P, open('work/T16_results.pkl', 'wb')); print('pickle keys', list(P))
