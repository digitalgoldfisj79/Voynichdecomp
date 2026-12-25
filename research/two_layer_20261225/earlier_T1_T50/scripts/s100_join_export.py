"""T15: export the labelled breaks and the vord table; add the order bound to the recovery pickle.  Usage: python3 -I s100_join_export.py"""
import csv, json, pickle
K = pickle.load(open('work/T14_key.pkl', 'rb')); LAB = pickle.load(open('work/T15_labels.pkl', 'rb')); PG = json.load(open('work/T14_pages_scale.json')); n = 0
with open('out/joins/T15_breaks_with_labels.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['folio', 'line', 'left vord (box source)', 'right vord (box source)', 'hand', 'ZL mark (0 none, 1 plain, 2 doubtful)', 'ink gap in page letter widths', 'joined form is a vord on another leaf', 'reversed order is a vord on another leaf', 'joined tokens on other leaves', 'split tokens on other leaves', 'joined share'])
    for r in sorted(csv.DictReader(open('work/T14_ink_v2.csv')), key=lambda r: (K[int(r['id'])]['f'], K[int(r['id'])]['line'], K[int(r['id'])]['i'])):
        i = int(r['id']); k = K[i]; c = PG[k['f']]['cw']; l = LAB[i]
        if c < 13 or r['E4_gap'] == 'nan': continue
        w.writerow([k['f'], k['line'], k['L'], k['R'], k['H'], k['mark'], round(float(r['E4_gap']) / c, 3), l['J'], l['Jrev'], l['joined'], l['split'], '' if l['share'] is None else round(l['share'], 3)]); n += 1
o = json.load(open('work/s99_order.json'))
with open('out/joins/T15_gap_after_and_before_common_vords.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['vord', 'breaks as left vord', 'gap after it (layout residual)', 'SE', 'breaks as right vord', 'gap before it (layout residual)', 'SE', 'after minus before']); w.writerows(o['gap after and before the commonest vords (layout residuals)'])
P = pickle.load(open('work/T15_results.pkl', 'rb')); P['order_bound'] = o; pickle.dump(P, open('work/T15_results.pkl', 'wb')); print('breaks exported', n, '| pickle keys', list(P))
