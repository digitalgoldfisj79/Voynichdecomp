"""T33: tables for the package, all read from the result files.   Usage: python3 s213_tables.py"""
import json, csv
W = '/home/claude/work/'; O = '/home/claude/out/wide_space/'; J = lambda f: json.load(open(W + f)); r2 = lambda v: round(v, 2)
def put(name, head, rows): w = csv.writer(open(O + name, 'w', newline='')); w.writerow(head); w.writerows(rows); print(name, len(rows))
C, E = J('T33_clean_herbal.json'), J('T33_clean_elsewhere.json'); rows = []
for tag, D in (('herbal A', C), ('other pages', E)):
    for k, v in D.items():
        if isinstance(v, list) and len(v) == 3 and isinstance(v[0], int): rows.append([tag, k, v[0], *map(r2, v[1][:4]), round(v[1][4], 1), *map(r2, v[2][:4]), round(v[2][4], 1)])
put('T33_answer.csv', ['pages', 'spaces', 'n', 'touching glyph: weight', 'SE', '95% from', '95% to', 'planted 0 and 0.72, SD apart', 'rest of the vord: weight (decides)', 'SE', '95% from', '95% to', 'planted 0 and 0.72, SD apart'], rows)
S = J('T33_share.json'); put('T33_share_of_hidden_line_ends.csv', ['measure', 'reading', 'SE', 'share of hidden line ends', '95% from', '95% to', 'planted 0 and 72%, SD apart'], [[k, r2(v['raw']), r2(v['se']), *map(r2, v['share']), round(v['sd_apart'], 1)] for k, v in S.items() if k != 'needed'])
F, G = J('T33_fronted_raw.json'), J('T33_fronted.json'); rows = []
for k, v in F.items():
    if 'line starts' in k: rows.append([k, 'line starts', v[1], round(100 * v[0] / v[1])])
    else: rows += [[k, n, b, round(100 * a / b)] for n, (a, b) in zip(('narrowest fifth', '2nd fifth', '3rd fifth', '4th fifth', 'widest fifth', 'widest tenth'), v)]
rows.append(['herbal A', 'after a drawing', G['after a drawing'][0][2], round(100 * G['after a drawing'][0][0])]); put('T33_small_sign_in_front.csv', ['pages and how the widths were treated', 'vords after', 'ch- and sh- vords', '% with a small sign in front'], rows)
put('T33_first_glyphs_percent.csv', ['vords after', 'ch', 'sh', 'd', 'o', 'q', 'y', 's', 'k t p f', 'cth ckh cph cfh', 'other'], [[k] + [round(100 * x, 1) for x in v] for k, v in C['shares'].items()])
a, b = J('T32_fifths.json'), J('nodraw_T32_fifths.json'); rows = []
for k in ('herbal A', 'hands 2 and 3, boxes', 'hands 2 and 3, ink'):
    for i, n in enumerate(('narrowest fifth', '2nd fifth', '3rd fifth', '4th fifth', 'widest fifth')): rows.append([k, 'strength of the link, ' + n, r2(a[k]['fifths'][i][0]), r2(b[k]['fifths'][i][0]), r2(b[k]['fifths'][i][1])])
    rows.append([k, 'strength of the link, widest tenth', r2(a[k]['tenth'][0]), r2(b[k]['tenth'][0]), r2(b[k]['tenth'][1])])
a, b = J('T31b_width.json'), J('nodraw_T31b_width.json')
for i, n in enumerate(('narrow', 'middle', 'wide')): rows.append(['herbal A', f'link in bits, {n} third (T31b)', round(a['thirds of the freed width']['join'][i], 3), round(b['thirds of the freed width']['join'][i], 3), round(b['thirds of the freed width']['se'][i], 3)])
a, b = J('T32A_vms.json'), J('nodraw_T32A_vms.json'); x, y = a['herbal A (ZL)'], b['herbal A (ZL), no drawing breaks']
for k, n in (('touch', 'touching glyphs'), ('left', "left vord's far glyphs"), ('right', "right vord's far glyphs"), ('both', 'both far')): rows.append(['herbal A', f'link in bits, {n}', round(x[k][0], 4), round(y[k][0], 4), round(y[k][1], 4)])
rows.append(['herbal A', 'share of the link at the touching glyphs', r2(x['share']), r2(y['share']), '']); put('corrected_figures_of_22_December.csv', ['pages', 'figure', 'as reported 22 December', 'with drawings taken out', 'SE'], rows)
K = J('T33_check.json'); put('T33_separate_code_check.csv', ['pages', 'vord', 'weight', 'SE', '95% from', '95% to', 'n'], [[p, k, *map(r2, v[:4]), v[4]] for p, o in K.items() for k, v in o.items()])
