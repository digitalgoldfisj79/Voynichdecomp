"""T17: re-read every reported figure from the result files; write the tables, the junction table and the recovery pickle.  Usage: python3 -I s118_inner_tables.py"""
import json, csv, pickle
L = lambda n: json.load(open(f'work/{n}.json')); r, pw, dv, ho, bd, fj, ds = L('s115_real'), L('s115_power'), L('s115_dev_v3'), L('s115_heldout'), L('s116_bounds'), L('s117_first'), L('s115_design'); rows = []
raw = r['A raw shares, no controls']
for k, v in raw.items(): print('raw', k, v); rows.append(['raw: ' + k, v['separated_share'], '', '', f"{v['junctions']} junctions; median gap {v['median_gap_when_separated']}"])
for k, v in r['B steps (cluster SE only)'].items(): print('step', k, v); rows.append(['step: ' + k, v['b'], v['se'], v['ratio'], 'cluster SE'])
for k in ('C primary: same written word, same two glyphs at the same place', 'D with the glyph on either side fixed as well', 'E primary, page half 1', 'E primary, page half 2', 'H gap width where there is a gap (same page, same two glyphs at the same place; character widths)', 'I clearance (gap width, zero where the glyphs touch) in the primary model'):
    v = r[k]; print(k[:60], {q: v[q] for q in ('excess', 'se', 'null_sd', 'z', 'p', 'reading')}, 'bound', round(abs(v['excess']) + 2 * max(v['se'], v['null_sd']), 4)); rows.append([k, v['excess'], v['se'], v['z'], f"null SD {v['null_sd']}; p {v['p']}; {v['reading']}"])
print('classes', r['F three classes in the primary model (against cut by 20% or fewer)']); g = r['G plain-position baseline: same written word and same two glyphs, no position terms']
for k, v in g.items():
    if k != 'all six together': print('baseline', k, v); rows.append(['plain-position baseline: ' + k, v['b'], v['se'], v['ratio'], 'same written word, same two glyphs, no position terms'])
print('together', g['all six together'])
for k, v in r['K secondary: the same herbal A vord types wherever they are written'].items(): print('secondary', k, {q: v[q] for q in ('junctions', 'excess', 'se', 'null_sd', 'z', 'reading')}); rows.append(['secondary: ' + k, v['excess'], v['se'], v['z'], f"{v['junctions']} junctions; null SD {v['null_sd']}; {v['reading']}"])
for k, v in bd.items():
    if 'excess' in v: print('bound', k, {q: v[q] for q in ('junctions', 'excess', 'se', 'null_sd', 'z', 'reading')}); rows.append(['bound ' + k, v['excess'], v['se'], v['z'], f"{v['junctions']} junctions; {v['reading']}"])
    elif 'difference_within_glyph_pair' in v: print('bound', k, v); rows.append(['bound ' + k, v['difference_within_glyph_pair'], v['se'], v['ratio'], f"cut {v['cut']}; not cut {v['not_cut']}; {v['pairs_with_both']} pairs"])
for k, v in fj.items():
    if 'first_junction' in v: print('split', k, v); rows.append(['first junction: ' + k, *v['first_junction'], '']); rows.append(['later junctions: ' + k, *v['later_junctions'], ''])
print('first-junction pairs', fj['first junction, pairs with 10 of each kind (not cut: n, share; cut: n, share)'])
with open('out/inner/T17_summary.csv', 'w', newline='') as fh: w = csv.writer(fh); w.writerow(['line', 'estimate (difference in separated share unless stated)', 'SE', 'ratio or z', 'note']); w.writerows(rows)
with open('out/inner/T17_seven_pairs.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['glyph pair', 'not cut: junctions', 'not cut: share with a gap', 'undecided: junctions', 'undecided: share', 'cut: junctions', 'cut: share', 'cut minus not cut'])
    for k, v in r['J glyph pairs with 30 junctions of each kind (not cut / undecided / cut: junctions, separated share)'].items(): w.writerow([k, v[0][0], v[0][1], v[1][0], v[1][1], v[2][0], v[2][1], round(v[2][1] - v[0][1], 4)]); print('pair', k, v, round(v[2][1] - v[0][1], 4))
with open('out/inner/T17_power.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['sample', 'model', 'planted', 'draws', 'found (MARKED)', 'mean read back', 'SD'])
    for src, nm in ((pw, 'power'), (dv, 'dev'), (ho, 'held-out')):
        for k, v in src.items():
            if 'planted' in k or 'nothing planted' in k:
                smp, rest = k.split(' model '); md = rest[0]; pl = rest.split('planted ')[-1] if 'nothing' not in rest else '0'; w.writerow([smp, md, pl, v['draws'], v['readings'].get('MARKED', 0), v.get('mean_excess', v.get('null_mean')), v.get('sd_excess', v.get('null_sd'))])
for k in ('all herbal A pages model P: planted 0.05', 'all herbal A pages model P: planted 0.075', 'all herbal A pages model P: planted 0.1', 'secondary sample, every atlas page model P: planted 0.075'): print('power', k, pw[k])
for nm, src in (('dev', dv), ('held-out', ho)):
    k = [q for q in src if 'positive control' in q][0]; print('positive control', nm, src[k])
J = pickle.load(open('work/T17_junctions.pkl', 'rb'))['J']
with open('out/inner/T17_junctions_herbalA.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['folio', 'box', 'line', 'word', 'glyph units', 'junction', 'left glyph', 'right glyph', 'share of 20 trees that cut here', 'gap recorded (1/0)', 'gap width (character widths)'])
    for x in J:
        if x['herbA'] and x['tree']: w.writerow([x['f'], x['box'], x['line'], x['word'], x['n'], x['i'], x['a'], x['b'], x['c'], x['sep'], x['w']])
pickle.dump(dict(real=r, power=pw, dev=dv, heldout=ho, bounds=bd, first_junction=fj, design=ds, dev_v1=L('s115_dev_v1'), dev_v2=L('s115_dev_v2')), open('work/T17_results.pkl', 'wb')); print('rows', len(rows))
