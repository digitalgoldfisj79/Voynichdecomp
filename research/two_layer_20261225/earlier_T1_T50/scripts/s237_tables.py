"""T34: every table of the package, written from the saved result files and from the per-space data (no number typed by hand).   Usage: python3 s237_tables.py"""
import sys; exec(compile(open('/home/claude/scripts/s224_dip_bounds.py').read().rsplit("if __name__ ==", 1)[0], 's224', 'exec'), globals())
J_ = lambda n: json.load(open(f'work/T34/{n}.json')); D = 'out/pen_dip/'
def put(name, head, rows): csv.writer(open(D + name, 'w', newline='')).writerows([head] + rows); print(f'{name:38s} {len(rows)} rows')
r2 = lambda v: '' if v is None or v != v else round(float(v), 3)
if __name__ == '__main__':
    real, bo, mo, se, qa, gu, sc, mi, rd_, pl, wh, po = (J_(n) for n in ('real', 'bounds', 'more', 'sens', 'q_or_all', 'qo_guard', 'second_code', 'misread', 'readers', 'placebo', 'where', 'power_slope')); T = []
    add = lambda q, nm, b, s, n='', kind='': T.append([kind, q, nm, n, r2(b), r2(s), round(abs(b / s), 1)])
    for nm, o in real['Q2'].items(): add('whole link', nm, o['b'][1], o['se'][1], o['n'], 'registered')
    for nm, k in (('far ink (1.2 letters or more from the space)', '(1) FAR INK'), ('place in line and both lengths added', '(4) with place in line and both lengths'), ('jumps swapped among spaces with the same glyph before', 'swap same glyph before'), ('jumps swapped among spaces with the same glyph after', 'swap same glyph after')): add('whole link', nm, *bo[k], '', 'bound')
    for k in ('far ink, freed of the three nearest glyphs AS A UNIT', 'near and far ink together', 'narrow third of spaces, frozen measure', 'middle third of spaces, frozen measure', 'wide third of spaces, frozen measure', 'half of the pages, one', 'half of the pages, other'): add('whole link', k, *mo[k], '', 'bound')
    for k in ('hand 2, bathing pages', 'hand 2, other pages', 'hand 3, star pages'): add('whole link', k + ' (near and far ink)', wh[k][0], wh[k][1], wh[k][2], 'by pages')
    for k, v in se.items():
        if k != 'labels only': add('whole link', k, *v, '', 'my choices changed')
    for k, v in qa.items():
        if isinstance(v, list) and len(v) == 2 and isinstance(v[0], list) and len(v[0]) == 3: add('split by opening', k, v[0][1], v[1][1], '', 'post hoc')
    for k, v in gu.items():
        if k.startswith('inside page'): add('compared inside page and width', k[14:], v[0], v[1], v[3], 'post hoc')
        elif isinstance(v, list) and len(v) == 3 and isinstance(v[2], int) and k != 'overall': add('only qo- or o-', k, v[0], v[1], v[2], 'post hoc')
    for k, v in sc.items():
        if isinstance(v, list): add('separate code', k, *v, 'check')
    for k, v in mi.items():
        if not k.startswith('5b'): add('ink before the space added', k, v[0][1], v[1][1], v[2], 'misreading bound')
    for k, v in rd_.items():
        if 'all readers agree' in k: add('only where all readers agree', k, v[0][1], v[1][1], v[2], 'misreading bound')
    for k, v in pl.items():
        if k.startswith('inside'): continue
        for w in ('here', 'one space earlier', 'one space later'): add('placebo', f'{k}: dip {w}', *v[w], v['n'], 'placebo')
    put('loss_at_dips_all_runs.csv', ['kind of run', 'question', 'run', 'spaces', 'share of the link lost at a dip (0 none, -1 all)', 'SE', 'distance from 0 in SE'], T)
    A = [];
    for k, v in qa.items():
        if k.startswith('qo share'): A.append([k[15:]] + [x for q in v for x in (r2(q[0]), r2(q[1]), q[2])])
    put('qo_share_after_each_ending.csv', ['ending before'] + [f'{g}: {c}' for g in ('at a dip', 'no dip', 'narrowest fifth of spaces', 'widest fifth of spaces') for c in ('qo- share of qo- and o-', 'SE', 'spaces')], A)
    put('qo_share_by_fifths_of_the_jump.csv', ['measure and ending', 'fifth (1 much lighter, 5 much darker)', 'qo- share', 'SE', 'spaces'], [[k[7:], i + 1, r2(a), r2(b), n] for k, v in gu.items() if k.startswith('fifths') for i, (a, b, n) in enumerate(v)])
    put('strength_by_fifths_of_the_jump.csv', ['measure', 'fifth (1 much lighter, 5 much darker)', 'strength of the link (1 = ordinary spaces)', 'SE'], [[k[7:], i + 1, r2(a), r2(b)] for k, v in bo.items() if k.startswith('fifths') for i, (a, b) in enumerate(v)] + [['5b: ' + k[3:], '', r2(v[0]), r2(v[1])] for k, v in mi.items() if k.startswith('5b')])
    put('dips_by_width_of_the_space.csv', ['width measured by', 'fifth (1 narrowest)', 'median width in letters', 'chance of a dip', 'share in the top tenth of jumps'], [[k[3:], i + 1, r2(o['width'][i]), r2(o['by_fifth'][i]), r2(o['top_tenth'][i])] for k, o in real.items() if k.startswith('Q1') for i in range(5)])
    put('dips_inside_vords_and_spacing.csv', ['what', 'value', 'compare with', 'note'], [[f'rises above {k[3:]} at a space', r2(v[0]), r2(v[1]), 'falls of the same size'] for k, v in wh.items() if k.startswith('Q3')] + [[f'rises above {k[3:]} per step inside a vord', r2(v[2]), r2(v[3]), f'falls; {v[4]:.2f} steps per vord'] for k, v in wh.items() if k.startswith('Q3')] + [[f'labelled dips at two spaces running, {k[5:]}', r2(v[1]), r2(v[2]), f'at random, SD {v[3]:.3f}; {v[0]} dips, mean gap {v[4]:.2f} vords'] for k, v in wh.items() if k.startswith('gaps')] + [[f'likeness of ink {i + 1} vords apart', r2(wh['likeness'][0][i]), r2(wh['likeness'][1][i]), f"order shuffled inside the line, SD {wh['likeness'][2][i]:.4f}"] for i in range(6)])
    put('other_readers.csv', ['reader', 'glyph before differs from Takahashi, at dips', 'spaces', 'glyph after differs, at dips', 'spaces', 'glyph before differs, no dip', 'spaces', 'glyph after differs, no dip', 'spaces'], [[k.split()[0]] + [r2(x) if i % 2 == 0 else x for t in ('at a dip', 'no dip') for i, x in enumerate(v[t])] for k, v in rd_.items() if 'differs' in k])
    put('planted_breaks.csv', ['share of true dips at which the link was broken by hand', 'reads as', 'SD'], [[k, r2(v[0]), r2(v[1])] for k, v in po.items()])
    # one row for every space
    X = load4(); fj = farjump()[0]; Y = labels(); pd, _ = dipodds(np.array([x['J'] for x in X])); w = {0: 'no', 1: 'perhaps', 2: 'clear'}; put('every_space.csv', ['page', 'hand', 'line', 'place in line', 'vord before', 'vord after', 'space in letters (ink)', 'space in letters (boxes)', 'space freed of page and glyphs', 'darkness before (log)', 'darkness after (log)', 'jump freed (near ink)', 'jump freed (far ink)', 'chance of a dip', 'my label by eye'], [[x['pg'], x['H'], x['line'], x['i'], ''.join(x['L']), ''.join(x['R']), r2(x['w']), r2(x['box']), r2(x['e']), r2(x['bef']), r2(x['aft']), r2(x['J']), r2(fj.get(x['id'], float('nan'))), r2(p), w.get(Y.get(x['id']), '')] for x, p in zip(X, pd)])
