"""T33, final tables with the drawing breaks taken out.  Usage: python3 s204_clean.py herbal | elsewhere"""
import sys; PART = sys.argv[1] if len(sys.argv) > 1 else "none"; _P = PART
exec(compile(open('/home/claude/scripts/s201_wide_elsewhere.py').read().split("\nif __name__ ==", 1)[0], 's201', 'exec'), globals()); PART = _P
import csv
FILES['ZL'] = 'ext2/voynich-units/data/voynich-units/ZL3b.txt'; ND = pickle.load(open('work/T33_marks_nodraw.pkl', 'rb')); AZ = lambda x: re.fullmatch('[a-z]+', x)
def sets4(keep, width):
    """clean spaces with their widths, the vords on both sides, line starts and line ends of the same pages"""
    A = [r for r in pickle.load(open('work/s76_breaks.pkl', 'rb'))['rows'] if 'P' in r['u'] and keep(r)]; nb = collections.Counter((r['f'], r['ln']) for r in A); X = [r for r in A if r['kind'] == 0 and ND.get((r['f'], r['ln'], r['i'])) == 1 and 0 < r['i'] < nb[(r['f'], r['ln'])] - 1 and AZ(r['L']) and AZ(r['R']) and width(r) is not None]
    w = np.array([min(width(r), 3.0) for r in X]); e = typical(w, [r['f'] for r in X], [U(r['L'])[-1] for r in X], [U(r['R'])[0] for r in X]); T = text({r['f'] for r in A}); LS, LE = [], []
    for r in A:
        t = T.get((r['f'], str(r['ln'])))
        if t is None: continue
        if r['i'] == 0 and not t['first'] and AZ(r['L']): LS.append((r['f'], U(r['L']), 1))
        if r['i'] == nb[(r['f'], r['ln'])] - 1 and not t['last'] and AZ(r['R']): LE.append((r['f'], U(r['R']), 1))
    return X, w, e, nb, T, LS, LE, [(r['f'], U(r['R']), r['i'] + 2) for r in X], [(r['f'], U(r['L']), nb[(r['f'], r['ln'])] + 1 - r['i']) for r in X]
def both(nm, R, Lb, LS, LE, m, rg, reps=150): say(nm + ': vord after', *take(R, LS, m, rg, False, reps)); say(nm + ': vord before', *take(Lb, LE, m, rg, True, reps))
def inkw():
    K = pickle.load(open('work/T33_inkkey_nodraw.pkl', 'rb')); P = json.load(open('work/T14_pages_scale.json')); ok = {f for f, p in P.items() if p['cw'] >= 13 and p.get('gaps')}; D = {}
    for r in csv.DictReader(open('work/T14_ink_v2.csv')):
        k = K[int(r['id'])]
        if k['f'] in ok and r['E4_gap'] != 'nan' and k['mark'] == 1: D[(k['f'], int(k['line']), int(k['i']) - 1)] = float(r['E4_gap']) / P[k['f']]['cw']
    return D
if __name__ == '__main__':
    rg = np.random.default_rng(3204); OUT = {}
    if PART == 'herbal':
        pages = herbal_pages(); X, w, e, nb, T, LS, LE, R, Lb = sets4(lambda r: r['f'] in pages, lambda r: r['w']); q = lambda a: e >= np.quantile(e, a); lo = e <= np.quantile(e, .2); print(f'HERBAL A, drawing breaks out: {len(X)} spaces; widest fifth {np.median(w[q(.8)]):.2f} characters, tenth {np.median(w[q(.9)]):.2f}, twentieth {np.median(w[q(.95)]):.2f}; the rest {np.median(w[~q(.8)]):.2f}')
        for nm, m in (('widest fifth', q(.8)), ('widest tenth', q(.9)), ('widest twentieth', q(.95)), ('narrowest fifth', lo)): both(nm, R, Lb, LS, LE, m, rg)
        D = after_before(pages); AP = [(p, b, i + 2) for p, a, b, i, lf, rl in D if not rl]; BP = [(p, a, 4) for p, a, b, i, lf, rl in D if not lf]; both_draw = (take(R + AP, LS, np.r_[np.zeros(len(R), bool), np.ones(len(AP), bool)], rg, False, 150), take(Lb + BP, LE, np.r_[np.zeros(len(Lb), bool), np.ones(len(BP), bool)], rg, True, 150)); say('yardstick, at a drawing: vord after', *both_draw[0]); say('yardstick, at a drawing: vord before', *both_draw[1])
        has = np.array([len(T[(r['f'], str(r['ln']))]['S']) > 1 for r in X])
        for nm, h in (('lines with no drawing', ~has), ('lines with a drawing', has)):
            ix = np.where(h)[0]; sub = lambda V: [V[i] for i in ix]; ee = e[ix]; both(f'{nm}, widest fifth', sub(R), sub(Lb), LS, LE, ee >= np.quantile(ee, .8), rg); say(f'{nm}, narrowest fifth: vord after', *take(sub(R), LS, ee <= np.quantile(ee, .2), rg)); s = slope([X[i] for i in ix], w[ix], 'R', rg); s2 = slope([X[i] for i in ix], w[ix], 'L', rg); print(f'      space per extra glyph: vord after {s[0]:+.3f} (SE {s[1]:.3f}), vord before {s2[0]:+.3f} ({s2[1]:.3f}), n {s[2]}'); OUT[f'slope {nm}'] = [s, s2]
        g = fifths(e); f = lambda V: f'{np.mean([len(v) for v in V]):.2f} (SE {np.std([len(v) for v in V]) / len(V) ** .5:.2f})'; print('   glyphs in the vord after, by fifths: ' + '  '.join(f([v[1] for v, z in zip(R, g) if z == j]) for j in range(5)) + ' | line starts ' + f([v[1] for v in LS])); print('   glyphs in the vord before, by fifths: ' + '  '.join(f([v[1] for v, z in zip(Lb, g) if z == j]) for j in range(5)) + ' | line ends ' + f([v[1] for v in LE]) + ' | before a drawing ' + f([v[1] for v in BP]))
        OUT['length after'] = [[float(np.mean([len(v[1]) for v, z in zip(R, g) if z == j])) for j in range(5)], float(np.mean([len(v[1]) for v in LS]))]
        # quimqu's marks of a fresh start, with and without a clash before; widths freed of page and glyph before only, then of the glyph after too
        er = typical(w, [r['f'] for r in X], [U(r['L'])[-1] for r in X])
        for lab, z in (('next glyph left in', er), ('next glyph taken out', e)):
            for cl, c in (('after -y or -o', np.array([U(r['L'])[-1] in ('y', 'o') for r in X])), ('after other endings', np.array([U(r['L'])[-1] not in ('y', 'o') for r in X]))):
                g3 = np.digitize(z, np.quantile(z, [1 / 3, 2 / 3])); o = [fronted([v[1] for v, a, b in zip(R, g3, c) if a == j and b]) for j in range(3)]; OUT[f'fresh {lab} {cl}'] = o; print(f'   {lab}, {cl:20s}: q- among o- and qo- vords ' + ' '.join(f'{x[0]:.0%} ({x[1]})' for x in o) + ' | tall-sign vords fronted by y, o, qo ' + ' '.join(f'{x[2]:.0%} ({x[3]})' for x in o) + '   (narrow, middle, wide)')
        K = ('ch', 'sh', 'd', 'o', 'q', 'y', 's', 'G', 'F', 'x'); pl = np.array([min(max(v[2], 3), 6) for v in R]); sh = lambda V: [float(np.mean([key(v[1], False) == k for v in V])) for k in K]; top = q(.8); pw = np.array([np.mean(pl[top] == j) for j in range(3, 7)]); base = sum(pw[j - 3] * np.array(sh([v for v, a, b in zip(R, pl, top) if a == j and not b])) for j in range(3, 7)); TB = {'ordinary spaces, same places': base.tolist(), 'widest fifth': sh([v for v, z in zip(R, top) if z]), 'narrowest fifth': sh([v for v, z in zip(R, lo) if z]), 'after a drawing': sh(AP), 'line starts': sh(LS)}; OUT['shares'] = TB; print('   first glyph, %:                 ' + ' '.join(f'{k:>5s}' for k in ('ch', 'sh', 'd', 'o', 'q', 'y', 's', 'tall', 'fused', 'other'))); [print(f'   {k:30s} ' + ' '.join(f'{100 * x:5.1f}' for x in v)) for k, v in TB.items()]
    if PART == 'elsewhere':
        IK = inkw(); hp = herbal_pages()
        for nm, keep, width in (('hand 1, its other pages', lambda r: r['H'] == '1' and r['Lang'] == 'A' and r['f'] not in hp, lambda r: r['w']), ('hand 1, all pages', lambda r: r['H'] == '1' and r['Lang'] == 'A', lambda r: r['w']), ('hands 2 and 3, boxes', lambda r: r['H'] in '23' and r['Lang'] == 'B', lambda r: r['w']), ('hands 2 and 3, ink', lambda r: r['H'] in '23' and r['Lang'] == 'B', lambda r: IK.get((r['f'], r['ln'], r['i'])))):
            X, w, e, nb, T, LS, LE, R, Lb = sets4(keep, width); q = lambda a: e >= np.quantile(e, a); print(f'\n{nm}: {len(X)} spaces; widest fifth {np.median(w[q(.8)]):.2f} characters, the rest {np.median(w[~q(.8)]):.2f}; line starts {len(LS)}')
            both(f'{nm}, widest fifth', R, Lb, LS, LE, q(.8), rg, 60); both(f'{nm}, widest tenth', R, Lb, LS, LE, q(.9), rg, 60); both(f'{nm}, narrowest fifth', R, Lb, LS, LE, e <= np.quantile(e, .2), rg, 60); s = slope(X, w, 'R', rg); s2 = slope(X, w, 'L', rg); print(f'      space per extra glyph: vord after {s[0]:+.3f} (SE {s[1]:.3f}), vord before {s2[0]:+.3f} ({s2[1]:.3f})'); OUT[f'slope {nm}'] = [s, s2]
    json.dump(OUT, open(f'work/T33_clean_{PART}.json', 'w'), indent=1)
