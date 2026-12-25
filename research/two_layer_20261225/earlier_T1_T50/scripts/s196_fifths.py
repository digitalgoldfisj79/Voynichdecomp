"""T32, descriptive: strength of the join by fifths of the space, at drawings and line ends, both languages; and which part of the left vord's rest carries LEFT-FAR.   Usage: python3 s196_fifths.py"""
import sys; sys.argv = ['x', 'none']; exec(compile(open('/home/claude/scripts/s195_scale.py').read().rsplit("if __name__ ==", 1)[0], 's195', 'exec'), globals())
from s179_stretches import FILES, clean, UNIT as UN
def lines_of(layer, pages):
    """(page, starts a paragraph, [stretches]) for any set of pages"""
    out = []; keep = False
    for l in open(FILES[layer], encoding='utf-8', errors='replace'):
        m = re.match(r'<(f\w+)>\s+<!(.*)>', l)
        if m: keep = m.group(1) in pages; continue
        m = re.match(r'<(f\w+)\.(\w+),(.)(P\w)>\s+(.*)', l)
        if not m or not keep: continue
        t = re.sub(r'<%>|<\$>|<[^>]*>', '', clean(m.group(5).replace('<->', '|').replace('<~>', '|'))); S = [[UN.findall(re.sub(r'[^a-z]', '', w)) for w in re.split(r'[.,\s]+', p)] for p in t.split('|')]; S = [[w for w in s if w] for s in S]; S = [s for s in S if s]
        if S: out.append((m.group(1), '<%>' in m.group(5), S))
    return out
if __name__ == '__main__':
    one, two, ink = sets(); OK = {p[0] for p in herbal_pairs()[0]}; OUT = {}; rg = np.random.default_rng(3196)
    for nm, Y in (('herbal A', [y for y in one if y['pg'] in OK]), ('hands 2 and 3, boxes', two), ('hands 2 and 3, ink', ink)):
        pg, l, f = [y['pg'] for y in Y], [y['L'][-1] for y in Y], [y['R'][0] for y in Y]; w = np.array([y['w'] for y in Y]); e = resid(w, l, f, pg); b = np.digitize(e, np.quantile(e, [.2, .4, .6, .8])); T = J2(list(zip(pg, l, f)), set(pg)); o = dict(fifths=[strength(T, pg, l, f, b == k) for k in range(5)], widths=[float(np.median(w[b == k])) for k in range(5)], tenth=strength(T, pg, l, f, e >= np.quantile(e, .9)), tenth_width=float(np.median(w[e >= np.quantile(e, .9)]))); R = lines_of('ZL', set(pg)); D = [(p, s[j][-1][-1], s[j + 1][0][0]) for p, _, s in R for j in range(len(s) - 1)]; E = [(u[0], u[2][-1][-1][-1], v[2][0][0][0]) for u, v in zip(R, R[1:]) if u[0] == v[0] and not v[1]]
        o['drawing'] = strength(T, *zip(*D)) if len(D) > 60 else None; o['line end'] = strength(T, *zip(*E)); OUT[nm] = o; print(f'\n{nm}: strength of the join, narrowest to widest fifth: ' + ', '.join(f'{x[0]:.2f} (SE {x[1]:.2f}; {q:.2f} characters)' for x, q in zip(o['fifths'], o['widths'])) + f' | widest tenth {o["tenth"][0]:.2f} ({o["tenth"][1]:.2f}; {o["tenth_width"]:.2f})' + (f' | drawing {o["drawing"][0]:.2f} ({o["drawing"][1]:.2f}, {o["drawing"][2]})' if o['drawing'] else '') + f' | line end {o["line end"][0]:.2f} ({o["line end"][1]:.2f}, {o["line end"][2]})', flush=True)
    for nm, Y in (('herbal A', [y for y in one if y['pg'] in OK]), ('hands 2 and 3, ink', ink), ('hands 2 and 3, boxes', two)):
        L = Links([(y['pg'], y['L'], y['R']) for y in Y]); _, rt, t = L.best(L.TOUCH, False, [], (1, 3, 10, 30)); w = np.array([y['w'] for y in Y]); F1 = Frame(Y, True); o = {}
        for k, lab in ((1, 'first glyph'), (2, 'last but one'), (3, 'length')): _, r, g = L.best(L.TOUCH + [(k, 0)], False, [rt], (10, 30, 100)); x = g - t; b = F1.slope(w, x); o[lab] = [float(x.mean()), *b]
        OUT['rest of the left vord, ' + nm] = o; print(f'\n{nm}: what the rest of the left vord adds to the next first glyph, bits, and its slope with the space: ' + ' | '.join(f'{k} {v[0]:+.4f} bits, slope {v[1]:+.3f} (SE {v[2]:.3f})' for k, v in o.items()), flush=True)
    json.dump(OUT, open('work/T32_fifths.json', 'w'), indent=1)
