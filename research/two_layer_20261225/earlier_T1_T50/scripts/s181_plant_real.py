"""T31 on herbal A.  Usage: python3 s181_plant_real.py power | real      (ZL and Takahashi's file IT2a)"""
import sys; MODE2 = sys.argv[1]; sys.argv = ['x', 'none']; exec(compile(open('/home/claude/scripts/s180_plant.py').read().rsplit("if __name__ ==", 1)[0], 's180', 'exec'), globals())
from s179_stretches import stretches
from concurrent.futures import ProcessPoolExecutor
def load(layer):
    src = open('scripts/s147_row_test.py').read().split("rg = np.random.default_rng(20262600")[0]; ns = {'__name__': 'R'}; sys.argv = ['x', 'real']; exec(compile(src, 's147', 'exec'), ns); ok = {p for p, _, _ in ns['herbalA']('ZLZB')}
    return [r for r in stretches(layer) if r['page'] in ok]
def pw(a):
    layer, l = a; R = load(layer); M = Place([(r['page'], r['S']) for r in R]); SZ = [tuple(len(s) for s in r['S']) for r in R if len(r['S']) > 1]; return layer, l, [weight(planted(M, SZ, l, np.random.default_rng([310, int(l * 100), k]))) for k in range(100)]
if __name__ == '__main__':
    if MODE2 == 'power':
        with ProcessPoolExecutor(2) as ex: X = list(ex.map(pw, [(y, l) for y in ('ZL', 'IT') for l in (0, .25, .5, .75, 1)]))
        OUT = {}; [OUT.setdefault(y, {}).__setitem__(str(l), v) for y, l, v in X]; json.dump(OUT, open('work/T31_power.json', 'w'))
        for y in OUT:
            m = {l: (np.mean(v), np.std(v)) for l, v in OUT[y].items()}; print(f'{y}: restarts planted in herbal A\'s own uninterrupted lines -> weight found: ' + ' | '.join(f'{l}: {a:+.2f} (SD {b:.2f})' for l, (a, b) in m.items()) + f' | 0 and 1 stand {(m["1"][0] - m["0"][0]) / max(m["1"][1], m["0"][1]):.1f} SD apart')
    else:
        PW = json.load(open('work/T31_power.json')); OUT = {}; NAMES = ('ch', 'sh', 'd', 'o', 'q', 'y', 's', 'k t p f', 'fused gallows', 'other')
        for y in ('ZL', 'IT'):
            rg = np.random.default_rng(3131); R = load(y); M = Place([(r['page'], r['S']) for r in R]); by = score(M); rows = [x for v in by.values() for x in v]; raw = weight(rows); B = boot(by, rg); xs = [0, .25, .5, .75, 1]; ys = [float(np.mean(PW[y][str(l) if l not in (0, 1) else str(int(l))])) for l in xs]
            sl, ic = np.polyfit(xs, ys, 1); cal = lambda v: (v - ic) / sl; lo, hi = np.quantile(B, [.025, .975]); print(f'\n{y}: lines with a drawing {len(M.cut)}, vords scored {len(rows)} on {len(by)} pages | weight as found {raw:+.2f} (SE {B.std():.2f}); read off the planted curve {cal(raw):+.2f}, 95% {cal(lo):+.2f} to {cal(hi):+.2f}')
            by1 = {p: [x for x in v if x[2] == 2] for p, v in by.items()}; by2 = {p: [x for x in v if x[2] > 2] for p, v in by.items()}; by1 = {p: v for p, v in by1.items() if v}; by2 = {p: v for p, v in by2.items() if v}; w1, w2 = weight([x for v in by1.values() for x in v]), weight([x for v in by2.values() for x in v]); b1, b2 = boot(by1, rg), boot(by2, rg); print(f'   second vord after the drawing only: {sum(map(len, by1.values()))} vords, weight {w1:+.2f} (SE {b1.std():.2f}) | third and later: {sum(map(len, by2.values()))} vords, {w2:+.2f} (SE {b2.std():.2f})')
            g = np.array([x[4] for x in rows]); far = np.array([x[3] for x in rows]); un = [(i, kind(ws[i - 1])) for p in M.pages for ws in M.whole[p] if len(ws) >= 5 for i in range(2, len(ws))]; ui = np.array([a for a, _ in un]); uk = np.array([b for _, b in un]); w = np.bincount(np.minimum(far, 12), minlength=13); lateshare = np.array([[np.mean(uk[np.minimum(ui, 12) == i] == k) if (np.minimum(ui, 12) == i).any() else 0 for k in range(K)] for i in range(13)]); late = (w[:, None] * lateshare).sum(0) / w.sum(); kk = np.bincount([x[2] for x in rows], minlength=13)[:13]; fresh = (kk[:, None] * lateshare).sum(0) / kk.sum()
            print('   first glyph: after the drawing | expected if the count carries on | if it starts again (no page correction)'); [print(f'      {NAMES[k]:14s} {np.mean(g == k):6.1%}   {late[k]:6.1%}   {fresh[k]:6.1%}') for k in range(K)]
            J = Join(M); I = J.keep(pairs(M, 'inside')); A = J.keep(pairs(M, 'across')); last = {}; X = []
            for a, b in zip(R, R[1:]):
                if a['page'] == b['page'] and not b['first']: X.append((a['page'], a['S'][-1][-1][-1], kind(b['S'][0][0])))
            Lb = J.keep(X); bi, ba, bl = (bboot(o, rg) for o in (I, A, Lb)); print(f'   join by the inside table, bits a pair: inside the line {bits(I):.3f} (SE {bi.std():.3f}, {sum(n for _, n in I.values())} pairs) | across a drawing {bits(A):.3f} (SE {ba.std():.3f}, {sum(n for _, n in A.values())}) | across the line break {bits(Lb):.3f} (SE {bl.std():.3f}, {sum(n for _, n in Lb.values())})')
            nx = [(kind(S[j + 1][0])) for _, S in M.cut for j in range(len(S) - 1)]; ls = [kind(S[0][0]) for p, S in [(r['page'], r['S']) for r in R if not r['first']]]; print('   touching the drawing (known, Ponzi 2019): first glyph of the vord after it ' + ' '.join(f'{NAMES[k]} {np.mean(np.array(nx) == k):.0%}' for k in range(K)) + ' | line starts ' + ' '.join(f'{NAMES[k]} {np.mean(np.array(ls) == k):.0%}' for k in range(K)))
            OUT[y] = dict(lines=len(M.cut), scored=len(rows), raw=raw, se=float(B.std()), cal=float(cal(raw)), lo=float(cal(lo)), hi=float(cal(hi)), second=[w1, float(b1.std())], later=[w2, float(b2.std())], seen=[float(np.mean(g == k)) for k in range(K)], carry=late.tolist(), restart=fresh.tolist(), join=dict(inside=[bits(I), float(bi.std())], across=[bits(A), float(ba.std())], linebreak=[bits(Lb), float(bl.std())]), touching=[float(np.mean(np.array(nx) == k)) for k in range(K)], linestart=[float(np.mean(np.array(ls) == k)) for k in range(K)])
        json.dump(OUT, open('work/T31_real.json', 'w'), indent=1)
