"""T32 Stage B: does the space follow the link, or the shapes of the two glyphs at it?   Usage: python3 s193_widths.py plant | real"""
import sys, csv; MODE = sys.argv[1]; exec(compile(open('/home/claude/scripts/s192_links_vms.py').read().rsplit("if __name__ ==", 1)[0], 's192', 'exec'), globals())
def junctions_box():
    MK = pickle.load(open('work/s76_mymarks.pkl', 'rb')); R = pickle.load(open('work/s76_breaks.pkl', 'rb'))['rows']; nl = collections.Counter((r['f'], r['ln']) for r in R)
    return [dict(pg=r['f'], L=U(r['L']), R=U(r['R']), H=r['H'], Lang=r['Lang'], Ill=r['Ill'], w=min(r['w'], 3.0)) for r in R if 'P' in r['u'] and r['kind'] == 0 and MK.get((r['f'], r['ln'], r['i'])) == 1 and 0 < r['i'] < nl[(r['f'], r['ln'])] - 1 and re.fullmatch('[a-z]+', r['L']) and re.fullmatch('[a-z]+', r['R'])]
def junctions_ink():
    K_ = pickle.load(open('work/T14_key.pkl', 'rb')); P = json.load(open('work/T14_pages_scale.json')); ok = {f for f, p in P.items() if p['cw'] >= 13 and p.get('gaps')}; Y = []
    for r in csv.DictReader(open('work/T14_ink_v2.csv')):
        k = K_[int(r['id'])]
        if k['f'] in ok and r['E4_gap'] != 'nan' and k['mark'] == 1 and 1 < k['i'] < k['n'] and re.fullmatch('[a-z]+', k['L']) and re.fullmatch('[a-z]+', k['R']): Y.append(dict(pg=k['f'], L=U(k['L']), R=U(k['R']), H=k['H'], Lang='B', w=min(float(r['E4_gap']) / P[k['f']]['cw'], 3.0)))
    return Y
def scores(Y): L = Links([(y['pg'], y['L'], y['R']) for y in Y]); S = L.split(); return S['touch'], S['left']
def check(Y, t):
    """guard against scores handed to the wrong junction: the score must follow a plain count table of the same pairs"""
    c = collections.Counter((y['L'][-1], y['R'][0]) for y in Y); a = collections.Counter(y['L'][-1] for y in Y); b = collections.Counter(y['R'][0] for y in Y); n = len(Y); W = np.array([np.log2((c[(y['L'][-1], y['R'][0])] + 2) / (a[y['L'][-1]] * b[y['R'][0]] / n + 2)) for y in Y]); r = float(np.corrcoef(W, t)[0, 1]); assert r > .8, f'scores do not belong to these junctions (r {r:.2f})'; return r
def dum(v, minn=1): c = collections.Counter(v); lv = sorted(k for k, n in c.items() if n >= minn); ix = {k: j for j, k in enumerate(lv)}; M = np.zeros((len(v), len(lv))); [M.__setitem__((i, ix[x]), 1) for i, x in enumerate(v) if x in ix]; return M
def basis(C): u, s, _ = np.linalg.svd(C, full_matrices=False); return u[:, s > s[0] * 1e-9]
class Frame:
    """controls projected out once; then slopes on any score, SE clustered by page"""
    def __init__(s, Y, pair, split=None):
        lf = [left(y['L']) for y in Y]; rt = [right(y['R']) for y in Y]; g = split or ['' for _ in Y]; t = lambda v: [f'{a}|{b}' for a, b in zip(g, v)]; C = [dum([y['pg'] for y in Y])] + [dum(t([x[k] for x in lf]), 8) for k in range(4)] + [dum(t([x[k] for x in rt]), 8) for k in range(4)]
        if pair: C.append(dum([a[0] + '|' + b[0] for a, b in zip(lf, rt)]))
        s.Q = basis(np.column_stack(C)); s.pg = np.unique([y['pg'] for y in Y], return_inverse=True)[1]
    def res(s, v): return v - s.Q @ (s.Q.T @ v)
    def slope(s, w, x):
        e = s.res(w); z = s.res(x); d = z @ z; b = (z @ e) / d; u = z * (e - b * z); c = np.bincount(s.pg, weights=u); G = len(c); return float(b), float(np.sqrt((c @ c) * G / (G - 1)) / d)
def within(pg, v, rg): o = np.array(v); [o.__setitem__(np.where(pg == p)[0], rg.permutation(o[pg == p])) for p in range(pg.max() + 1)]; return o
def inside_share(Y):
    """how often each glyph pair stands side by side inside a vord, as a share of all its appearances, in the hand's own pages"""
    ins = collections.Counter(); acr = collections.Counter(); [ins.update(zip(w, w[1:])) for y in Y for w in (y['L'], y['R'])]; [acr.update([(y['L'][-1], y['R'][0])]) for y in Y]; return np.array([ins[(y['L'][-1], y['R'][0])] / (ins[(y['L'][-1], y['R'][0])] + 2 * acr[(y['L'][-1], y['R'][0])]) for y in Y])
def sets():
    X = junctions_box(); one = [y for y in X if y['H'] == '1' and y['Lang'] == 'A']; two = [y for y in X if y['Lang'] == 'B' and y['H'] in ('2', '3')]; return one, two, junctions_ink()
def ratio(b, sb, t, st, rg, n=20000): r = (b + sb * rg.standard_normal(n)) / (t + st * rg.standard_normal(n)); return b / t, *np.quantile(r, [.025, .975])
if __name__ == '__main__':
    one, two, ink = sets(); OK = {p[0] for p in herbal_pairs()[0]}; rg = np.random.default_rng(3193); D = {}
    for nm, Y in (('hand 1', one), ('hands 2 and 3, boxes', two), ('hands 2 and 3, ink', ink)): D[nm] = (Y, *scores(Y))
    print('check, score against a plain count table of the same pairs: ' + ', '.join(f'{nm} {check(v[0], v[1]):.2f}' for nm, v in D.items()), flush=True)
    H = np.array([y['pg'] in OK for y in one]); D['herbal A'] = ([y for y, h in zip(one, H) if h], D['hand 1'][1][H], D['hand 1'][2][H]); order = ('herbal A', 'hand 1', 'hands 2 and 3, boxes', 'hands 2 and 3, ink'); OUT = {}
    b0 = -.08
    if MODE == 'plant':
        for nm in order:
            Y, t, l = D[nm]; F0 = Frame(Y, False); F1 = Frame(Y, True); w = np.array([y['w'] for y in Y]); e = F0.res(w); pg = F0.pg; O = {}
            for lab, k in (('shapes only', 0), ('half', .5), ('link', 1)):
                B = []
                for _ in range(200): v = within(pg, e, rg) + b0 * t + k * b0 * l; B.append((F0.slope(v, t)[0], F1.slope(v, l)[0]))
                B = np.array(B); O[lab] = [float(B[:, 0].mean()), float(B[:, 0].std()), float(B[:, 1].mean()), float(B[:, 1].std())]
            OUT[nm] = O; print(f'{nm:22s} n {len(Y):5d} | planted touch slope {b0} read as {O["link"][0]:+.3f} (SD {O["link"][1]:.3f}) | B1, left-far slope: ' + ' | '.join(f'{k} {v[2]:+.3f} (SD {v[3]:.3f})' for k, v in O.items()) + f' | shapes and link stand {abs(O["link"][2] - O["shapes only"][2]) / max(O["link"][3], O["shapes only"][3]):.1f} SD apart', flush=True)
        # B2: pooled languages, pair closeness common
        for nm, (a, b) in (('B2, herbal A with hands 2 and 3', ('herbal A', 'hands 2 and 3, boxes')), ('B2, hand 1 with hands 2 and 3', ('hand 1', 'hands 2 and 3, boxes'))):
            Y = D[a][0] + D[b][0]; t = np.r_[D[a][1], D[b][1]]; g = ['A'] * len(D[a][0]) + ['B'] * len(D[b][0]); F0 = Frame(Y, False, g); F1 = Frame(Y, True, g); w = np.array([y['w'] for y in Y]); e = F0.res(w); pr = [y['L'][-1] + '|' + y['R'][0] for y in Y]; mean = {p: np.mean([x for x, q in zip(t, pr) if q == p]) for p in set(pr)}; sh = np.array([mean[p] for p in pr]); O = {}
            for lab, k in (('shapes only', 0), ('half', .5), ('link', 1)): B = [F1.slope(within(F0.pg, e, rg) + b0 * (k * t + (1 - k) * sh), t)[0] for _ in range(100)]; O[lab] = [float(np.mean(B)), float(np.std(B))]
            OUT[nm] = O; print(f'{nm:34s} n {len(Y)} | slope with the pair taken out: ' + ' | '.join(f'{k} {v[0]:+.3f} (SD {v[1]:.3f})' for k, v in O.items()) + f' | {abs(O["link"][0] - O["shapes only"][0]) / max(O["link"][1], O["shapes only"][1]):.1f} SD apart', flush=True)
        json.dump(OUT, open('work/T32B_plant.json', 'w'), indent=1)
    else:
        for nm in order:
            Y, t, l = D[nm]; F0 = Frame(Y, False); F1 = Frame(Y, True); w = np.array([y['w'] for y in Y]); bt = F0.slope(w, t); bl = F1.slope(w, l); r = ratio(*bl, *bt, rg); sh = inside_share(Y); O = dict(n=len(Y), touch=bt, left=bl, ratio=[float(x) for x in r]); print(f'\n{nm} (n {len(Y)}): characters of space per bit of link\n   TOUCH {bt[0]:+.3f} (SE {bt[1]:.3f}; {bt[0] / bt[1]:.1f} SE)\n   B1 LEFT-FAR, touching pair taken out {bl[0]:+.3f} (SE {bl[1]:.3f}; {bl[0] / bl[1]:.1f} SE); ratio to TOUCH {r[0]:+.2f} (95% {r[1]:+.2f} to {r[2]:+.2f})', flush=True)
            for lab, m in (('B3 pairs under 2% inside vords', sh < .02), ('   pairs 2% or more', sh >= .02)): Z = [y for y, q in zip(Y, m) if q]; f = Frame(Z, False); b = f.slope(w[m], t[m]); O[lab.strip()] = [*b, len(Z)]; print(f'   {lab}: TOUCH {b[0]:+.3f} (SE {b[1]:.3f}; {b[0] / b[1]:.1f} SE; n {len(Z)})', flush=True)
            OUT[nm] = O
        for nm, (a, b) in (('B2, herbal A with hands 2 and 3', ('herbal A', 'hands 2 and 3, boxes')), ('B2, hand 1 with hands 2 and 3', ('hand 1', 'hands 2 and 3, boxes'))):
            Y = D[a][0] + D[b][0]; t = np.r_[D[a][1], D[b][1]]; g = ['A'] * len(D[a][0]) + ['B'] * len(D[b][0]); w = np.array([y['w'] for y in Y]); F0 = Frame(Y, False, g); F1 = Frame(Y, True, g); b0_ = F0.slope(w, t); b1 = F1.slope(w, t); r = ratio(*b1, *b0_, rg); OUT[nm] = dict(n=len(Y), touch=b0_, pair_out=b1, ratio=[float(x) for x in r]); print(f'\n{nm} (n {len(Y)}): TOUCH {b0_[0]:+.3f} (SE {b0_[1]:.3f}); with each pair\'s own closeness taken out {b1[0]:+.3f} (SE {b1[1]:.3f}; {b1[0] / b1[1]:.1f} SE); ratio {r[0]:+.2f} (95% {r[1]:+.2f} to {r[2]:+.2f})', flush=True)
        json.dump(OUT, open('work/T32B_real.json', 'w'), indent=1)
