"""T35 stage 2, (D): likeness of vords 1 to 6 apart in the line.  NO DIP IS LOOKED AT HERE.
The real right vord against its partners (same page, same last glyph before; for the rest of the vord also the same opening), scored from the vord d places earlier; place in the line and both neighbours' own terms beside it.   Usage: python3 s251_memory.py"""
import sys, math; exec(compile(open('/home/claude/scripts/s250_links.py').read().rsplit("if __name__ ==", 1)[0], 's250', 'exec'), globals())
def history():
    """for every space of load4: the parts of the vords 1 to 6 places before the right vord (inner vords only), and the place"""
    X = load4(); K = pickle.load(open('work/T33_inkkey_nodraw.pkl', 'rb')); by = {(k['f'], k['line'], k['i']): k for k in K.values()}; C = {}; H = []; cc = lambda w: C.setdefault(w, cut(U(w)))
    for x in X:
        h, i = [None] * 6, x['i']                                         # walk back; stop where the key skips a vord (71 spaces) or at the first vord of the line
        for d in range(6):
            k = by.get((x['pg'], x['line'], i - d))
            if k is None or i - d <= 1 or not U(k['L']): break
            if d and by[(x['pg'], x['line'], i - d + 1)]['L'] != k['R']: break
            h[d] = cc(k['L'])
        H.append(h)
    return X, H
NONE = {a: '.' for a in PARTS}
if __name__ == '__main__':
    X, H = history(); assert all(h[0] == cut(x['L']) for x, h in zip(X, H)), 'vord before does not match'; pg = np.array([x['pg'] for x in X], dtype=object); PR = [cut(x['R']) for x in X]; l = rare([x['L'][-1] for x in X], 40); O = rare([p['opening'] for p in PR], 40); PRv = {a: rare([p[a] for p in PR], 40) for a in PARTS}; place = np.array([f"{min(x['i'], 6)}" for x in X], dtype=object); end = np.array([f"{min(x['n'] - x['i'], 4)}" for x in X], dtype=object); rg = np.random.default_rng(3510); OUT = {}
    h1 = np.array([f'{a}' for a in l], dtype=object); h2 = np.array([f'{a}|{b}' for a, b in zip(l, O)], dtype=object); print(len(X), 'right vords; with a vord at 1..6 places before:', [sum(h[d] is not None for h in H) for d in range(6)])
    def run_(rows, d, rparts, held, base=True):
        rows = np.array(rows); p, hh = pg[rows], held[rows]; Lp = {a: rare([H[i][d][a] for i in rows], 40) for a in PARTS}; T1 = [Tab(p, Lp[a], PRv[r][rows], hh) for a in PARTS for r in rparts if a == r or len(rparts) == 1]; Tb = [Tab(p, place[rows], PRv[r][rows], hh) for r in rparts] + [Tab(p, end[rows], PRv[r][rows], hh) for r in rparts]; a = size(p, hh, T1 + Tb); b = size(p, hh, Tb); return a[0] - b[0], a[1], a[2], a[3][:len(T1)]
    for nm, rp, held in (('opening', ['opening'], h1), ('tall sign', ['tall'], h2), ('bench', ['bench'], h2), ("e's", ['es'], h2), ('ending', ['ending'], h2), ('rest of the vord, like with like', PARTS[1:], h2)):
        print(nm)
        for d in range(6):
            if nm == 'opening' and d == 0: continue
            rows = [i for i, h in enumerate(H) if h[d] is not None]; m, se, n, b = run_(rows, d, rp, held); OUT[f'{nm} | {d + 1}'] = [m, se, n, b.tolist()]; print(f'   {d + 1} apart: {m:+.4f} bits (SE {se:.4f}), n {n}; strengths ' + ' '.join(f'{x:+.2f}' for x in b), flush=True)
    json.dump(OUT, open('work/T35/links_D.json', 'w'), indent=1)
