"""T31b: bounds on the join cut at the drawings.  Usage: RIDGE=30 python3 s187_join_bounds.py"""
import sys; sys.argv = ['x', 'none']; exec(compile(open('/home/claude/scripts/s180_plant.py').read().rsplit("if __name__ ==", 1)[0], 's180', 'exec'), globals())
from s179_stretches import FILES, clean, UNIT, stretches; OUT = {}
src = open('scripts/s147_row_test.py').read().split("rg = np.random.default_rng(20262600")[0]; ns = {'__name__': 'R'}; sys.argv = ['x', 'real']; exec(compile(src, 's147', 'exec'), ns); OK = {p for p, _, _ in ns['herbalA']('ZLZB')}
def junctions(layer):
    """every break inside a herbal A line: (page, line, index of the break, last unit, first unit, kind '.' ',' or '<->', left is line-first, right is line-last)"""
    out = []; keep = False
    for l in open(FILES[layer], encoding='utf-8', errors='replace'):
        m = re.match(r'<(f\w+)>\s+<!(.*)>', l)
        if m: at = dict(re.findall(r'\$(\w)=(\S)', m.group(2))); keep = m.group(1) in OK; continue
        m = re.match(r'<(f\w+)\.(\w+),(.)(P\w)>\s+(.*)', l)
        if not m or not keep: continue
        t = clean(m.group(5).replace('<->', '|').replace('<~>', '|')); t = re.sub(r'<%>|<\$>|<[^>]*>', '', t); parts = re.split(r'([.,|]+)', re.sub(r'\s', '', t)); W, S = [], []
        for x in parts:
            if re.fullmatch(r'[.,|]+', x):
                if W: S.append('|' if '|' in x else '.' if '.' in x else ',')
            else:
                u = UNIT.findall(re.sub(r'[^a-z]', '', x))
                if u: W.append(u); S = S[:len(W) - 1]
        for i in range(len(W) - 1): out.append((m.group(1), m.group(2), i, W[i][-1], W[i + 1][0], S[i], i == 0, i + 2 == len(W), ''.join(W[i]), ''.join(W[i + 1])))
    return out
class J2:
    """inside-the-line table learned from the pairs given, always from other pages"""
    def __init__(s, P, pages, a=5.0):
        s.L = {l: i for i, l in enumerate(sorted({x[1] for x in P}))}; N = {p: np.zeros((len(s.L) + 1, K)) for p in pages}
        for p, l, f in P: N[p][s.L[l], KIND.get(f, 9)] += 1
        tot = sum(N.values()); s.W = {}
        for p in pages: m = tot - N[p]; q = (m.sum(0) + .5) / (m.sum() + .5 * K); s.W[p] = np.log2((m + a * q) / (m.sum(1, keepdims=True) + a) / q)
    def keep(s, P):
        by = collections.defaultdict(list); [by[p].append((s.L.get(l, len(s.L)), KIND.get(f, 9))) for p, l, f in P]; out = {}
        for p, v in by.items():
            if len(v) < 2: continue
            l = np.array([x[0] for x in v]); f = np.array([x[1] for x in v]); m = s.W[p][l][:, f]; n = len(v); out[p] = ((np.trace(m) - m.mean() * n) * n / (n - 1), n)
        return out
if __name__ == '__main__':
    for y in ('ZL', 'IT'):
        rg = np.random.default_rng(3187); A = junctions(y); inn = [a for a in A if not a[6] and not a[7]]; tri = lambda X: [(a[0], a[3], a[4]) for a in X]; dot = [a for a in inn if a[5] == '.']; com = [a for a in inn if a[5] == ',']; bar = [a for a in A if a[5] == '|']; T = J2(tri(dot), OK); o = {}
        def show(nm, X):
            if len(X) < 30: return f'{nm}: {len(X)} pairs, not read'
            v = T.keep(tri(X)); b = bboot(v, rg); o[nm] = [float(bits(v)), float(b.std()), int(sum(n for _, n in v.values()))]
            return f'{nm} {o[nm][0]:+.3f} (SE {o[nm][1]:.3f}, {o[nm][2]})'
        print(f'\n{y}: table learned from plain spaces only | ' + ' | '.join(show(*x) for x in (('plain spaces', dot), ('doubtful spaces', com), ('across a drawing', bar))))
        LB = []; R0 = stretches(y); R0 = [r for r in R0 if r['page'] in OK]
        for u, v in zip(R0, R0[1:]):
            if u['page'] == v['page'] and not v['first']: LB.append((u['page'], u['line'], 0, u['S'][-1][-1][-1], v['S'][0][0][0], '/', False, False))
        for nm, E in (('drawings', bar), ('line breaks', LB)):
            fg = collections.Counter(KIND.get(a[4], 9) for a in E); lg = collections.Counter(a[3] for a in E); fi = collections.Counter(KIND.get(a[4], 9) for a in dot); li = collections.Counter(a[3] for a in dot); w = np.array([(fg[KIND.get(a[4], 9)] / len(E)) / (fi[KIND.get(a[4], 9)] / len(dot)) * (lg[a[3]] / len(E)) / (li[a[3]] / len(dot)) for a in dot]); w = w / w.sum(); dr = []
            for _ in range(400): X = [dot[i] for i in rg.choice(len(dot), 3 * len(E), p=w, replace=True)]; dr.append(bits(T.keep(tri(X))))
            v = T.keep(tri(E)); x = bits(v); se = float(bboot(v, rg).std()); eff = 1 / (w ** 2).sum(); o[nm] = dict(kept=x, se=se, matched=float(np.mean(dr)), matched_sd=float(np.std(dr)), pairs=len(E), eff=float(eff)); print(f'   {nm}: join {x:+.3f} (SE {se:.3f}, {len(E)} pairs) against {np.mean(dr):+.3f} (SD {np.std(dr):.3f}) at plain spaces with the same first and last glyphs: keeps {x / np.mean(dr):.0%}, {(np.mean(dr) - x) / np.hypot(se, np.std(dr)):.1f} SE below (effective number of plain pairs {eff:.0f})')
        OUT[y] = o
    json.dump(OUT, open('work/T31b.json', 'w'), indent=1)
