"""T35 stage 2, the tall sign up close: if a vord has k (or t), how much more often has the next tall-sign vord the same one?  Page held (Mantel-Haenszel), by distance in the line, across the line's end, and straight above.  NO DIP IS LOOKED AT.
Usage: python3 s252_kt.py"""
import sys, math; exec(compile(open('/home/claude/scripts/s251_memory.py').read().rsplit("if __name__ ==", 1)[0], 's251', 'exec'), globals())
def lines():
    K = pickle.load(open('work/T33_inkkey_nodraw.pkl', 'rb')); P = json.load(open('work/T14_pages_scale.json')); ok = {f for f, p in P.items() if p['cw'] >= 13 and p.get('gaps')}; by = collections.defaultdict(dict); [by[(k['f'], k['line'])].__setitem__(k['i'], k) for k in K.values() if k['f'] in ok]; out = collections.defaultdict(list)
    for (f, ln), d in sorted(by.items()): out[f].append((ln, [U(d[min(d)]['L'])] + [U(d[i]['R']) for i in sorted(d)]))
    return out
def tall(u):
    t = next((x for x in u if set(x) & set('ktpf')), '-'); return {'k': 'k', 't': 't', 'ckh': 'k', 'cth': 't'}.get(t, '-')
def mh(pairs):
    """pairs: (stratum, a, b) with a, b in k/t -> log odds ratio of t after t, SE clustered by page (jackknife), same share, expected share"""
    d = collections.defaultdict(lambda: np.zeros((2, 2))); [d[s].__setitem__((int(a == 't'), int(b == 't')), d[s][int(a == 't'), int(b == 't')] + 1) for s, a, b in pairs]; S = np.array([[m[1, 1] * m[0, 0] / m.sum(), m[1, 0] * m[0, 1] / m.sum(), m[0, 0] + m[1, 1], (m.sum(1) * m.sum(0)).sum() / m.sum(), m.sum()] for m in d.values() if m.sum() > 1]); f = lambda s: math.log(s[0] / s[1]) if s[0] > 0 and s[1] > 0 else np.nan; T = S.sum(0); o = f(T); j = np.array([f(T - s) for s in S]); n = len(S); return o, float(np.sqrt((n - 1) / n * ((j - j.mean()) ** 2).sum())), T[2] / T[4], T[3] / T[4], int(T[4])
if __name__ == '__main__':
    D = lines(); OUT = {}; say = lambda nm, p: (OUT.__setitem__(nm, mh(p)), print(f'   {nm:44s} odds x{math.exp(OUT[nm][0]):.2f} (log {OUT[nm][0]:+.2f}, SE {OUT[nm][1]:.2f}); the same sign {OUT[nm][2]:.1%} against {OUT[nm][3]:.1%} expected on the page; {OUT[nm][4]} pairs', flush=True))
    print('inside the line, k and ckh = k, t and cth = t')
    for d in range(1, 9): say(f'{d} apart in the line', [(f, tall(a), tall(b)) for f, Ls in D.items() for _, L in Ls for a, b in zip(L, L[d:]) if tall(a) != '-' and tall(b) != '-'])
    print('running on across the end of the line (last tall-sign vords of a line, first of the next)')
    seq = {f: [(ln, j, len(L), tall(u)) for ln, L in Ls for j, u in enumerate(L)] for f, Ls in D.items()}
    for lo, hi in ((1, 2), (3, 4), (5, 6), (7, 8)): say(f'{lo} to {hi} apart, across the line end', [(f, s[i][3], s[i + d][3]) for f, s in seq.items() for d in range(lo, hi + 1) for i in range(len(s) - d) if s[i][3] != '-' and s[i + d][3] != '-' and s[i + d][0] != s[i][0]]); say(f'{lo} to {hi} apart, inside the line', [(f, s[i][3], s[i + d][3]) for f, s in seq.items() for d in range(lo, hi + 1) for i in range(len(s) - d) if s[i][3] != '-' and s[i + d][3] != '-' and s[i + d][0] == s[i][0]])
    print('lines apart, any two vords'); nl = {f: {ln: r for r, (ln, _) in enumerate(Ls)} for f, Ls in D.items()}
    for g in (0, 1, 2, 3, 5, 8): say(f'{g} lines apart', [(f, a[3], b[3]) for f, s in seq.items() for i, a in enumerate(s) if a[3] != '-' for b in s[i + 1:] if b[3] != '-' and nl[f][b[0]] - nl[f][a[0]] == g])
    json.dump(OUT, open('work/T35/kt.json', 'w'), indent=1)
