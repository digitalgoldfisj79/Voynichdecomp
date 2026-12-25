"""T34 bound 5c, done properly: the words in my key are Takahashi's, so they are checked against four OTHER readers: Zandbergen-Landini (ZL3b file), Claston (v101), Friedman's first group, Currier.
For each space: does every reader who covers it have the same kind of glyph before it and after it?   Usage: python3 s234_readers.py"""
import sys, difflib; exec(compile(open('/home/claude/scripts/s233_misread.py').read().rsplit("if __name__ ==", 1)[0], 's233', 'exec'), globals())
def zl_lines():
    out = {}
    for t in open('ext2/voynich-units/data/voynich-units/ZL3b.txt', encoding='utf8', errors='replace'):
        m = re.match(r'<(f\w+)\.(\d+),[^>]*>\s+(.*)', t)
        if not m: continue
        s = re.sub(r'<->', '.', m[3]); s = re.sub(r'<[^>]*>', '', s); s = re.sub(r'\[([^:\]]*):[^\]]*\]', r'\1', s); s = re.sub(r'@\d+;', '?', s); s = re.sub(r'[{}\']', '', s); out[m[1], int(m[2])] = [w for w in re.split(r'[.,\s]+', s.lower().strip()) if w]
    return out
def key_lines():
    K = pickle.load(open('work/T33_inkkey_nodraw.pkl', 'rb')); by = collections.defaultdict(dict); sid = {}
    for i, k in K.items(): by[k['f'], k['line']][k['i']] = k['L']; by[k['f'], k['line']][k['i'] + 1] = k['R']; sid[k['f'], k['line'], k['i']] = i
    return by, sid
def align(a, b, same):
    """best pairing of two word lists; returns {index in a: index in b}"""
    n, m = len(a), len(b); S = np.zeros((n + 1, m + 1)); G = -.45; S[:, 0] = G * np.arange(n + 1); S[0] = G * np.arange(m + 1); W = [[same(x, y) for y in b] for x in a]
    for i in range(1, n + 1):
        for j in range(1, m + 1): S[i, j] = max(S[i - 1, j - 1] + W[i - 1][j - 1], S[i - 1, j] + G, S[i, j - 1] + G)
    i, j, o = n, m, {}
    while i and j:
        if abs(S[i, j] - S[i - 1, j - 1] - W[i - 1][j - 1]) < 1e-9: o[i - 1] = j - 1; i -= 1; j -= 1
        elif abs(S[i, j] - S[i - 1, j] - G) < 1e-9: i -= 1
        else: j -= 1
    return o
def readers():
    by, sid = key_lines(); T = json.load(open('ext/Voynichdecomp/voynich_transcriptions_slim.json'))['pages']; Z = zl_lines(); out = {n: {} for n in ('ZL', 'Claston', 'Friedman', 'Currier')}; rep = {}
    for nm, tid in (('ZL', None), ('Claston', 'GCGA'), ('Friedman', 'FFSG'), ('Currier', 'PCCA')):
        get = (lambda f, l: Z.get((f, l), [])) if tid is None else (lambda f, l: T.get(f, {}).get(str(l), {}).get('t', {}).get(tid, '').split()); L = [(k, [w for _, w in sorted(d.items())], sorted(d), get(*k)) for k, d in by.items()]; L = [x for x in L if x[3]]
        if tid is None: last, first = (lambda w: U(w)[-1] if U(w) else '?'), (lambda w: U(w)[0] if U(w) else '?')
        else:          # the reader's own letters are turned into mine by the lines where both have as many words: majority, at least 8 cases and 80%
            ce, cs = collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter)
            for _, a, _, b in L:
                if len(a) == len(b): [(ce[y[-1]].update([U(x)[-1]]), cs[y[0]].update([U(x)[0]])) for x, y in zip(a, b) if U(x)]
            mp = lambda c: {k: v.most_common(1)[0][0] for k, v in c.items() if sum(v.values()) >= 8 and v.most_common(1)[0][1] / sum(v.values()) >= .8}; me, ms = mp(ce), mp(cs); last, first = (lambda w, me=me: me.get(w[-1], '?')), (lambda w, ms=ms: ms.get(w[0], '?')); rep[nm] = [me, ms]
        sim = lambda x, y: (.5 * (last(y) == (U(x) or '?')[-1]) + .5 * (first(y) == (U(x) or '?')[0]) + .4 * (1 - min(abs(len(U(x)) - len(y)), 4) / 4) - .5)
        for (f, l), a, ix, b in L:
            o = align(a, b, sim)
            for p in range(len(a) - 1):
                if ix[p + 1] != ix[p] + 1: continue
                i = sid.get((f, l, ix[p]))
                if i is None: continue
                q, r = o.get(p), o.get(p + 1); g = lambda w: (U(w) or '?'); out[nm][i] = dict(before=None if q is None or last(b[q]) == '?' else last(b[q]) == g(a[p])[-1], after=None if r is None or first(b[r]) == '?' else first(b[r]) == g(a[p + 1])[0], brk=q is not None and r is not None and r == q + 1)
    return out, rep
if __name__ == '__main__':
    X = load4(); OUT = {}; A, rep = readers(); Y = labels(); J = np.array([x['J'] for x in X]); fj, fa, fb = farjump(); F = np.array([fj.get(x['id'], np.nan) for x in X]); y2 = np.array(list(Y.values()), float); lf = logit(np.array([fj.get(i, np.nan) for i in Y]), y2 / 2); pd, _ = dipodds(J); has = np.isfinite(F); pf = 1 / (1 + np.exp(-(lf[0] + lf[1] * np.nan_to_num(F)))); f = np.array([x['R'][0] for x in X], dtype=object); oq = np.array([x['R'][0] == 'o' or x['R'][:2] == ['q', 'o'] for x in X]); al = np.ones(len(X), bool); S = lambda m: [x for x, z in zip(X, m) if z]; z = lambda v: v / np.nanstd(v); bo = z(J) + z(F); top = has & (bo >= np.nanquantile(bo, .9)); lo = has & (bo < np.nanquantile(bo, .7)); ids = [x['id'] for x in X]
    for nm, (me, ms) in rep.items(): print(f'   {nm}: letters read as my endings {" ".join(k + "=" + v for k, v in sorted(me.items()))} | as my openings {" ".join(k + "=" + v for k, v in sorted(ms.items()))}')
    no = np.zeros(len(X), bool); seen = np.zeros(len(X), int)
    for nm, D in A.items():
        b = np.array([D.get(i, dict(before=None))['before'] for i in ids], dtype=object); a = np.array([D.get(i, dict(after=None))['after'] for i in ids], dtype=object); kb, ka = b != None, a != None; no |= (b == False) | (a == False); seen += (kb & ka); r = {}
        for tag, m in (('at a dip', top), ('no dip', lo)): r[tag] = [float(np.mean(b[m & kb] == False)), int((m & kb).sum()), float(np.mean(a[m & ka] == False)), int((m & ka).sum())]
        OUT[f'{nm} differs from Takahashi'] = r; print(f'   {nm:9s} differs from Takahashi: glyph before a space {r["at a dip"][0]:.1%} at a dip ({r["at a dip"][1]}), {r["no dip"][0]:.1%} with none ({r["no dip"][1]}) | glyph after {r["at a dip"][2]:.1%} ({r["at a dip"][3]}), {r["no dip"][2]:.1%} ({r["no dip"][3]})')
    ag = ~no & (seen >= 2); print(f'   spaces where nobody differs and at least two other readers cover both glyphs: {ag.sum()} of {len(X)} ({ag.mean():.0%}); at dips {ag[top].mean():.0%}, elsewhere {ag[lo].mean():.0%}')
    def say(nm, r, n): b, se = r; OUT[nm] = [b.tolist(), se.tolist(), int(n)]; print(f'   {nm:56s} n {n:5d} | lost at a dip {b[1]:+.2f} (SE {se[1]:.2f}; {b[1] / se[1]:.1f} SE)', flush=True)
    for nm, m in (('all openings', al), ('only qo- or o-', oq)): q = m & ag; say(f'{nm}, all readers agree, near ink', runx(S(q), pd[q], f[q], []), q.sum()); q = q & has; say(f'{nm}, all readers agree, far ink', runx(S(q), pf[q], f[q], []), q.sum())
    q = f == 'q'; L1 = np.array([x['L'][-1] for x in X])
    for en in (('y',), ('n', 'r', 's'), ('l',)): t = [(float(q[oq & ag & u & np.isin(L1, en)].mean()), int((oq & ag & u & np.isin(L1, en)).sum())) for u in (top, lo)]; OUT['qo share, all agree, after ' + '/'.join(en)] = t; print(f'   qo- share where all agree, after -{"/-".join(en)}: at a dip {t[0][0]:.0%} ({t[0][1]}), no dip {t[1][0]:.0%} ({t[1][1]})')
    json.dump(OUT, open('work/T34/readers.json', 'w'), indent=1)
