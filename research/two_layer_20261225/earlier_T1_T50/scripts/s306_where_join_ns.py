"""T37 development: where does herbal B's join sit under the Notation Five reading?  Mutual information (bits above shuffles inside the line) between the last glyph of the vord before and: the first glyph; the start (the part the reader ignores, 'none' included); the kind of body that follows the start; both.   Usage: VSECTION='herbal B' python3 -I s286_where_join.py [BUILDPKL]"""
import sys, os, io, contextlib, collections, math, random, pickle
os.chdir('/home/claude'); A = sys.argv[1:]; sys.argv = ['x', '77', '/dev/null', 'roles=1', 'signs=own', 'nsign=' + os.environ.get('NS', '48')]; src = open('scripts/s282_notation_five.py').read().split("# ------------------------------------------------------------------ the key:")[0]; ns = {'__name__': 'F'}
with contextlib.redirect_stdout(io.StringIO()): exec(compile(src, 's282', 'exec'), ns)
P4, U, ok, DR_, klass = ns['P4'], ns['U'], ns['ok'], ns['DR_'], ns['klass']
lines = [(ln['words'], ln['pf']) for f, pg in ns['REAL'] for ln in pg] if not A else [(ln['vords'], ln['pf']) for pg in pickle.load(open(A[0], 'rb'))['BUILT'] for ln in pg['lines']]
rows = []                                                                    # per line: list of (first glyph, start, body kind, last glyph) for vords that read
for ws, pf in lines:
    r = []
    for j, w in enumerate(ws):
        p = P4(w, pf and j == 0) if ok(w) else None
        if p is None: r.append(None); continue
        hb = p['front'] or p['back']; r.append((U(w)[0], p['D'] or '-', klass(DR_(hb), hb['L'] + hb['E']), U(w)[-1]))
    rows.append(r)
def mi(pairs):
    n = len(pairs); a, b, ab = collections.Counter(x for x, _ in pairs), collections.Counter(y for _, y in pairs), collections.Counter(pairs); return sum(c / n * math.log2(c * n / (a[x] * b[y])) for (x, y), c in ab.items())
def excess(get, nsh=200, seed=1):
    def pairs(R): return [(a[3], get(b)) for r in R for a, b in zip(r, r[1:]) if a and b]
    real = mi(pairs(rows)); rg = random.Random(seed); sh = []
    for _ in range(nsh): R2 = [rg.sample(r, len(r)) for r in rows]; sh.append(mi(pairs(R2)))
    m = sum(sh) / nsh; sd = (sum((x - m) ** 2 for x in sh) / (nsh - 1)) ** .5; return real - m, sd, len(pairs(rows))
for nm, g in (('first glyph', lambda b: b[0]), ('the start alone', lambda b: b[1]), ('the kind of body alone', lambda b: b[2]), ('start and kind of body together', lambda b: (b[1], b[2])), ('first glyph of vords WITH a start', None), ('first glyph of vords with NO start', None)):
    if g is None:
        keep = (lambda b: b[1] != '-') if 'WITH' in nm else (lambda b: b[1] == '-'); sub = [[(x if (x and (i == 0 or keep(x))) else None) for i, x in enumerate(r)] for r in rows]
        def pairs(R): return [(a[3], b[0]) for r in R for a, b in zip(r, r[1:]) if a and b and keep(b)]
        real = mi(pairs(rows)); rg = random.Random(2); sh = [mi(pairs([rg.sample(r, len(r)) for r in rows])) for _ in range(200)]; m = sum(sh) / 200; print(f'   {nm:36s} {real - m:+.3f} bits ({len(pairs(rows))} pairs)'); continue
    e, sd, n = excess(g); print(f'   {nm:36s} {e:+.3f} bits (shuffle SD {sd:.3f}; {n} pairs)')
st = collections.Counter(b[1] for r in rows for b in r if b); n = sum(st.values()); print('   share of vords with a start:', round(1 - st['-'] / n, 3), '| starts:', st.most_common(8))
