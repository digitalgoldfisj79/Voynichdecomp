"""C1 gradus-formula crib (pre-registered in RESULTS_running.md). Latin control first, then VMS, then planted power.
Usage: python3 -I c1_crib.py <georgenberg.md> <slim.json> <outdir>"""
import re, sys, json, random, collections, statistics as st, pickle, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from latin_norm import norm
gmd, slim, out = sys.argv[1:4]; rng = random.Random(20261221); NDRAW = 2000
POS = (4, 5, 6)   # 1-based word positions

# ---------- Latin units: rubricated entries ff.100-126 ----------
txt = open(gmd, encoding='utf-8').read()
blocks = re.split(r'\n# (\d{3}[rv]\w*)\n', txt)
stream = []   # (is_entry_start, word)
for i in range(1, len(blocks)-1, 2):
    f = blocks[i]
    if not (100 <= int(f[:3]) <= 126): continue
    started = False
    for L in blocks[i+1].split('\n'):
        s = L.strip()
        if s.startswith(('Confidence:', 'Top:')): started = True; continue
        if not started: continue
        if s.startswith('Notes:'): break
        if not s or s.startswith(('Content:', 'Layout', 'Col.')): continue
        start = bool(re.search(r'\((red-brown|blue|red) [A-Z]\)', s))
        if re.match(r'^\(red\)', s): continue          # rubric heading line "(red) De X" — not running text
        s = re.sub(r'\|[^|]*\|', ' ', s); s = re.sub(r'\([^)]*\)', ' ', s); s = re.sub(r'^\d+\s+', '', s)
        s = re.sub(r'\[\?\]|[\[\]?]', '', s)
        ws = [norm(w) for w in re.split(r"[\s·,.;:/]+", s)]; ws = [w for w in ws if w]
        for j, w in enumerate(ws): stream.append((start and j == 0, w))
entries = []; cur = None
for st0, w in stream:
    if st0: cur = [w]; entries.append(cur)
    elif cur is not None: cur.append(w)
entries = [e for e in entries if len(e) >= 20]
lat_units = [e[:10] for e in entries]
def lat_null(rng):
    U = []
    for e in entries:
        s = rng.randrange(10, len(e) - 10 + 1); U.append(e[s:s+10])
    return U

# ---------- VMS units ----------
d = json.load(open(slim)); fnum = lambda f: int(re.match(r'f(\d+)', f).group(1))
herb = lambda f: (1 <= fnum(f) <= 57 and f != 'f57v') or fnum(f) in (65, 66)
pages = {}
for fol, L in d['pages'].items():
    if not herb(fol): continue
    lines = []
    for ln in sorted(L, key=lambda x: int(re.match(r'\d+', x).group(0)) if re.match(r'\d+', x) else 9999):
        t = L[ln].get('t', {}).get('ZLZB')
        if not t: continue
        ws = [w for w in re.split(r'[ .]+', t) if w and re.fullmatch(r'[a-z]+', w)]
        lines.append((L[ln].get('u', ''), ws))
    first = next((ws for u, ws in lines if u.startswith('@P') and len(ws) >= 6), None)
    others = [ws for u, ws in lines if len(ws) >= 6 and ws is not first]
    if first and others: pages[fol] = (first, others)
v_units = [p[0] for p in pages.values()]
def v_null(rng): return [rng.choice(p[1]) for p in pages.values()]

def S1(units, W): return sum(1 for u in units if any(len(u) >= p and u[p-1] == W for p in POS))
def S2(units):
    c = collections.Counter()
    for u in units:
        for t in {u[p-1] for p in POS if len(u) >= p}: c[t] += 1
    return c.most_common(1)[0] if c else ('', 0)
def nexts(units, W):
    return [u[p] for u in units for p in POS if len(u) > p and u[p-1] == W]
def S3(units, W):
    n = nexts(units, W)
    if len(n) < 3: return None
    return sum(c for _, c in collections.Counter(n).most_common(4)) / len(n)
def run(units, nullf, W, label):
    o1, (w2, o2) = S1(units, W), S2(units); o3 = S3(units, w2)
    n1, n2, n3 = [], [], []
    for _ in range(NDRAW):
        U = nullf(rng); n1.append(S1(U, W)); n2.append(S2(U)[1])
        x = S3(U, w2)
        if x is not None: n3.append(x)
    r = {}
    for name, o, n in (('S1', o1, n1), ('S2', o2, n2), ('S3', o3, n3)):
        if o is None or not n: r[name] = None; continue
        m, sd = st.mean(n), st.pstdev(n); tail = (1 + sum(x >= o for x in n)) / (1 + len(n))
        r[name] = dict(obs=o, mean=m, sd=sd, effect=o - m, ratio=(o - m) / sd if sd else float('nan'), tail=tail, ndraw=len(n))
    print(f"\n== {label}: units={len(units)}  W={W}  S2-best type='{w2}'")
    for k, v in r.items():
        if v: print(f"  {k}: obs {v['obs']:.3f}  null {v['mean']:.3f} ± {v['sd']:.3f}  effect {v['effect']:+.3f}  ratio {v['ratio']:.2f}  tail {v['tail']:.4f}  (draws {v['ndraw']})")
        else: print(f"  {k}: undefined")
    print('  words after S2-best in units:', collections.Counter(nexts(units, w2)).most_common(8))
    return r, w2

print('Latin entries (>=20 words):', len(entries)); print('  sample unit:', ' '.join(lat_units[0]))
print('  units with "gradu" in first 10 words:', sum('gradu' in u for u in lat_units), '/', len(lat_units))
LR, lw2 = run(lat_units, lat_null, 'in', 'LATIN CONTROL (Georgenberg De simplicibus)')
gate = LR['S1'] and LR['S1']['ratio'] >= 2
print('\nINSTRUMENT GATE (Latin S1 >= 2 SD):', 'PASS' if gate else 'FAIL')
VR, vw2 = run(v_units, v_null, 'daiin', 'VMS herbal line 1 (ZLZB)')
print('  daiin positions in line-1 units:', collections.Counter(i+1 for u in v_units for i, w in enumerate(u) if w == 'daiin'))
# power: plant daiin at position 5 in a fraction f of units
print('\nPOWER (plant daiin at word 5):')
nullS1 = [S1(v_null(random.Random(7 + k)), 'daiin') for k in range(1000)]; m0, sd0 = st.mean(nullS1), st.pstdev(nullS1)
for f in (0.05, 0.10, 0.15, 0.20, 0.30):
    eff = []
    for k in range(200):
        r2 = random.Random(1000 + k); U = [list(u) for u in v_units]
        for u in r2.sample(U, int(round(f * len(U)))): u[4] = 'daiin'
        eff.append((S1(U, 'daiin') - m0) / sd0)
    print(f"  f={f:.2f}  mean ratio {st.mean(eff):.2f}  share of runs >=2 SD {sum(e >= 2 for e in eff)/len(eff):.2f}")
pickle.dump(dict(LR=LR, VR=VR, lat_units=lat_units, v_units=v_units, gate=gate), open(f'{out}/c1_crib.pkl', 'wb'))
