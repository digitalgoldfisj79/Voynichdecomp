"""HC1 hill-climb over K3 code permutations (pre-registered). Modes: p1 (planted-key positive control), p2 (Voynich).
Usage: python3 -I k3_climb.py MODE KEYDIR LAT_HERBAL.pkl GEORG.md SLIM.json OUTDIR"""
import sys, os, re, json, random, copy, pickle, collections, math, csv, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import k3_engine as E
from latin_norm import norm
mode, keydir, latp, gmd, slim, outdir = sys.argv[1:7]; os.makedirs(outdir, exist_ok=True)
K0 = E.load(keydir); vocab = collections.Counter(pickle.load(open(latp, 'rb')))
STEPS, RESTARTS = 2000, 3
OBJ = os.environ.get('HC_OBJ', 'J'); T0 = 0.05 if OBJ == 'L' else 0.001
TOT = sum(vocab.values())
FINALS = ['aiiin','aiin','ain','oiin','iin','in','eedy','edy','dy','eey','ey','y','ol','al','or','ar','am','l','r','m','s','o','d']
def split(w):
    for f in FINALS:
        if w.endswith(f) and len(w) > len(f): return w[:-len(f)], f
    return w, None
def recombine(W, seed):
    r = random.Random(seed); parts = [split(w) for w in W]; tails = [t for h, t in parts if t is not None]; r.shuffle(tails); it = iter(tails)
    return [h + next(it) if t is not None else h for h, t in parts]
def codeset(K): return set(E.build_index(vocab, K).keys())
def cov(W, S, pre='y'):
    n = 0
    for v in W:
        forms = [v, v[:-2] + 'y'] if len(v) > 2 and v.endswith('dy') else [v]
        if v == pre or any(f in S or (f.startswith(pre) and f[len(pre):] in S) for f in forms): n += 1
    return n / len(W)
def J(K, train, recs):
    if OBJ == 'L': return L(K, train)
    S = codeset(K); return cov(train, S) - sum(cov(r, S) for r in recs) / len(recs)
def L(K, W, pre='y'):
    idx = E.build_index(vocab, K); lp = {c: math.log(sum(ws.values()) / TOT) for c, ws in idx.items()}; s = 0.0
    for v in W:
        forms = [v, v[:-2] + 'y'] if len(v) > 2 and v.endswith('dy') else [v]
        best = max([lp.get(f, -30.0) for f in forms] + [lp.get(f[len(pre):], -30.0) for f in forms if f.startswith(pre) and len(f) > len(pre)])
        s += best
    return s / len(W)
TABLES = ('onset', 'gal', 'end', 'nom', 'med', 'vow')
def entries(K, t):
    if t in ('onset', 'gal', 'end'): return [l for l, c in K[t]]
    if t == 'nom': return [l for l, c in K['nom'].items() if not c.endswith('+')]
    return list(K[t].keys())
def getc(K, t, l):
    return dict(K[t])[l] if t in ('onset', 'gal', 'end') else K[t][l]
def setc(K, t, l, c):
    if t in ('onset', 'gal', 'end'): K[t] = [(a, c if a == l else b) for a, b in K[t]]
    else: K[t][l] = c
def swap(K, rng):
    S = copy.deepcopy(K); sizes = [len(entries(S, t)) for t in TABLES]
    t = rng.choices(TABLES, weights=sizes)[0]; a, b = rng.sample(entries(S, t), 2)
    ca, cb = getc(S, t, a), getc(S, t, b); setc(S, t, a, cb); setc(S, t, b, ca); return S
def flat(K): return {(t, l): getc(K, t, l) for t in TABLES for l in entries(K, t)}
def climb(train, start, seed, log):
    rng = random.Random(seed); recs = [recombine(train, s) for s in (101, 102, 103)]
    cur = start; jc = J(cur, train, recs); best, jb = cur, jc; t0 = time.time()
    for step in range(STEPS):
        T = T0 * (1 - step / STEPS); cand = swap(cur, rng); jn = J(cand, train, recs)
        if jn >= jc or (T > 0 and rng.random() < math.exp((jn - jc) / T)): cur, jc = cand, jn
        if jc > jb: best, jb = cur, jc
        if step % 500 == 0: log(f'  seed {seed} step {step} J {jc:.4f} best {jb:.4f} ({time.time()-t0:.0f}s)')
    return best, jb
def log(s):
    print(s, flush=True); open(f'{outdir}/climb_log.txt', 'a').write(s + '\n')
def georg_nonherbal():
    txt = open(gmd, encoding='utf-8').read(); blocks = re.split(r'\n# (\d{3}[rv]\w*)\n', txt); ws = []
    for i in range(1, len(blocks) - 1, 2):
        f = int(blocks[i][:3])
        if 18 <= f <= 50 or 100 <= f <= 126: continue
        started = False
        for L in blocks[i+1].split('\n'):
            s = L.strip()
            if s.startswith(('Confidence:', 'Top:')): started = True; continue
            if not started: continue
            if s.startswith(('Notes:', 'Margins:')): break
            if not s or s.startswith(('Content:', 'Layout', 'Col.')): continue
            s = re.sub(r'\|[^|]*\|', ' ', s); s = re.sub(r'\([^)]*\)', ' ', s); s = re.sub(r'^\d+\s+', '', s); s = re.sub(r'\[\?\]|[\[\]?]', '', s)
            ws += [norm(w) for w in re.split(r"[\s·,.;:/]+", s) if norm(w)]
    return ws
def write_key(K, d):
    os.makedirs(d, exist_ok=True)
    for f in os.listdir(keydir):
        if f.endswith('.csv') or f.endswith('.json'):
            open(os.path.join(d, f), 'w', encoding='utf-8').write(open(os.path.join(keydir, f), encoding='utf-8').read())
    def rw(fname, mapping):
        rows = list(csv.DictReader(open(os.path.join(d, fname), encoding='utf-8')))
        for r in rows:
            if r['latin'] in mapping: r['code'] = mapping[r['latin']]
        with open(os.path.join(d, fname), 'w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    rw('key_onset.csv', dict(K['onset'])); rw('key_gallows.csv', dict(K['gal'])); rw('key_ending.csv', dict(K['end']))
    rw('key_nomenclator.csv', K['nom']); rw('key_medial.csv', K['med']); rw('key_vowel.csv', K['vow'])
if mode == 'p1':
    import importlib.util
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'k3_gate.py')).read()
    g = {'K': K0, 'vocab': vocab, 'E': E, 'copy': copy, 'collections': collections}
    exec(src.split("rng = random.Random(SEED)")[0].split("# usage ranks")[1].replace('\nuse = collections.Counter()', '\nuse = collections.Counter()', 1), g)
    Ktrue = g['band_shuffle'](K0, random.Random(99))
    lat = georg_nonherbal()[:10000]; CT = E.encrypt(lat, Ktrue); h = len(CT) // 2; train, test = CT[:h], CT[h:]
    FT = flat(Ktrue); keys = list(FT)
    rec = lambda K: sum(flat(K)[k] == FT[k] for k in keys) / len(keys)
    log(f'P1: entries {len(keys)}; start recovery {rec(K0):.3f}; start test coverage {cov(test, codeset(K0)):.4f}; true-key test coverage {cov(test, codeset(Ktrue)):.4f}')
    results = []
    for seed in range(1, RESTARTS + 1):
        b, jb = climb(train, K0, seed, log); r = rec(b); tc = cov(test, codeset(b))
        log(f'P1 restart {seed}: train J {jb:.4f}  recovery {r:.3f}  test coverage {tc:.4f}'); results.append((jb, r, tc, seed))
        pickle.dump(results, open(f'{outdir}/p1_results.pkl', 'wb'))
    jb, r, tc, seed = max(results)
    gate = (r - rec(K0) >= 0.20) and (tc - cov(test, codeset(K0)) >= 0.05)
    log(f'P1 BEST (by train J) seed {seed}: recovery {r:.3f} (start {rec(K0):.3f}, Δ {r-rec(K0):+.3f}); test coverage {tc:.4f} (start {cov(test, codeset(K0)):.4f}, Δ {tc-cov(test, codeset(K0)):+.4f})  GATE {"PASS" if gate else "FAIL"}')
    pickle.dump(dict(results=results, gate=gate), open(f'{outdir}/p1_final.pkl', 'wb'))
else:
    d = json.load(open(slim)); fnum = lambda f: int(re.match(r'f(\d+)', f).group(1))
    def sect(pred):
        W = []
        for fol in sorted(d['pages'], key=fnum):
            if not pred(fol): continue
            for ln, rec in d['pages'][fol].items():
                t = rec.get('t', {}).get('ZLZB')
                if t: W += [w for w in re.split(r'[ .]+', t) if w and re.fullmatch(r'[a-z]+', w)]
        return W
    train = sect(lambda f: 1 <= fnum(f) <= 57 and f != 'f57v' and fnum(f) % 2 == 1)
    A = sect(lambda f: 1 <= fnum(f) <= 57 and f != 'f57v' and fnum(f) % 2 == 0)
    B = sect(lambda f: 103 <= fnum(f) <= 116)
    log(f'P2: train {len(train)} tokens, held-out A {len(A)}, B {len(B)}')
    results = []
    for seed in range(1, RESTARTS + 1):
        b, jb = climb(train, K0, seed, log); results.append((jb, seed, b))
        log(f'P2 restart {seed}: train J {jb:.4f}'); pickle.dump([(j, s) for j, s, _ in results], open(f'{outdir}/p2_results.pkl', 'wb'))
    jb, seed, best = max(results, key=lambda x: x[0])
    write_key(best, f'{outdir}/key_found')
    for nm, W in (('train', train), ('A', A), ('B', B)):
        recs = [recombine(W, s) for s in (101, 102, 103)]
        log(f'J {nm}: start {J(K0, W, recs):+.4f}  found {J(best, W, recs):+.4f}')
    log(f'P2 BEST seed {seed}; key written to {outdir}/key_found (hash before validation)')
