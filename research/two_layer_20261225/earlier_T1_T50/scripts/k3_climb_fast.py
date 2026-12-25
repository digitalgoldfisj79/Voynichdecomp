"""HC1c: incremental likelihood hill-climb over K3 code permutations. Modes p1 (planted key) / p2 (Voynich).
Usage: python3 -I k3_climb_fast.py MODE KEYDIR LAT.pkl GEORG.md SLIM.json OUTDIR STEPS RESTARTS"""
import sys, os, re, json, random, copy, pickle, collections, math, time, csv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import k3_engine as E
mode, keydir, latp, gmd, slim, outdir = sys.argv[1:7]; STEPS, RESTARTS = int(sys.argv[7]), int(sys.argv[8]); os.makedirs(outdir, exist_ok=True)
base = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'k3_climb.py')).read()
pre_src = base.split("def codeset(K)")[0].split("STEPS, RESTARTS")[0]
g = {'__name__': 'hc'}; sys.argv = ['x', mode, keydir, latp, gmd, slim, outdir]
exec(base.split("if mode == 'p1':")[0].replace("sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))", ""), g)
K0, vocab, recombine, georg_nonherbal, write_key, flat, TABLES, entries, getc, setc = (g[k] for k in ('K0', 'vocab', 'recombine', 'georg_nonherbal', 'write_key', 'flat', 'TABLES', 'entries', 'getc', 'setc'))
TOT = sum(vocab.values()); STOPS = set('ckqgxtdpbfv')
types = list(vocab)
def weight(t, K): return vocab[t] * (11 if (t in K['nom'] and not K['nom'][t].endswith('+')) else 1)
def deps(t, K):
    D = set()
    if t in K['nom'] and not K['nom'][t].endswith('+'): D.add(('nom', t)); return D
    end_l = ''
    for l, c in K['end']:
        if t.endswith(l) and len(t) > len(l): end_l = l; D.add(('end', l)); break
    body = t[:len(t) - len(end_l)] if end_l else t; rest = body; matched = False
    for l, c in K['onset']:
        if l == 'VOWEL': continue
        if body.startswith(l) and (l != 'v' or (len(body) > 1 and body[1] in 'aeiou')): D.add(('onset', l)); rest = body[len(l):]; matched = True; break
    if not matched:
        if body[:1] in 'aeiou' or body[:1] == 'v': D.add(('onset', 'VOWEL')); rest = body[1:]
        else: rest = body[1:]
    for grp in re.findall(r'[aeiou]+|[^aeiou]+', rest):
        if grp[0] in 'aeiou': D.add(('vow', grp[0])); continue
        if grp[0] in STOPS:
            for l, c in K['gal']:
                if grp.startswith(l): D.add(('gal', l)); break
        if grp[0] in K['med']: D.add(('med', grp[0]))
    return D
class State:
    def __init__(self, K, W):
        self.K = copy.deepcopy(K); self.W = W
        self.code = {t: E.enc_word(t, self.K)[0] for t in types}
        self.cnt = collections.Counter()
        for t in types: self.cnt[self.code[t]] += weight(t, self.K)
        self.dep = collections.defaultdict(set)
        for t in types:
            for dd in deps(t, self.K): self.dep[dd].add(t)
        self.forms = []; self.tok = collections.defaultdict(list)
        for i, v in enumerate(W):
            fs = [v, v[:-2] + 'y'] if len(v) > 2 and v.endswith('dy') else [v]
            fs = fs + [f[1:] for f in fs if f.startswith('y') and len(f) > 1]
            self.forms.append(fs)
            for f in set(fs): self.tok[f].append(i)
        self.sc = [self.tscore(i) for i in range(len(W))]; self.total = sum(self.sc)
    def lp(self, c): n = self.cnt.get(c, 0); return math.log(n / TOT) if n > 0 else -30.0
    def tscore(self, i): return max(self.lp(f) for f in self.forms[i])
    def L(self): return self.total / len(self.W)
    def apply_swap(self, t, a, b):
        ca, cb = getc(self.K, t, a), getc(self.K, t, b); setc(self.K, t, a, cb); setc(self.K, t, b, ca)
        aff = self.dep[(t, a)] | self.dep[(t, b)]; changed = set(); old = {}
        for ty in aff:
            oc = self.code[ty]; nc = E.enc_word(ty, self.K)[0]
            if oc != nc:
                w = weight(ty, self.K); self.cnt[oc] -= w; self.cnt[nc] += w; old[ty] = oc; self.code[ty] = nc; changed |= {oc, nc}
        toks = set()
        for c in changed: toks.update(self.tok.get(c, ()))
        oldsc = {}
        for i in toks:
            s = self.tscore(i); oldsc[i] = self.sc[i]; self.total += s - self.sc[i]; self.sc[i] = s
        return (t, a, b, old, oldsc)
    def undo(self, rec):
        t, a, b, old, oldsc = rec
        ca, cb = getc(self.K, t, a), getc(self.K, t, b); setc(self.K, t, a, cb); setc(self.K, t, b, ca)
        for ty, oc in old.items():
            w = weight(ty, self.K); self.cnt[self.code[ty]] -= w; self.cnt[oc] += w; self.code[ty] = oc
        for i, s in oldsc.items(): self.total += s - self.sc[i]; self.sc[i] = s
def full_L(K, W):
    S = State(K, W); return S.L()
def climb(W, start, seed, log, T0=0.05):
    rng = random.Random(seed); S = State(start, W); cur = S.L(); best, bestK = cur, copy.deepcopy(S.K)
    sizes = [len(entries(S.K, t)) for t in TABLES]; t0 = time.time()
    for step in range(STEPS):
        T = T0 * (1 - step / STEPS); tb = rng.choices(TABLES, weights=sizes)[0]; a, b = rng.sample(entries(S.K, tb), 2)
        rec = S.apply_swap(tb, a, b); new = S.L()
        if new >= cur or (T > 0 and rng.random() < math.exp((new - cur) / T)):
            cur = new
            if cur > best: best, bestK = cur, copy.deepcopy(S.K)
        else: S.undo(rec)
        if step % 10000 == 0: log(f'  seed {seed} step {step} L {cur:.4f} best {best:.4f} ({time.time()-t0:.0f}s)')
    return bestK, best
def log(s): print(s, flush=True); open(f'{outdir}/climb_log.txt', 'a').write(s + '\n')
def coverage(K, W):
    S = State(K, W); return sum(1 for i in range(len(W)) if S.sc[i] > -30.0) / len(W)
def ils(W, log, tag):
    res = []
    for seed in range(1, RESTARTS + 1):
        b, lb = climb(W, K0, seed, log); res.append((lb, seed, b)); log(f'{tag} restart {seed}: train L {lb:.4f}')
    lb, seed, best = max(res, key=lambda x: x[0])
    for s2 in (5, 6):
        b, lb2 = climb(W, best, s2, log); log(f'{tag} continuation seed {s2} from seed {seed}: train L {lb2:.4f}')
        if lb2 > lb: lb, best = lb2, b
    return best, lb, res
if mode in ('p1', 'p1ils'):
    gsrc = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'k3_gate.py')).read()
    gg = {'K': K0, 'vocab': vocab, 'E': E, 'copy': copy, 'collections': collections}
    exec(gsrc.split("rng = random.Random(SEED)")[0].split("# usage ranks")[1], gg)
    Ktrue = gg['band_shuffle'](K0, random.Random(99))
    lat = georg_nonherbal()[:10000]; CT = E.encrypt(lat, Ktrue); h = len(CT) // 2; train, test = CT[:h], CT[h:]
    # equivalence check vs the earlier full implementation
    ref = g['L'](K0, train) if 'L' in g else None
    inc = full_L(K0, train)
    log(f'equivalence: incremental L {inc:.10f}  full L {ref if ref is None else f"{ref:.10f}"}')
    if ref is not None: assert abs(inc - ref) < 1e-9, 'incremental objective differs from the registered one'
    S = State(K0, train); rec0 = S.apply_swap('end', entries(K0, 'end')[0], entries(K0, 'end')[1]); S.undo(rec0)
    assert abs(S.L() - inc) < 1e-9, 'undo broken'
    FT = flat(Ktrue); keys = list(FT); recf = lambda K: sum(flat(K)[k] == FT[k] for k in keys) / len(keys)
    c0 = coverage(K0, test)
    log(f'P1: start recovery {recf(K0):.3f}; start test cov {c0:.4f}; TRUE key train L {full_L(Ktrue, train):.4f} test cov {coverage(Ktrue, test):.4f}')
    if mode == 'p1ils':
        best, lb, _ = ils(train, log, 'P1')
        pickle.dump(best, open(f'{outdir}/p1_bestkey.pkl', 'wb'))
        r, tc = recf(best), coverage(best, test); gate = (r - recf(K0) >= 0.20) and (tc - c0 >= 0.05)
        log(f'P1-ILS FINAL: train L {lb:.4f} recovery {r:.3f} (Δ {r-recf(K0):+.3f}); test cov {tc:.4f} (Δ {tc-c0:+.4f})  GATE {"PASS" if gate else "FAIL"}')
        pickle.dump(dict(gate=gate, L=lb, rec=r, tc=tc), open(f'{outdir}/p1_final.pkl', 'wb')); sys.exit(0)
    res = []
    for seed in range(1, RESTARTS + 1):
        b, lb = climb(train, K0, seed, log); r = recf(b); tc = coverage(b, test)
        log(f'P1 restart {seed}: train L {lb:.4f} recovery {r:.3f} test cov {tc:.4f}'); res.append((lb, r, tc, seed))
        pickle.dump(res, open(f'{outdir}/p1_results.pkl', 'wb'))
    lb, r, tc, seed = max(res); gate = (r - recf(K0) >= 0.20) and (tc - c0 >= 0.05)
    log(f'P1 BEST seed {seed}: recovery {r:.3f} (Δ {r-recf(K0):+.3f}); test cov {tc:.4f} (Δ {tc-c0:+.4f})  GATE {"PASS" if gate else "FAIL"}')
    pickle.dump(dict(res=res, gate=gate), open(f'{outdir}/p1_final.pkl', 'wb'))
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
    A = sect(lambda f: 1 <= fnum(f) <= 57 and f != 'f57v' and fnum(f) % 2 == 0); B = sect(lambda f: 103 <= fnum(f) <= 116)
    log(f'P2: train {len(train)}, A {len(A)}, B {len(B)}')
    best, lb, res = ils(train, log, 'P2'); seed = 'ILS'
    pickle.dump(best, open(f'{outdir}/p2_bestkey.pkl', 'wb')); write_key(best, f'{outdir}/key_found')
    for nm, W in (('train', train), ('A', A), ('B', B)):
        log(f'L {nm}: start {full_L(K0, W):.4f} found {full_L(best, W):.4f} | coverage start {coverage(K0, W):.4f} found {coverage(best, W):.4f}')
    log(f'P2 BEST seed {seed}; key written to {outdir}/key_found')
