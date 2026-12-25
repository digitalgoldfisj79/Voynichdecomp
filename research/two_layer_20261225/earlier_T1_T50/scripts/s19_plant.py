"""PLANT: power of the CHAR-2 surrogate comparison for two-piece remedy-bundle vords (registered before running).
Resumable: each finished job is appended to OUT.jsonl. Usage: python3 -I s19_plant.py OUTPREFIX"""
import sys, os, csv, json, random, collections, importlib.util
from multiprocessing import Pool
import numpy as np
OUTP = sys.argv[1]; SHUF = len(sys.argv) > 2 and sys.argv[2] == 'shuf'; sys.argv = [sys.argv[0], 'vms', '/dev/null']
spec = importlib.util.spec_from_file_location('g', 'scripts/s18_grammar_surrogates.py'); g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
s = g.s
sp = lambda x: [y.strip() for y in x.split('|') if y.strip()]
REM = list(csv.DictReader(open('src/Herbal_bundles.csv', encoding='utf-8-sig')))
PAIRS = [(a[0], b[0]) for a, b in ((sp(r['topics']), sp(r['administration_104'])) for r in REM) if a and b]
def mi(P):
    n = len(P); J = collections.Counter(P); A = collections.Counter(a for a, _ in P); B = collections.Counter(b for _, b in P)
    return float(sum(c / n * np.log2(c * n / (A[x] * B[y])) for (x, y), c in J.items()))
PHARMA = None
def job(a):
    filler_kind, lam, rep = a
    seed = 20261340 + 1000 * rep + int(lam * 100) + (500000 if filler_kind == 'V' else 0)
    nrng = np.random.default_rng(seed); rng = random.Random(seed)
    filler = list(PHARMA) if filler_kind == 'V' else g.gen(g.fit(PHARMA, g.seg_char, 2), 2, len(PHARMA), np.random.default_rng(20261340 + rep))
    steps = s.learn(collections.Counter(filler)); inv = (collections.Counter(), collections.Counter())
    for w in filler:
        v = s.apply(w, steps)
        if len(v) > 1: inv[0][v[0]] += 1; inv[1][v[-1]] += 1
    def key(concepts, pos):
        pcs = list(inv[pos]); p = np.array([inv[pos][x] for x in pcs], float); p /= p.sum()
        ch = nrng.choice(len(pcs), size=len(concepts), replace=len(concepts) > len(pcs), p=p)
        return {c: pcs[i] for c, i in zip(sorted(concepts), ch)}
    ka = key({x for x, _ in PAIRS}, 0); kb = key({y for _, y in PAIRS}, 1)
    keyed = [(ka[x], kb[y]) for x, y in PAIRS]; planted = mi(keyed)
    mixed = list(filler); k = int(round(lam * len(mixed)))
    for i in rng.sample(range(len(mixed)), k):
        o, e = rng.choice(keyed)
        if SHUF: e = rng.choice(keyed)[1]   # control: ending drawn independently of opening
        mixed[i] = o + e
    real = g.score(mixed, seed + 1)
    sur = [g.score(g.gen(g.fit(mixed, g.seg_char, 2), 2, len(mixed), np.random.default_rng(seed + 10 + j)), seed + 20 + j) for j in range(6)]
    return dict(filler=filler_kind, lam=lam, rep=rep, planted_mi=planted, real=real, sur=sur)
if __name__ == '__main__':
    PHARMA = g.vms_targets()['pharma all']
    done = set()
    if os.path.exists(OUTP + '.jsonl'):
        for l in open(OUTP + '.jsonl'): r = json.loads(l); done.add((r['filler'], r['lam'], r['rep']))
    jobs = [(f, lam, rep) for rep in range(4) for lam in ((0.2, 0.35, 0.5) if SHUF else (0.0, 0.1, 0.2, 0.35, 0.5)) for f in ('K', 'V') if (f, lam, rep) not in done]
    print('pairs', len(PAIRS), 'topics', len({x for x, _ in PAIRS}), 'admins', len({y for _, y in PAIRS}), 'unkeyed MI', round(mi(PAIRS), 3), 'jobs to run', len(jobs), flush=True)
    def init(p):
        global PHARMA; PHARMA = p
    with Pool(2, initializer=init, initargs=(PHARMA,)) as pool, open(OUTP + '.jsonl', 'a') as fh:
        for r in pool.imap_unordered(job, jobs, chunksize=1):
            fh.write(json.dumps(r) + '\n'); fh.flush()
            v = [x for x in r['sur'] if x is not None]; d = r['real'] - np.mean(v)
            print(f"{r['filler']} lam {r['lam']:.2f} rep {r['rep']} planted MI {r['planted_mi']:.3f} real {r['real']:.3f} sur {np.mean(v):.3f} ({np.std(v, ddof=1):.3f}) delta {d:+.3f} ratio {d / np.std(v, ddof=1):+.2f}", flush=True)
