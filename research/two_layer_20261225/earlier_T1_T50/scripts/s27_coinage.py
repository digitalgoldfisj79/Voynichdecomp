"""T1 COINAGE (known-answer only): can a word-per-vord CODE hide under the word grammar?
Code groups are drawn from the character-trigram chain fitted to Voynich herbal A (inventory use only). Period German (Gart 1487)
and Latin (Macer, diplomatic) word types get groups by FIRST-NEED, RANK or RANDOM assignment; each coded text goes through the
contrast instrument of s21 (real opening->ending link against 6 character-trigram stand-ins fitted to the coded text itself).
Registered in out/RESULTS_running.md before running. Resumable (jsonl).
Usage: python3 -I s27_coinage.py OUTJSONL [NPROC]"""
import sys, os, json, math, random, pickle, importlib.util
from multiprocessing import Pool
import numpy as np
OUT = sys.argv[1]; NPROC = int(sys.argv[2]) if len(sys.argv) > 2 else 2
sys.argv = [sys.argv[0], 'known', '/dev/null']
spec = importlib.util.spec_from_file_location('c', 'scripts/s21_contrast.py'); c = importlib.util.module_from_spec(spec); spec.loader.exec_module(c)
g, s, N = c.g, c.s, c.N

def chain_and_forms(need, seed):
    hA = [w for fam, name, toks in c.chunks_vms() if name.startswith('herbal A') for w in toks]
    model = g.fit(hA, list, 2); rng = np.random.default_rng(seed); forms, seen = [], set()
    while len(forms) < need:
        for w in g.gen(model, 2, 20000, rng):
            if w not in seen: seen.add(w); forms.append(w)
    return model, forms[:need], len(hA)

def logp(model, w):
    ctx, lp = ('^', '^'), 0.0
    for x in list(w) + ['$']:
        keys, cum = model[ctx]; j = keys.index(x); p = cum[j] - (cum[j - 1] if j else 0.0); lp += math.log(p)
        if x != '$': ctx = (ctx[1], x)
    return lp

def codebooks(src, model, forms, seed):
    order, freq = [], {}
    for w in src:
        if w not in freq: freq[w] = 0; order.append(w)
        freq[w] += 1
    F = forms[:len(order)]; rng = random.Random(seed)
    first = dict(zip(order, F))
    byfreq = sorted(order, key=lambda w: (-freq[w], order.index(w) if len(order) < 3000 else 0)); byprob = sorted(F, key=lambda f: -logp(model, f))
    rank = dict(zip(byfreq, byprob))
    sh = F[:]; rng.shuffle(sh); rnd = dict(zip(order, sh))
    return {'FIRST-NEED': first, 'RANK': rank, 'RANDOM': rnd}, len(order)

def run(a):
    return c.job(a)

if __name__ == '__main__':
    gart = pickle.load(open('work/german_tokens.pkl', 'rb'))['gart']; macer = pickle.load(open('work/latin_expanded.pkl', 'rb'))
    need = max(len(set(gart)), len(set(macer)))
    model, forms, nh = chain_and_forms(need, 20261501)
    print('herbal A tokens for the chain', nh, '| unique code groups drawn', len(forms), flush=True)
    jobs, idx = [], 600
    for sname, src, sseed in (('Gart', gart, 20261511), ('Macer', macer, 20261512)):
        books, ntypes = codebooks(src, model, forms, sseed)
        print(sname, 'tokens', len(src), 'types', ntypes, flush=True)
        prng = random.Random(sseed + 100); starts = [prng.randrange(0, len(src) - 6000) for _ in range(4)]
        for arm, book in books.items():
            coded = [book[w] for w in src]
            for i, st in enumerate(starts):
                n = 3873
                while len(s.oe_pairs_from_words(coded[st:st + n])) < N + 100 and st + n < len(coded): n += 250
                jobs.append(('Words', f'{arm} {sname} #{i + 1}', coded[st:st + n], idx)); idx += 1
    done = set()
    if os.path.exists(OUT): done = {json.loads(l)['name'] for l in open(OUT)}
    jobs = [j for j in jobs if j[1] not in done]
    print('chunks to run', len(jobs), flush=True)
    with Pool(NPROC) as pool, open(OUT, 'a') as fh:
        for r in pool.imap_unordered(run, jobs, chunksize=1):
            fh.write(json.dumps(r) + '\n'); fh.flush()
            v = [x for x in r['CHAR-2'] if x is not None]
            print(f"{r['name']:24s} tokens {r['tokens']} real {r['real']:.3f} stand-ins {np.mean(v):.3f} ({np.std(v, ddof=1):.3f}) excess {r['real'] - np.mean(v):+.3f} ratio {(r['real'] - np.mean(v)) / np.std(v, ddof=1):+.2f}", flush=True)
