"""T1b NUMBERED CODE (known-answer only): word types numbered and written as additive Roman numerals, through the contrast
instrument of s21. Usage: python3 -I s31_numbered.py OUTJSONL"""
import sys, os, json, random, pickle, importlib.util
from multiprocessing import Pool
import numpy as np
OUT = sys.argv[1]; sys.argv = [sys.argv[0], 'known', '/dev/null']
spec = importlib.util.spec_from_file_location('c', 'scripts/s21_contrast.py'); c = importlib.util.module_from_spec(spec); spec.loader.exec_module(c)
s, N = c.s, c.N
def roman(n):
    th, r = divmod(n, 1000); out = (roman(th) if th > 3 else 'm' * th)[:] + ('m' if th > 3 else '')
    for val, sym in ((500, 'd'), (100, 'c'), (50, 'l'), (10, 'x'), (5, 'v'), (1, 'i')):
        k, r = divmod(r, val); out += sym * k
    return out[:-1] + 'j' if out.endswith('i') else out
def run(a): return c.job(a)
if __name__ == '__main__':
    gart = pickle.load(open('work/german_tokens.pkl', 'rb'))['gart'][:138000]; macer = pickle.load(open('work/latin_expanded.pkl', 'rb'))
    assert [roman(k) for k in (1, 4, 9, 14, 40, 352, 1487, 4999, 12003)] == ['j', 'iiij', 'viiij', 'xiiij', 'xxxx', 'ccclij', 'mccccIxxxvij'.replace('I', 'l'), 'iiijmdcccclxxxxviiij', 'xijmiij'], [roman(k) for k in (1, 4, 9, 14, 40, 352, 1487, 4999, 12003)]
    jobs, idx = [], 700
    for sname, src, sseed in (('Gart', gart, 20262611), ('Macer', macer, 20262612)):
        order, freq = [], {}
        for w in src:
            if w not in freq: freq[w] = 0; order.append(w)
            freq[w] += 1
        rng = random.Random(sseed); perm = list(range(1, len(order) + 1)); rng.shuffle(perm); fo = {w: i for i, w in enumerate(order)}
        books = {'RANK': {w: roman(i + 1) for i, w in enumerate(sorted(order, key=lambda w: (-freq[w], fo[w])))},
                 'FIRST-NEED': {w: roman(i + 1) for i, w in enumerate(order)}, 'RANDOM': {w: roman(perm[i]) for i, w in enumerate(order)}}
        prng = random.Random(sseed + 100); starts = [prng.randrange(0, len(src) - 6000) for _ in range(4)]
        for arm, book in books.items():
            coded = [book[w] for w in src]
            for i, st in enumerate(starts):
                n = 3873
                while len(s.oe_pairs_from_words(coded[st:st + n])) < N + 100 and st + n < len(coded): n += 250
                jobs.append(('Words', f'{arm} numerals {sname} #{i + 1}', coded[st:st + n], idx)); idx += 1
        print(sname, 'types', len(order), 'sample', [books['RANK'][w] for w in src[:12]], flush=True)
    with Pool(2) as pool, open(OUT, 'w') as fh:
        for r in pool.imap(run, jobs, chunksize=1):
            fh.write(json.dumps(r) + '\n'); fh.flush(); v = [x for x in r['CHAR-2'] if x is not None]
            real = r['real']; print(f"{r['name']:34s} tokens {r['tokens']} real {real if real is None else round(real, 3)} stand-ins {np.mean(v):.3f} ({np.std(v, ddof=1):.3f}) excess {real - np.mean(v):+.3f} ratio {(real - np.mean(v)) / np.std(v, ddof=1):+.2f}" if real is not None and len(v) > 2 else f"{r['name']} could not be scored", flush=True)
