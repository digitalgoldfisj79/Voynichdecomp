"""G3 arm: period German enciphered with this morning's draft German key, through the contrast instrument (known-answer only).
Usage: python3 -I s25_g3_contrast.py KEYDIR GART OUTJSONL"""
import sys, os, json, random, importlib.util
import numpy as np
keydir, gart, OUT = sys.argv[1:4]
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'out')); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import k3_engine as E3
from german_norm import tokens
K = E3.load(keydir); G = tokens(open(gart, encoding='utf-8').read()); C = [w for w in E3.encrypt(G, K) if w.isalpha()]
sys.argv = [sys.argv[0], 'known', '/dev/null']
spec = importlib.util.spec_from_file_location('c', 'scripts/s21_contrast.py'); c = importlib.util.module_from_spec(spec); spec.loader.exec_module(c)
from multiprocessing import Pool
if __name__ == '__main__':
    rng = random.Random(20261430); jobs = []
    for i in range(4):
        st = rng.randrange(0, len(C) - 3873 + 1); n = 3873
        while len(c.s.oe_pairs_from_words(C[st:st + n])) < c.N + 100 and st + n < len(C): n += 250
        jobs.append(('G3 German', f'G3(Gart) #{i + 1}', C[st:st + n], 500 + i))
    print('G3 ciphertext tokens', len(C), flush=True)
    with open(OUT, 'w') as fh:
        for r in map(c.job, jobs):   # sequential: the job function lives in a module loaded by path, which workers cannot import
            fh.write(json.dumps(r) + '\n'); msg = f"{r['name']} tokens {r['tokens']} real {r['real']:.3f}"
            for arm in ('CHAR-2', 'CRIB-1'):
                v = r[arm]; msg += f" | {arm} {np.mean(v):.3f} ({np.std(v, ddof=1):.3f}) excess {r['real'] - np.mean(v):+.3f} ratio {(r['real'] - np.mean(v)) / np.std(v, ddof=1):+.2f}"
            print(msg, flush=True)
