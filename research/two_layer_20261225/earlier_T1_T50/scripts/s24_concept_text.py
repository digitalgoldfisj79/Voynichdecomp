"""MODEL TEXT: a 104-concept combination text built from real tagged herbals, put through the contrast instrument.
Registered before running. Usage: python3 -I s24_concept_text.py OUTPKL"""
import sys, json, random, pickle, collections, importlib.util, itertools, string
from multiprocessing import Pool
import numpy as np
OUT = sys.argv[1]; sys.argv = [sys.argv[0], 'vms', '/dev/null']
spec = importlib.util.spec_from_file_location('g', 'scripts/s18_grammar_surrogates.py'); g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
H = json.load(open('dl_gpt/slots/input/historical.json')); P104 = set(H['p104']); ROLE = {'med': 0, 'part': 1, 'prep': 2, 'admin': 3}
def bundles(order):
    out = []
    for name in ('verse', 'silvatico', 'dictionary', 'short', 'simon'):
        for ent in H['texts'][name].values():
            run, gap = [], 0
            def flush():
                nonlocal run
                seen = []; [seen.append(c) for c in run if c not in seen]
                for i in range(0, len(seen), 4):
                    b = seen[i:i + 4]
                    if order == 'role': b = sorted(b, key=lambda c: ROLE[c.split('/')[0]])
                    elif order != 'text': b = sorted(b, key=lambda c: order.index('TMPA'[ROLE[c.split('/')[0]]]))
                    out.append(b)
                run = []
            for w, t in ent:
                if t in P104:
                    if run and gap > 2: flush()
                    run.append(t); gap = 0
                else: gap += 1
            if run: flush()
    return out
CODES = [a + b for a in string.ascii_lowercase for b in string.ascii_lowercase]
seg2 = lambda w: [w[i:i + 2] for i in range(0, len(w), 2)]
def job(a):
    order, key = a
    B = bundles(order); rng = random.Random(20261410 + key); codes = rng.sample(CODES, 104); cmap = dict(zip(sorted(P104), codes))
    toks = [''.join(cmap[c] for c in b) for b in B]
    r = dict(order=order, key=key, vords=len(toks), sizes=dict(collections.Counter(len(b) for b in B)), real=g.score(toks, 20261420 + key))
    for ai, (arm, seg, k) in enumerate((('UNIT-1', seg2, 1), ('CHAR-2', list, 2))):
        model = g.fit(toks, seg, k)
        r[arm] = [g.score(g.gen(model, k, len(toks), np.random.default_rng(7000 + 100 * key + 10 * ai + j + (500 if order == 'text' else 0))), 7100 + 100 * key + 10 * ai + j) for j in range(8)]
    return r
def scan_job(a):
    order, key = a
    B = bundles(order); rng = random.Random(20261410 + key); codes = rng.sample(CODES, 104); cmap = dict(zip(sorted(P104), codes))
    toks = [''.join(cmap[c] for c in b) for b in B]; model = g.fit(toks, seg2, 1)
    ends = collections.Counter((b[0].split('/')[0], b[-1].split('/')[0]) for b in B if len(b) >= 3)
    return dict(order=order, key=key, real=g.score(toks, 20261420 + key), sur=[g.score(g.gen(model, 1, len(toks), np.random.default_rng(9000 + 100 * key + j + 17 * sum(map(ord, order)))), 9100 + 100 * key + j) for j in range(6)], ends=dict((f'{a}-{b}', c) for (a, b), c in ends.most_common(3)))
if __name__ == '__main__' and len(sys.argv) > 1 and OUT.endswith('scan.pkl'):
    orders = []
    for p in itertools.permutations('TMPA'):
        o = ''.join(p)
        if o[::-1] not in orders: orders.append(o)
    res = []
    with Pool(2) as pool:
        for r in pool.imap(scan_job, [(o, k) for o in orders for k in (1, 2)]):
            res.append(r); v = r['sur']; print(f"{r['order']} key {r['key']} real {r['real']:.3f} stand-ins {np.mean(v):.3f} ({np.std(v, ddof=1):.3f}) excess {r['real'] - np.mean(v):+.3f} ratio {(r['real'] - np.mean(v)) / np.std(v, ddof=1):+.2f}  ends of 3+ runs {r['ends']}", flush=True)
            pickle.dump(res, open(OUT, 'wb'))
    sys.exit()
if __name__ == '__main__':
    res = []
    with Pool(2) as pool:
        for r in pool.imap(job, [(o, k) for o in ('role', 'text') for k in (1, 2, 3)]):
            res.append(r); msg = f"{r['order']:4s} key {r['key']} vords {r['vords']} sizes {dict(sorted(r['sizes'].items()))} real {r['real'] if r['real'] is None else round(r['real'], 3)}"
            for arm in ('UNIT-1', 'CHAR-2'):
                v = [x for x in r[arm] if x is not None]
                if r['real'] is not None and len(v) >= 3: msg += f" | {arm} {np.mean(v):.3f} ({np.std(v, ddof=1):.3f}) excess {r['real'] - np.mean(v):+.3f} ratio {(r['real'] - np.mean(v)) / np.std(v, ddof=1):+.2f}"
            print(msg, flush=True)
    pickle.dump(res, open(OUT, 'wb'))
