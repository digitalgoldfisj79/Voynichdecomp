"""T32, descriptive: would content underneath show?  The same splitter on pages built from real plant entries by the notation, and on the self-citation generator.   Usage: python3 s197_built.py"""
import sys, glob; exec(compile(open('/home/claude/scripts/s191_links.py').read().rsplit("if __name__ ==", 1)[0], 's191', 'exec'), globals())
from concurrent.futures import ProcessPoolExecutor
if __name__ == '__main__':
    J = []
    for tag in ('n4lean', 'n4many', 'n4lean4'):
        for d in range(5): b = pickle.load(open(f'work/T25_build_{tag}_{d}.pkl', 'rb'))['BUILT']; P = [(i, U(a), U(c)) for i, p in enumerate(b) for l in p['lines'] for a, c in zip(l['vords'][1:-2], l['vords'][2:-1]) if U(a) and U(c)]; k = np.random.default_rng(d).permutation(len(P))[:2740]; J.append((f'{tag} build {d}', [P[i] for i in sorted(k)]))
    for f in sorted(glob.glob('work/timm_herbal/*'))[:12]:
        try: t = [l.split() for l in open(f, encoding='utf-8', errors='replace').read().splitlines() if l.strip()]
        except IsADirectoryError: continue
        t = [[w for w in (U(re.sub('[^a-z]', '', x)) for x in l) if w] for l in t]; P = regroup(t)
        if len(P) > 2000: J.append((os.path.basename(f), P))
    OUT = {}
    with ProcessPoolExecutor(2) as ex:
        for k, o, n, r in ex.map(one, J): OUT[k] = dict(o, n=n, share=share(o)); print(f"{k[:34]:34s} n {n} | touch {o['touch'][0]:+.4f} | left-far {o['left'][0]:+.4f} | right-far {o['right'][0]:+.4f} | both-far {o['both'][0]:+.4f} (SE {o['both'][1]:.4f}) | share at the touch {share(o):.0%}", flush=True)
    json.dump(OUT, open('work/T32_built.json', 'w'), indent=1)
