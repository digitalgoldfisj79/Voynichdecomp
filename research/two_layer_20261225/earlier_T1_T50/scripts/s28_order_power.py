"""T2 Phase 2 power: planted running text on the Voynich itself, through the frozen order-ladder instrument (s26, unchanged).
A share lam of a section's pages is replaced by period German written one vord per word in the section's own vord types,
commonest word -> commonest vord (rank grading); extra word types get new vords from the section's character-trigram chain.
Control: the same with the German words shuffled within the page.  Usage: python3 -I s28_order_power.py OUTJSONL [SECTION ...]"""
import sys, os, json, random, pickle, collections, importlib.util
import numpy as np
OUT = sys.argv[1]; WANT = sys.argv[2:]
sys.argv = [sys.argv[0], 'none', '/dev/null', '400']
spec = importlib.util.spec_from_file_location('L', 'scripts/s26_order_ladder.py'); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
g = L.g
gart = pickle.load(open('work/german_tokens.pkl', 'rb'))['gart']
if os.environ.get('GART_MAX'): gart = gart[:int(os.environ['GART_MAX'])]   # variant b: prose body only (the book's register starts near token 133,000)
GF = collections.Counter(gart)
def plant(pages, lam, rng, shuffled):
    real = [w for p in pages for l in p for w in l if not w.startswith('?')]
    vf = collections.Counter(real); vtypes = [w for w, _ in vf.most_common()]
    chosen = set(rng.sample(range(len(pages)), max(1, round(lam * len(pages)))))
    need = sum(len(l) for i in chosen for l in pages[i]); o = rng.randrange(0, len(gart) - need - 1); chunk = gart[o:o + need]
    gtypes = sorted(set(chunk), key=lambda w: -GF[w]); book = dict(zip(gtypes, vtypes))
    if len(gtypes) > len(vtypes):
        model = g.fit(real, list, 2); nrng = np.random.default_rng(rng.randrange(10 ** 9)); seen = set(vtypes); extra = []
        while len(extra) < len(gtypes) - len(vtypes):
            for w in g.gen(model, 2, 5000, nrng):
                if w not in seen: seen.add(w); extra.append(w)
        book.update(zip(gtypes[len(vtypes):], extra))
    out, i = [], 0
    for pi, p in enumerate(pages):
        if pi not in chosen: out.append(p); continue
        n = sum(map(len, p)); blk = chunk[i:i + n]; i += n
        if shuffled: rng.shuffle(blk)
        page, j = [], 0
        for l in p: page.append([book[w] for w in blk[j:j + len(l)]]); j += len(l)
        out.append(page)
    return out
if __name__ == '__main__':
    secs = L.sections(); done = set()
    if os.path.exists(OUT): done = {json.loads(l)['name'] for l in open(OUT)}
    with open(OUT, 'a') as fh:
        for si, (sname, pred) in enumerate(secs.items()):
            if WANT and sname not in WANT: continue
            pages = L.vms_pages(pred)
            jobs = [(lam, rep, False) for lam in (0.1, 0.2, 0.35, 0.5, 1.0) for rep in range(3)] + [(lam, rep, True) for lam in (0.5, 1.0) for rep in range(3)]
            for lam, rep, sh in jobs:
                name = f"{sname} | lam {lam} | rep {rep + 1} | {'shuffled control' if sh else 'planted'}"
                if name in done: continue
                rng = random.Random(20261800 + 1000 * si + int(lam * 100) * 10 + rep + (500 if sh else 0))
                r = L.measure(plant(pages, lam, rng, sh), ndraw=400, seed=20261900 + 100 * si + int(lam * 100) + rep + (7 if sh else 0))
                r.update(cls='PLANT', name=name, section=sname, lam=lam, rep=rep + 1, shuffled=sh, stats=[list(s) for s in L.STATS])
                fh.write(json.dumps(r) + '\n'); fh.flush()
                j = L.STATS.index(('full vord', 2, 'S')); jb = L.STATS.index((r['best_S2'][0], 2, 'S'))
                print(f"{name:58s} full {int(r['real'][j])}/{r['mean'][j]:.0f} z{r['z'][j]:+.1f} lift {r['real'][j] / r['mean'][j]:.2f} | best {r['best_S2'][0]:18s} z{r['z'][jb]:+.1f} lift {r['real'][jb] / r['mean'][jb]:.2f} fw p {r['fw_p_S2']:.4f}", flush=True)
