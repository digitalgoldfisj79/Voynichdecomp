"""T4 Phase 2 power: planted records on the Voynich itself, through the frozen record instrument (s35, unchanged).
'register': a share lam of pages replaced by Gart register lines (own line lengths) in the section's own vords, graded by rank.
'control' : the same planted pages with vords shuffled within the page.   'remedies': order-free remedy keywords, three to a line.
Usage: python3 -I s36_record_power.py OUTJSONL [SECTION ...]"""
import sys, os, json, random, collections, importlib.util
import numpy as np
OUT = sys.argv[1]; WANT = sys.argv[2:]; sys.argv = [sys.argv[0], 'none', '/dev/null', '400']
spec = importlib.util.spec_from_file_location('R2', 'scripts/s35_record2.py'); R2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(R2)
S, L = R2.S, R2.L; g = L.g
REG = S.register_lines(); RF = collections.Counter(w for l in REG for w in l)
def native_book(items_by_rank, real, rng):
    vf = collections.Counter(real); vtypes = [w for w, _ in vf.most_common()]; book = dict(zip(items_by_rank, vtypes))
    if len(items_by_rank) > len(vtypes):
        model = g.fit(real, list, 2); nrng = np.random.default_rng(rng.randrange(10 ** 9)); seen = set(vtypes); extra = []
        while len(extra) < len(items_by_rank) - len(vtypes):
            for w in g.gen(model, 2, 5000, nrng):
                if w not in seen: seen.add(w); extra.append(w)
        book.update(zip(items_by_rank[len(vtypes):], extra))
    return book
def plant(pages, lam, rng, kind):
    real = [w for p in pages for l in p for w in l if not w.startswith('?')]
    chosen = set(rng.sample(range(len(pages)), max(1, round(lam * len(pages))))); out = []
    if kind in ('register', 'control'):
        book = native_book(sorted(RF, key=lambda w: -RF[w]), real, rng); i = rng.randrange(0, len(REG))
        for pi, p in enumerate(pages):
            if pi not in chosen: out.append(p); continue
            need, page, n = sum(map(len, p)), [], 0
            while n < need:
                ln = REG[i % len(REG)]; i += 1; page.append([book[w] for w in ln]); n += len(ln)
            out.append(page)
    else:
        rs = [r for p in S.remedy_pages('free', 1, rng) for r in p]; fr = collections.Counter(c for r in rs for c in r)
        book = native_book(sorted(fr, key=lambda c: -fr[c]), real, rng); i = rng.randrange(0, len(rs))
        for pi, p in enumerate(pages):
            if pi not in chosen: out.append(p); continue
            page = []
            for ln in p:
                line = []
                while len(line) < len(ln): line += [book[c] for c in rs[i % len(rs)]]; i += 1
                page.append(line[:len(ln)])
            out.append(page)
    if kind == 'control':
        out = [S.shuffle_pages([p], rng)[0] if pi in chosen else p for pi, p in enumerate(out)]
    return out
if __name__ == '__main__':
    done = set()
    if os.path.exists(OUT): done = {json.loads(l)['name'] for l in open(OUT)}
    with open(OUT, 'a') as fh:
        for si, (sname, pred) in enumerate(L.sections().items()):
            if WANT and sname not in WANT: continue
            pages = L.vms_pages(pred)
            jobs = [(lam, rep, 'register') for lam in (0.25, 0.5, 1.0) for rep in range(3)] + [(1.0, rep, 'control') for rep in range(3)] + [(1.0, rep, 'remedies') for rep in range(3)]
            for lam, rep, kind in jobs:
                name = f"{sname} | lam {lam} | rep {rep + 1} | {kind}"
                if name in done: continue
                rng = random.Random(20263700 + 1000 * si + int(lam * 100) * 10 + rep + {'register': 0, 'control': 3000, 'remedies': 6000}[kind])
                r = R2.measure(plant(pages, lam, rng, kind), ndraw=400, seed=20263800 + 100 * si + int(lam * 100) + rep + {'register': 0, 'control': 7, 'remedies': 13}[kind])
                r.update(cls='PLANT', name=name, section=sname, lam=lam, rep=rep + 1, kind=kind, stats=[list(s) for s in R2.STATS])
                fh.write(json.dumps(r) + '\n'); fh.flush()
                print(f"{name:46s} tok {r['tokens']:6d} | best {' / '.join(r['best_all'])} z{r['maxz_all']:+5.1f} fw p {r['fw_p_all']:.4f} | unrelated family z{r['maxz_unrelated']:+5.1f} p {r['fw_p_unrelated']:.4f}", flush=True)
