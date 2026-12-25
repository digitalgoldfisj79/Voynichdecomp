"""T3 STRIP: remove what the generation layer explains (vords identical to, or one edit from, one of the ten vords before them on
the page), then run the frozen pair instrument (s26) on what remains.
Usage: python3 -I s30_strip.py dev|heldout|vms|power OUTJSONL [NDRAW]"""
import sys, os, json, random, pickle, collections, importlib.util
import numpy as np
from rapidfuzz.distance import Levenshtein
MODE, OUT = sys.argv[1], sys.argv[2]; NDRAW = int(sys.argv[3]) if len(sys.argv) > 3 else 400
sys.argv = [sys.argv[0], 'none', '/dev/null', '400']
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
L = load('L', 'scripts/s26_order_ladder.py'); sys.argv = [sys.argv[0], 'none', '/dev/null', '400']; G29 = load('G29', 'scripts/s29_gap.py'); g = L.g
W = 10
def strip(pages):
    out, dropped, total = [], 0, 0
    for p in pages:
        hist, page = collections.deque(maxlen=W), []
        for line in p:
            keep = []
            for w in line:
                total += 1
                if any(Levenshtein.distance(w, h, score_cutoff=1) <= 1 for h in hist): dropped += 1
                else: keep.append(w)
                hist.append(w)
            if keep: page.append(keep)
        if page: out.append(page)
    return out, dropped / max(total, 1)
def add_padding(vords, rng, share):
    out = []
    for v in vords:
        out.append(v)
        while rng.random() < share:
            s = rng.choice(out[-6:]); k = rng.randrange(len(s)); out.append(s[:k] + rng.choice('aoeydklrchtsiqn') + s[k + 1:])
    return out
def rank_code(units, vocab, GF, seed):
    vf = collections.Counter(vocab); vtypes = [w for w, _ in vf.most_common()]; gtypes = sorted(set(units), key=lambda w: -GF[w]); book = dict(zip(gtypes, vtypes))
    if len(gtypes) > len(vtypes):
        model = g.fit(vocab, list, 2); nrng = np.random.default_rng(seed); seen = set(vtypes); extra = []
        while len(extra) < len(gtypes) - len(vtypes):
            for w in g.gen(model, 2, 5000, nrng):
                if w not in seen: seen.add(w); extra.append(w)
        book.update(zip(gtypes[len(vtypes):], extra))
    return [book[u] for u in units]
def ts_words(path): return [w for l in open(path) for w in l.split() if w.isalpha()]
def dev_texts():
    tm = L.template(); NT = sum(map(sum, tm)); forms = L.chain_forms(12000, 20262301); rng = random.Random(20262302)
    gart = pickle.load(open('work/german_tokens.pkl', 'rb'))['gart'][:138000]; GF = collections.Counter(gart); G = [gart[o:o + NT] for o in (0, 50000)]; T = []
    for sh in (0.5, 0.67, 0.8):
        for i, c in enumerate(G): T.append(('POS', f'two-layer word Gart #{i + 1}, {int(sh * 100)}% padding', L.layout(G29.with_nulls(c, forms, rng, sh), tm)))
    voc = ts_words('work/timm_herbal/herbal_selfcite_seed1.txt')
    for i, c in enumerate(G): T.append(('POS', f'Gart #{i + 1} in generator vocabulary by rank, 67% padding', L.layout(add_padding(rank_code(c, voc, GF, 11 + i), rng, 0.67), tm)))
    T.append(('NEG', 'two-layer word Gart #1, 50% padding, shuffled in page', L.layout(G29.with_nulls(L.shuffle_in_page(G[0][:], tm, rng), forms, rng, 0.5), tm)))
    T.append(('NEG', 'two-layer word Gart #2, 80% padding, shuffled in page', L.layout(G29.with_nulls(L.shuffle_in_page(G[1][:], tm, rng), forms, rng, 0.8), tm)))
    T.append(('NEG', 'Gart #1 in generator vocabulary by rank, 67% padding, shuffled in page', L.layout(add_padding(rank_code(L.shuffle_in_page(G[0][:], tm, rng), voc, GF, 11), rng, 0.67), tm)))
    for k in (1, 2, 3, 4):
        p, bad = L.ts_pages(f'work/timm_herbal/herbal_selfcite_seed{k}.txt', True); T.append(('NEG', f'generator herbal-tuned s{k}', p))
    for k in (2, 3):
        p, bad = L.ts_pages(f'ext2/voynich-units/data/controls/selfcitation/selfcite_seed{k}.txt', False)
        for bi, blk in enumerate(L.blocks(p, NT)[:3]): T.append(('NEG', f'generator whole-MS s{k} block {bi + 1}', blk))
    return T
def heldout_texts():
    tm = L.template(); NT = sum(map(sum, tm)); forms = L.chain_forms(12000, 20262311); rng = random.Random(20262312)
    en = pickle.load(open('work/german_tokens.pkl', 'rb'))['enikel']; GF = collections.Counter(en); T = []; voc = ts_words('work/timm_herbal/herbal_selfcite_seed7.txt')
    for i, (o, sh) in enumerate(((0, 0.67), (8000, 0.8))):
        c = en[o:o + NT]
        T.append(('POS', f'held-out Enikel #{i + 1}, {int(sh * 100)}% padding', L.layout(G29.with_nulls(c, forms, rng, sh, endings=L.E2, nalt=4), tm)))
        T.append(('NEG', f'held-out Enikel #{i + 1}, {int(sh * 100)}% padding, shuffled in page', L.layout(G29.with_nulls(L.shuffle_in_page(c[:], tm, rng), forms, rng, sh, endings=L.E2, nalt=4), tm)))
    c = en[4000:4000 + NT]
    T.append(('POS', 'held-out Enikel in generator vocabulary by rank, 67% padding', L.layout(add_padding(rank_code(c, voc, GF, 21), rng, 0.67), tm)))
    T.append(('NEG', 'held-out Enikel in generator vocabulary by rank, 67% padding, shuffled in page', L.layout(add_padding(rank_code(L.shuffle_in_page(c[:], tm, rng), voc, GF, 21), rng, 0.67), tm)))
    for k in (6, 7, 8, 9, 10):
        p, bad = L.ts_pages(f'work/timm_herbal/herbal_selfcite_seed{k}.txt', True); T.append(('NEG', f'held-out generator herbal-tuned s{k}', p))
    return T
def plant(pages, lam, rng, shuffled, gart, GF, share=0.67):
    real = [w for p in pages for l in p for w in l if not w.startswith('?')]
    chosen = set(rng.sample(range(len(pages)), max(1, round(lam * len(pages)))))
    need = sum(len(l) for i in chosen for l in pages[i]); o = rng.randrange(0, len(gart) - need - 1); chunk = gart[o:o + need]
    out, i = [], 0
    book_src = rank_code(chunk, real, GF, rng.randrange(10 ** 9)); book = dict(zip(chunk, book_src))
    for pi, p in enumerate(pages):
        if pi not in chosen: out.append(p); continue
        n = sum(map(len, p)); blk = chunk[i:i + n]; i += n
        if shuffled: rng.shuffle(blk)
        mix = add_padding([book[w] for w in blk], rng, share)[:n]; page, j = [], 0
        for l in p: page.append(mix[j:j + len(l)]); j += len(l)
        out.append(page)
    return out
if __name__ == '__main__':
    done = set()
    if os.path.exists(OUT): done = {json.loads(l)['name'] for l in open(OUT)}
    if MODE == 'power':
        gart = pickle.load(open('work/german_tokens.pkl', 'rb'))['gart'][:138000]; GF = collections.Counter(gart); texts = []
        for si, (sname, pred) in enumerate(L.sections().items()):
            pages = L.vms_pages(pred)
            for lam, rep, sh in [(lam, rep, False) for lam in (0.5, 1.0) for rep in range(3)] + [(1.0, rep, True) for rep in range(3)]:
                rng = random.Random(20262400 + 1000 * si + int(lam * 100) * 10 + rep + (5000 if sh else 0))
                texts.append(('PLANT', f"{sname} | lam {lam} | rep {rep + 1} | {'shuffled control' if sh else 'planted, 67% padding'}", plant(pages, lam, rng, sh, gart, GF)))
    else:
        texts = dict(dev=dev_texts, heldout=heldout_texts, vms=lambda: [('VMS', n, L.vms_pages(p)) for n, p in L.sections().items()])[MODE]()
    with open(OUT, 'a') as fh:
        for k, (cls, name, pages) in enumerate(texts):
            if name in done: continue
            sp, share = strip(pages)
            r = L.measure(sp, ndraw=NDRAW, seed=20262500 + k); r.update(cls=cls, name=name, mode=MODE, stripped_share=round(share, 3), stats=[list(s) for s in L.STATS])
            fh.write(json.dumps(r) + '\n'); fh.flush()
            j = L.STATS.index(('full vord', 2, 'S')); jb = L.STATS.index((r['best_S2'][0], 2, 'S')); lift = lambda q: r['real'][q] / r['mean'][q] if r['mean'][q] else float('nan')
            print(f"{cls:5s} {name:74s} stripped {share:.2f} left {r['tokens']:6d} | full {int(r['real'][j])}/{r['mean'][j]:.0f} z{r['z'][j]:+.1f} lift {lift(j):.2f} | best {r['best_S2'][0]:20s} z{r['z'][jb]:+.1f} lift {lift(jb):.2f} fw p {r['fw_p_S2']:.4f}", flush=True)
