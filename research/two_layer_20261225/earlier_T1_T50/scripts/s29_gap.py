"""T2-GAP: the order ladder for text diluted by nulls. Same null and reductions as s26 (imported unchanged); the statistic counts
ordered pairs (vord i, vord i+g), g = 1, 2, 3, same line, raw vords at least two edits apart, recurring on at least two pages.
Family-wise p over 9 reductions x 3 gaps.  Usage: python3 -I s29_gap.py dev|heldout|vms|power OUTJSONL [NDRAW]"""
import sys, os, json, random, pickle, collections, importlib.util
import numpy as np
from rapidfuzz.distance import Levenshtein
MODE, OUT = sys.argv[1], sys.argv[2]; NDRAW = int(sys.argv[3]) if len(sys.argv) > 3 else 400
sys.argv = [sys.argv[0], 'none', '/dev/null', '400']
spec = importlib.util.spec_from_file_location('L', 'scripts/s26_order_ladder.py'); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
g = L.g; GAPS = (1, 2, 3); STATS = [(r, gp) for r in L.RED for gp in GAPS]
def measure(pages, ndraw=NDRAW, seed=0):
    toks, pg, ln, pos = [], [], [], []; lid = 0
    for pi, p in enumerate(pages):
        for Ln in p:
            n = len(Ln)
            for j, w in enumerate(Ln):
                toks.append(w); pg.append(pi); ln.append(lid); pos.append(3 if n == 1 else 0 if j == 0 else 1 if j == n - 1 else 2)
            lid += 1
    types = sorted(set(toks)); tid = {w: i for i, w in enumerate(types)}; T = len(types)
    tok = np.array([tid[w] for w in toks], dtype=np.int64); pg = np.array(pg, dtype=np.int64); ln = np.array(ln); pos = np.array(pos, dtype=np.int64); NP = int(pg.max()) + 1
    fu = {u: i for i, u in enumerate(sorted({L.first_unit(w) for w in types}))}; lu = {u: i for i, u in enumerate(sorted({L.last_unit(w) for w in types}))}
    f_of = np.array([fu[L.first_unit(w)] for w in types], dtype=np.int64); l_of = np.array([lu[L.last_unit(w)] for w in types], dtype=np.int64)
    strat = ((pg * 4 + pos) * len(fu) + f_of[tok]) * len(lu) + l_of[tok]; order1 = np.lexsort((np.arange(len(tok)), strat))
    labs = []
    for name, f in L.RED.items():
        m, arr = {}, np.empty(T, dtype=np.int64)
        for i, w in enumerate(types): arr[i] = m.setdefault(f(w) if not w.startswith('?') else w, len(m))
        labs.append((arr, len(m)))
    same = {gp: ln[:-gp] == ln[gp:] for gp in GAPS}; memo = {}
    def dissim(a, b):
        code = a * T + b; u, inv = np.unique(code, return_inverse=True); res = np.empty(len(u), dtype=bool)
        for k, cd in enumerate(u.tolist()):
            v = memo.get(cd)
            if v is None:
                x, y = divmod(cd, T); v = Levenshtein.distance(types[x], types[y], score_cutoff=1) > 1; memo[cd] = v
            res[k] = v
        return res[inv]
    def stats(t):
        ok = {gp: same[gp] & dissim(t[:-gp], t[gp:]) for gp in GAPS}; out = []
        for arr, M in labs:
            lab = arr[t]
            for gp in GAPS:
                k = (lab[:-gp] * M + lab[gp:])[ok[gp]]; p = pg[:-gp][ok[gp]]
                if len(k) == 0: out.append(0); continue
                kp = np.unique(k * NP + p); kk = kp // NP
                b = np.flatnonzero(np.r_[True, kk[1:] != kk[:-1]]); e = np.r_[b[1:], len(kk)]; out.append(int(((e - b) >= 2).sum()))
        return out
    real = np.array(stats(tok), dtype=float); rng = np.random.default_rng(seed); null = np.empty((ndraw, len(real)))
    for d in range(ndraw):
        order2 = np.lexsort((rng.random(len(tok)), strat)); t2 = np.empty_like(tok); t2[order1] = tok[order2]; null[d] = stats(t2)
    mean, sd = null.mean(0), null.std(0, ddof=1); sds = np.where(sd > 0, sd, np.inf); z = (real - mean) / sds; zn = (null - mean) / sds
    res = dict(tokens=len(tok), ndraw=ndraw, real=real.tolist(), mean=mean.round(3).tolist(), sd=sd.round(3).tolist(), z=np.round(z, 2).tolist())
    for fam, sel in (('all', lambda s: True), ('g1', lambda s: s[1] == 1), ('g2', lambda s: s[1] == 2), ('g3', lambda s: s[1] == 3), ('g23', lambda s: s[1] > 1)):
        idx = [i for i, s in enumerate(STATS) if sel(s)]; mr = float(z[idx].max())
        res['fw_p_' + fam] = (1 + int((zn[:, idx].max(1) >= mr).sum())) / (ndraw + 1); res['best_' + fam] = list(STATS[idx[int(np.argmax(z[idx]))]]); res['maxz_' + fam] = round(mr, 2)
    return res
def with_nulls(units, forms, rng, share, endings=L.E1, nalt=3):
    """Two-layer word cipher (stem + rotating ending) with copy-and-alter nulls at a given share of all vords."""
    stem, alts = {}, {}
    for u in units:
        if u not in stem: stem[u] = forms[len(stem)]; alts[u] = rng.sample(endings, nalt)
    out, recent, q = [], collections.deque(maxlen=5), share
    for u in units:
        e = rng.choice([x for x in alts[u] if x not in recent] or alts[u]); recent.append(e); out.append(stem[u] + e)
        while rng.random() < q:
            s = rng.choice(out[-6:]); k = rng.randrange(len(s)); out.append(s[:k] + rng.choice('aoeydklrchtsiqn') + s[k + 1:])
    return out
def dev_texts():
    tm = L.template(); NT = sum(map(sum, tm)); forms = L.chain_forms(12000, 20262001); rng = random.Random(20262002)
    gart = pickle.load(open('work/german_tokens.pkl', 'rb'))['gart']; G = [gart[o:o + NT] for o in (0, 50000)]; T = []
    for sh in (0.5, 0.67):
        for i, c in enumerate(G): T.append(('POS', f'two-layer word Gart #{i + 1}, {int(sh * 100)}% nulls', L.layout(with_nulls(c, forms, rng, sh), tm)))
    T.append(('POS', 'two-layer word Gart #1, 80% nulls', L.layout(with_nulls(G[0], forms, rng, 0.8), tm)))
    for i, c in enumerate(G): T.append(('NEG', f'two-layer word Gart #{i + 1}, 50% nulls, shuffled in page', L.layout(with_nulls(L.shuffle_in_page(c[:], tm, rng), forms, rng, 0.5), tm)))
    T.append(('NEG', 'two-layer word Gart #1, 67% nulls, shuffled in page', L.layout(with_nulls(L.shuffle_in_page(G[0][:], tm, rng), forms, rng, 0.67), tm)))
    for k in (1, 2, 3, 4):
        p, bad = L.ts_pages(f'work/timm_herbal/herbal_selfcite_seed{k}.txt', True); T.append(('NEG', f'generator herbal-tuned s{k}', p))
    for k in (2, 3):
        p, bad = L.ts_pages(f'ext2/voynich-units/data/controls/selfcitation/selfcite_seed{k}.txt', False)
        for bi, blk in enumerate(L.blocks(p, NT)[:3]): T.append(('NEG', f'generator whole-MS s{k} block {bi + 1}', blk))
    return T
def heldout_texts():
    tm = L.template(); NT = sum(map(sum, tm)); forms = L.chain_forms(12000, 20262011); rng = random.Random(20262012)
    en = pickle.load(open('work/german_tokens.pkl', 'rb'))['enikel']; T = []
    for i, (o, sh) in enumerate(((0, 0.5), (8000, 0.5), (0, 0.67), (8000, 0.67))):
        c = en[o:o + NT]
        T.append(('POS', f'held-out Enikel #{i + 1}, {int(sh * 100)}% nulls', L.layout(with_nulls(c, forms, rng, sh, endings=L.E2, nalt=4), tm)))
        T.append(('NEG', f'held-out Enikel #{i + 1}, {int(sh * 100)}% nulls, shuffled in page', L.layout(with_nulls(L.shuffle_in_page(c[:], tm, rng), forms, rng, sh, endings=L.E2, nalt=4), tm)))
    for k in (6, 7, 8, 9, 10):
        p, bad = L.ts_pages(f'work/timm_herbal/herbal_selfcite_seed{k}.txt', True); T.append(('NEG', f'held-out generator herbal-tuned s{k}', p))
    return T
def plant(pages, lam, rng, shuffled, gart, GF):
    """Planted pages: period German, one vord per word in the section's own vords (rank-graded), INTERLEAVED with the page's own
    original vords in their original order (one original vord after each German word on average), cut to the original line lengths."""
    real = [w for p in pages for l in p for w in l if not w.startswith('?')]; vf = collections.Counter(real); vtypes = [w for w, _ in vf.most_common()]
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
        n = sum(map(len, p)); orig = [w for l in p for w in l]; blk = chunk[i:i + n]; i += n
        if shuffled: rng.shuffle(blk)
        mix, a, b = [], 0, 0
        while len(mix) < n:
            mix.append(book[blk[a]]); a += 1
            while rng.random() < 0.5 and len(mix) < n and b < len(orig): mix.append(orig[b]); b += 1
        page, j = [], 0
        for l in p: page.append(mix[j:j + len(l)]); j += len(l)
        out.append(page)
    return out
def show(cls, name, r):
    i = lambda red, gp: STATS.index((red, gp)); c = lambda red, gp: f"{int(r['real'][i(red, gp)])}/{r['mean'][i(red, gp)]:.0f} z{r['z'][i(red, gp)]:+.1f}"
    return (f"{cls:5s} {name:58s} tok {r['tokens']:6d} | full g1 {c('full vord', 1):>16s} g2 {c('full vord', 2):>16s} g3 {c('full vord', 3):>16s} | best {r['best_all'][0]} g{r['best_all'][1]} z{r['maxz_all']:+.1f} "
            f"fw p all {r['fw_p_all']:.4f} | gaps 2-3 only: z{r['maxz_g23']:+.1f} fw p {r['fw_p_g23']:.4f}")
if __name__ == '__main__':
    done = set()
    if os.path.exists(OUT): done = {json.loads(l)['name'] for l in open(OUT)}
    if MODE == 'power':
        gart = pickle.load(open('work/german_tokens.pkl', 'rb'))['gart'][:138000]; GF = collections.Counter(gart); texts = []
        for si, (sname, pred) in enumerate(L.sections().items()):
            pages = L.vms_pages(pred)
            for lam, rep, sh in [(lam, rep, False) for lam in (0.35, 0.5, 1.0) for rep in range(3)] + [(1.0, rep, True) for rep in range(3)]:
                rng = random.Random(20262100 + 1000 * si + int(lam * 100) * 10 + rep + (5000 if sh else 0))
                texts.append(('PLANT', f"{sname} | lam {lam} | rep {rep + 1} | {'shuffled control' if sh else 'planted, half nulls'}", plant(pages, lam, rng, sh, gart, GF)))
    else:
        texts = dict(dev=dev_texts, heldout=heldout_texts, vms=lambda: [('VMS', n, L.vms_pages(p)) for n, p in L.sections().items()])[MODE]()
    with open(OUT, 'a') as fh:
        for k, (cls, name, pages) in enumerate(texts):
            if name in done: continue
            r = measure(pages, seed=20262200 + k); r.update(cls=cls, name=name, mode=MODE, stats=[list(s) for s in STATS])
            fh.write(json.dumps(r) + '\n'); fh.flush(); print(show(cls, name, r), flush=True)
