"""T4 RECORD test, variant 2 (candidate frozen instrument): are lines records?
Statistics, for every unordered pair of vords that share a line (m = number of pages on which the pair shares a line):
  Q  = sum C(m, 2)                     pairs that share a line on many pages weigh more
  X2 = sum (m - E)^2 / (E + 0.5)       chi-square against the shuffle expectation E of every pair (E from a separate bank of draws)
on two pair sets (all pairs at least two edits apart; form-unrelated pairs: different first glyph unit, different last crib piece and
at least three edits apart) and two labels (full vord; stem = last crib piece dropped): 8 statistics, family-wise p from the same draws.
Null: shuffle vords within the page among positions with the same place in the line, first glyph unit and last crib piece.
Usage: python3 -I s35_record2.py dev|heldout|vms OUTJSONL [NDRAW]"""
import sys, os, json, random, pickle, collections, importlib.util
import numpy as np
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
MODE, OUT = sys.argv[1], sys.argv[2]; NDRAW = int(sys.argv[3]) if len(sys.argv) > 3 else 400
sys.argv = [sys.argv[0], 'none', '/dev/null', '400']
spec = importlib.util.spec_from_file_location('S', 'scripts/s33_record.py'); S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
L = S.L; seg_crib = S.seg_crib; NE = 150
COMBOS = [(lab, ps) for lab in ('full vord', 'stem') for ps in ('all pairs', 'unrelated pairs')]
STATS = [(lab, ps, k) for lab, ps in COMBOS for k in ('Q', 'X2')]
def measure(pages, ndraw=NDRAW, seed=0, nE=NE):
    toks, pg, pos, lens = [], [], [], []
    for pi, p in enumerate(pages):
        for Ln in p:
            n = len(Ln); lens.append(n)
            for j, w in enumerate(Ln): toks.append(w); pg.append(pi); pos.append(3 if n == 1 else 0 if j == 0 else 1 if j == n - 1 else 2)
    types = sorted(set(toks)); tid = {w: i for i, w in enumerate(types)}; T = len(types)
    tok = np.array([tid[w] for w in toks], dtype=np.int64); pg = np.array(pg, dtype=np.int64); pos = np.array(pos, dtype=np.int64); NP = int(pg.max()) + 1
    ph = np.array([w.startswith('?') for w in types])
    D = process.cdist(types, types, scorer=Levenshtein.distance, score_cutoff=2, dtype=np.uint8, workers=2); near1, near2 = D <= 1, D <= 2
    def ids(f):
        m = {}; return np.array([m.setdefault(f(w), len(m)) for w in types], dtype=np.int64)
    f1, lpc = ids(L.first_unit), ids(lambda w: seg_crib(w)[-1]); stem = ids(lambda w: w if w.startswith('?') else L.RED['drop last piece'](w)); full = np.arange(T, dtype=np.int64)
    strat = ((pg * 4 + pos) * (int(f1.max()) + 1) + f1[tok]) * (int(lpc.max()) + 1) + lpc[tok]
    order1 = np.lexsort((np.arange(len(tok)), strat)); _, cnt = np.unique(strat, return_counts=True); movable = float(cnt[cnt > 1].sum()) / len(tok)
    PI, PJ, s = [], [], 0
    for n in lens:
        if n > 1:
            i, j = np.triu_indices(n, 1); PI.append(i + s); PJ.append(j + s)
        s += n
    PI = np.concatenate(PI); PJ = np.concatenate(PJ); PP = pg[PI]
    def counts(t):
        a, b = t[PI], t[PJ]; ok = ~(ph[a] | ph[b]); allp = ok & ~near1[a, b]; unr = ok & ~near2[a, b] & (f1[a] != f1[b]) & (lpc[a] != lpc[b]); out = []
        for lab in (full, stem):
            la, lb = lab[a], lab[b]; ne = la != lb; key = np.minimum(la, lb) * T + np.maximum(la, lb)
            for mask in (allp & ne, unr & ne):
                kp = np.unique(key[mask] * NP + PP[mask]); out.append(np.unique(kp // NP, return_counts=True))
        return out
    rng = np.random.default_rng(seed)
    def draw():
        order2 = np.lexsort((rng.random(len(tok)), strat)); t2 = np.empty_like(tok); t2[order1] = tok[order2]; return t2
    bank = [counts(draw()) for _ in range(nE)]; KE = []
    for c in range(4):
        K, inv = np.unique(np.concatenate([b[c][0] for b in bank]), return_inverse=True); E = np.zeros(len(K)); np.add.at(E, inv, np.concatenate([b[c][1] for b in bank])); E /= nE
        KE.append((K, E, float((E * E / (E + 0.5)).sum())))
    def stats(t):
        out = []
        for c, (k, m) in enumerate(counts(t)):
            K, E, SE = KE[c]; Q = float((m * (m - 1) / 2).sum())
            if len(K) == 0: out += [Q, 0.0]; continue
            j = np.searchsorted(K, k); j[j >= len(K)] = 0; e = np.where(K[j] == k, E[j], 0.0)
            out += [Q, SE + float(((m - e) ** 2 / (e + 0.5) - e * e / (e + 0.5)).sum())]
        return out
    real = np.array(stats(tok)); nulls = np.array([stats(draw()) for _ in range(ndraw)])
    mean, sd = nulls.mean(0), nulls.std(0, ddof=1); sds = np.where(sd > 0, sd, np.inf); z = (real - mean) / sds; zn = (nulls - mean) / sds
    res = dict(tokens=len(tok), types=T, pages=NP, lines=len(lens), pairs=int(len(PI)), movable=round(movable, 3), ndraw=ndraw, nE=nE,
               real=np.round(real, 3).tolist(), mean=np.round(mean, 3).tolist(), sd=np.round(sd, 3).tolist(), z=np.round(z, 2).tolist(),
               p_each=np.round((1 + (nulls >= real).sum(0)) / (ndraw + 1), 4).tolist())
    for fam, sel in (('all', lambda s: True), ('allpairs', lambda s: s[1] == 'all pairs'), ('unrelated', lambda s: s[1] == 'unrelated pairs')):
        idx = [i for i, s in enumerate(STATS) if sel(s)]; mr = float(z[idx].max())
        res['fw_p_' + fam] = (1 + int((zn[:, idx].max(1) >= mr).sum())) / (ndraw + 1); res['best_' + fam] = list(STATS[idx[int(np.argmax(z[idx]))]]); res['maxz_' + fam] = round(mr, 2)
    return res
def recut(pages, vords):
    out, i = [], 0
    for p in pages:
        page = []
        for ln in p: page.append(vords[i:i + len(ln)]); i += len(ln)
        out.append(page)
    return out
def rotate_endings(pages, forms, rng):
    """Decorated record code: each item = stem + one of three rotating one-glyph endings (no padding, no linking)."""
    flat = [u for p in pages for ln in p for u in ln]; return recut(pages, L.two_layer(flat, forms, rng, p_null=0.0, link=False))
def dev_texts():
    forms = L.chain_forms(12000, 20263501); rng = random.Random(20263502); reg = S.register_lines(); A = S.paginate(reg[:len(reg) // 2])
    voc = S.ts_types('work/timm_herbal/herbal_selfcite_seed1.txt'); T = []
    regA, regAg = S.code_pages(A, forms), S.rank_pages(A, voc, forms)
    T.append(('REG', 'register A, arbitrary code', regA)); T.append(('REG', 'register A, graded code', regAg)); T.append(('REG', 'register A, stems with rotating endings', rotate_endings(A, forms, rng)))
    rem = {}
    for nm, order, per in (('remedies 1 per line, text order', 'text', 1), ('remedies 1 per line, order-free', 'free', 1), ('remedies 2 per line, order-free', 'free', 2), ('remedies 3 per line, order-free', 'free', 3)):
        rem[nm] = S.rank_pages(S.remedy_pages(order, per, rng), voc, forms); T.append(('REM', nm + ', graded code', rem[nm]))
    tm = L.template(); NT = sum(map(sum, tm)); gart = pickle.load(open('work/german_tokens.pkl', 'rb'))['gart']
    T.append(('MID', 'Gart prose on the herbal A template', L.layout(L.code(gart[50000:50000 + NT], forms), tm)))
    T.append(('NEG', 'register A graded, shuffled in page', S.shuffle_pages(regAg, rng))); T.append(('NEG', 'register A arbitrary, shuffled in page', S.shuffle_pages(regA, rng)))
    T.append(('NEG', 'remedies 1 per line graded, shuffled in page', S.shuffle_pages(rem['remedies 1 per line, order-free'], rng)))
    T.append(('NEG', 'remedies 3 per line graded, shuffled in page', S.shuffle_pages(rem['remedies 3 per line, order-free'], rng)))
    gen = {}
    for k in (1, 2, 3, 4, 5):
        gen[k], bad = L.ts_pages(f'work/timm_herbal/herbal_selfcite_seed{k}.txt', True); T.append(('GEN', f'generator herbal-tuned s{k}', gen[k]))
    for k in (2, 3):
        p, bad = L.ts_pages(f'ext2/voynich-units/data/controls/selfcitation/selfcite_seed{k}.txt', False)
        for bi, blk in enumerate(L.blocks(p, NT)[:5]): T.append(('GEN', f'generator whole-MS s{k} block {bi + 1}', blk))
    T.append(('NEG', 'ending-coherent lines (generator s1)', S.coherent(gen[1], rng)))
    return T
def heldout_texts():
    forms = L.chain_forms(12000, 20263511); rng = random.Random(20263512); reg = S.register_lines(); B = S.paginate(reg[len(reg) // 2:])
    voc = S.ts_types('work/timm_herbal/herbal_selfcite_seed7.txt'); T = []
    regB, regBg = S.code_pages(B, forms), S.rank_pages(B, voc, forms)
    T.append(('REG', 'held-out register B, arbitrary code', regB)); T.append(('REG', 'held-out register B, graded code', regBg)); T.append(('REG', 'held-out register B, stems with rotating endings', rotate_endings(B, forms, rng)))
    pa, paf = S.rank_pages(S.pa_pages('field', rng), voc, forms), S.rank_pages(S.pa_pages('free', rng), voc, forms)
    T.append(('REM', 'held-out Pseudo-Apuleius remedies, field order, graded code', pa)); T.append(('REM', 'held-out Pseudo-Apuleius remedies, order-free, graded code', paf))
    T.append(('NEG', 'held-out register B graded, shuffled in page', S.shuffle_pages(regBg, rng))); T.append(('NEG', 'held-out register B arbitrary, shuffled in page', S.shuffle_pages(regB, rng)))
    T.append(('NEG', 'held-out Pseudo-Apuleius remedies, shuffled in page', S.shuffle_pages(pa, rng)))
    gen = {}
    for k in (6, 7, 8, 9, 10):
        gen[k], bad = L.ts_pages(f'work/timm_herbal/herbal_selfcite_seed{k}.txt', True); T.append(('GEN', f'held-out generator herbal-tuned s{k}', gen[k]))
    T.append(('NEG', 'held-out ending-coherent lines (generator s7)', S.coherent(gen[7], rng)))
    return T
def vms_texts(): return [('VMS', name, L.vms_pages(pred)) for name, pred in L.sections().items()]
def show(cls, name, r):
    i = lambda *s: STATS.index(s); c = lambda *s: f"z{r['z'][i(*s)]:+5.1f}"
    return (f"{cls:4s} {name:60s} tok {r['tokens']:6d} pairs {r['pairs']:6d} mov {r['movable']:.2f} | full: Q {c('full vord', 'all pairs', 'Q')} X2 {c('full vord', 'all pairs', 'X2')} "
            f"unrel Q {c('full vord', 'unrelated pairs', 'Q')} X2 {c('full vord', 'unrelated pairs', 'X2')} | stem: Q {c('stem', 'all pairs', 'Q')} X2 {c('stem', 'all pairs', 'X2')} "
            f"unrel Q {c('stem', 'unrelated pairs', 'Q')} X2 {c('stem', 'unrelated pairs', 'X2')} | max z{r['maxz_all']:+5.1f} fw p {r['fw_p_all']:.4f} | unrelated family z{r['maxz_unrelated']:+5.1f} p {r['fw_p_unrelated']:.4f}")
if __name__ == '__main__':
    texts = dict(dev=dev_texts, heldout=heldout_texts, vms=vms_texts)[MODE](); done = set()
    if os.path.exists(OUT): done = {json.loads(l)['name'] for l in open(OUT)}
    with open(OUT, 'a') as fh:
        for k, (cls, name, pages) in enumerate(texts):
            if name in done: continue
            r = measure(pages, seed=20263600 + k); r.update(cls=cls, name=name, mode=MODE, stats=[list(s) for s in STATS])
            fh.write(json.dumps(r) + '\n'); fh.flush(); print(show(cls, name, r), flush=True)
