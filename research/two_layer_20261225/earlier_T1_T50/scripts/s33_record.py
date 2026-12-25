"""T4 RECORD test: are lines records?  Do particular vords share a line again on OTHER pages, beyond what the page's vocabulary,
the place in the line, the first glyph unit and the ending piece give?

Statistic R(reduction) = sum over unordered pairs of reduced vords that share a line (raw vords at least two edits apart) of
(number of pages on which the pair shares a line - 1).   Ru = the same over pairs that also differ in first glyph unit and in
last crib piece ("unrelated in form").   18 statistics (9 reductions x R, Ru); family-wise p from the same draws.
Null 'piece': shuffle vords within the page among positions with the same place in the line, first glyph unit and last crib piece.
Null 'edge' : the T2 null (first and last glyph unit), run as a second look.

Usage: python3 -I s33_record.py dev|heldout|vms OUTJSONL [NDRAW]      Registered in out/RESULTS_running.md before running."""
import sys, os, re, json, csv, random, pickle, collections, importlib.util
import numpy as np
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
MODE, OUT = sys.argv[1], sys.argv[2]; NDRAW = int(sys.argv[3]) if len(sys.argv) > 3 else 400
sys.argv = [sys.argv[0], 'none', '/dev/null', '400']
spec = importlib.util.spec_from_file_location('L', 'scripts/s26_order_ladder.py'); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
g, seg_crib = L.g, L.seg_crib
sys.path.insert(0, 'scripts'); import german_norm as gn
STATS = [(r, k) for r in L.RED for k in ('R', 'Ru')]

# ---------------------------------------------------------------- the measurement
def measure(pages, null='piece', ndraw=NDRAW, seed=0):
    toks, pg, pos, lens = [], [], [], []
    for pi, p in enumerate(pages):
        for Ln in p:
            n = len(Ln); lens.append(n)
            for j, w in enumerate(Ln): toks.append(w); pg.append(pi); pos.append(3 if n == 1 else 0 if j == 0 else 1 if j == n - 1 else 2)
    types = sorted(set(toks)); tid = {w: i for i, w in enumerate(types)}; T = len(types)
    tok = np.array([tid[w] for w in toks], dtype=np.int64); pg = np.array(pg, dtype=np.int64); pos = np.array(pos, dtype=np.int64); NP = int(pg.max()) + 1
    ph = np.array([w.startswith('?') for w in types])
    near = process.cdist(types, types, scorer=Levenshtein.distance, score_cutoff=1, dtype=np.uint8, workers=2) <= 1
    def ids(f):
        m = {}; return np.array([m.setdefault(f(w), len(m)) for w in types], dtype=np.int64)
    f1, lpc, lun = ids(L.first_unit), ids(lambda w: seg_crib(w)[-1]), ids(L.last_unit)
    lastkey = lpc if null == 'piece' else lun
    strat = ((pg * 4 + pos) * (int(f1.max()) + 1) + f1[tok]) * (int(lastkey.max()) + 1) + lastkey[tok]
    order1 = np.lexsort((np.arange(len(tok)), strat)); _, cnt = np.unique(strat, return_counts=True); movable = float(cnt[cnt > 1].sum()) / len(tok)
    PI, PJ, s = [], [], 0
    for n in lens:
        if n > 1:
            i, j = np.triu_indices(n, 1); PI.append(i + s); PJ.append(j + s)
        s += n
    PI = np.concatenate(PI) if PI else np.zeros(0, dtype=np.int64); PJ = np.concatenate(PJ) if PJ else np.zeros(0, dtype=np.int64); PP = pg[PI]
    labs = []
    for name, f in L.RED.items():
        m, arr = {}, np.empty(T, dtype=np.int64)
        for i, w in enumerate(types): arr[i] = m.setdefault(f(w) if not w.startswith('?') else w, len(m))
        labs.append((arr, len(m)))
    def stats(t):
        a, b = t[PI], t[PJ]; valid = ~(near[a, b] | ph[a] | ph[b]); unrel = valid & (f1[a] != f1[b]) & (lpc[a] != lpc[b]); out = []
        for arr, M in labs:
            la, lb = arr[a], arr[b]; ne = la != lb; key = np.minimum(la, lb) * M + np.maximum(la, lb)
            for mask in (valid & ne, unrel & ne):
                k = key[mask]
                if len(k) == 0: out.append(0); continue
                kp = np.unique(k * NP + PP[mask]); kk = kp // NP; out.append(int(len(kp) - 1 - (kk[1:] != kk[:-1]).sum()))
        return out
    real = np.array(stats(tok), dtype=float); rng = np.random.default_rng(seed); nulls = np.empty((ndraw, len(real)))
    for d in range(ndraw):
        order2 = np.lexsort((rng.random(len(tok)), strat)); t2 = np.empty_like(tok); t2[order1] = tok[order2]; nulls[d] = stats(t2)
    mean, sd = nulls.mean(0), nulls.std(0, ddof=1); sds = np.where(sd > 0, sd, np.inf); z = (real - mean) / sds; zn = (nulls - mean) / sds
    res = dict(tokens=len(tok), types=T, pages=NP, lines=len(lens), pairs=int(len(PI)), movable=round(movable, 3), ndraw=ndraw, null=null,
               real=real.tolist(), mean=mean.round(3).tolist(), sd=sd.round(3).tolist(), z=np.round(z, 2).tolist())
    for fam, sel in (('all', lambda s: True), ('R', lambda s: s[1] == 'R'), ('Ru', lambda s: s[1] == 'Ru')):
        idx = [i for i, s in enumerate(STATS) if sel(s)]; mr = float(z[idx].max())
        res['fw_p_' + fam] = (1 + int((zn[:, idx].max(1) >= mr).sum())) / (ndraw + 1); res['best_' + fam] = list(STATS[idx[int(np.argmax(z[idx]))]]); res['maxz_' + fam] = round(mr, 2)
    return res

# ---------------------------------------------------------------- record sources and layouts
def register_lines():
    """The printed register of the 1487 Gart, raw OCR lines 35,480-39,700: one reference record per printed line."""
    raw = open('work/gart_ulm_1487_ocr.txt').read().split('\n')[35480:39700]; out = []
    for l in raw:
        if '<<PAGE>>' in l: continue
        ws = [w for w in (gn.norm_de(x) for x in re.split(r'[\s·/.:,;]+', l)) if w]
        if len(ws) >= 2: out.append(ws)
    return out
def paginate(lines, per=13): return [lines[i:i + per] for i in range(0, len(lines), per)]
def runs_of(ent, P104):
    out, run, gap = [], [], 0
    def flush():
        nonlocal run
        seen = []; [seen.append(c) for c in run if c not in seen]
        for i in range(0, len(seen), 4): out.append(seen[i:i + 4])
        run = []
    for w, t in ent:
        if t in P104:
            if run and gap > 2: flush()
            run.append(t); gap = 0
        else: gap += 1
    if run: flush()
    return out
def remedy_pages(order, per_line, rng):
    H = json.load(open('dl_gpt/slots/input/historical.json')); P104 = set(H['p104']); pages = []
    for name in ('verse', 'silvatico', 'dictionary', 'short', 'simon'):
        for ent in H['texts'][name].values():
            rs = runs_of(ent, P104)
            if order == 'free': rs = [rng.sample(r, len(r)) for r in rs]
            lines = [[c for r in rs[i:i + per_line] for c in r] for i in range(0, len(rs), per_line)]
            if lines: pages.append(lines)
    return pages
def pa_pages(order, rng):
    pages = collections.OrderedDict()
    for row in csv.DictReader(open('src/Herbal_bundles.csv', encoding='utf-8-sig')):
        items = [f'{tag}:{x.strip()}' for tag, col in (('t', 'topics'), ('m', 'material'), ('p', 'preparation'), ('a', 'administration_104')) for x in (row[col] or '').split('|') if x.strip()]
        if not items: continue
        if order == 'free': items = rng.sample(items, len(items))
        pages.setdefault(row['chapter'], []).append(items)
    return list(pages.values())
def code_pages(pages, forms):
    book = {}
    return [[[book.setdefault(u, forms[len(book)]) for u in ln] for ln in p] for p in pages]
def rank_pages(pages, vocab_types, extra_forms):
    """Graded code: commonest item -> first (plainest) vord of vocab_types, and so on; items beyond the vocabulary get fresh forms."""
    fr = collections.Counter(u for p in pages for ln in p for u in ln); items = sorted(fr, key=lambda u: -fr[u])
    seen = set(vocab_types); forms = list(vocab_types) + [f for f in extra_forms if f not in seen]; book = dict(zip(items, forms))
    return [[[book[u] for u in ln] for ln in p] for p in pages]
def shuffle_pages(pages, rng):
    out = []
    for p in pages:
        pool = [w for ln in p for w in ln]; rng.shuffle(pool); page, i = [], 0
        for ln in p: page.append(pool[i:i + len(ln)]); i += len(ln)
        out.append(page)
    return out
def coherent(pages, rng):
    """Built negative: each page's vords dealt into its lines by ending piece (line-level ending coherence, no records)."""
    out = []
    for p in pages:
        pool = sorted((w for ln in p for w in ln), key=lambda w: (seg_crib(w)[-1], rng.random())); page, i = [], 0
        for ln in p:
            seg = pool[i:i + len(ln)]; rng.shuffle(seg); page.append(seg); i += len(ln)
        out.append(page)
    return out
def ts_types(path):
    c = collections.Counter(w for l in open(path) for w in l.split() if w.isalpha()); return [w for w, _ in c.most_common()]

def dev_texts():
    forms = L.chain_forms(12000, 20263301); rng = random.Random(20263302); reg = register_lines(); A = reg[:len(reg) // 2]; T = []
    print('register lines', len(reg), 'tokens', sum(map(len, reg)), 'types', len({w for l in reg for w in l}), '| half A lines', len(A), 'tokens', sum(map(len, A)), flush=True)
    regA = code_pages(paginate(A), forms); voc = ts_types('work/timm_herbal/herbal_selfcite_seed1.txt')
    T.append(('POS', 'register A, own lines', regA))
    T.append(('POS', 'register A, own lines, rank-graded code', rank_pages(paginate(A), voc, forms)))
    r1 = code_pages(remedy_pages('text', 1, rng), forms); r1f = code_pages(remedy_pages('free', 1, rng), forms); r3f = code_pages(remedy_pages('free', 3, rng), forms)
    T.append(('POS', 'remedy records, one per line, text order', r1)); T.append(('POS', 'remedy records, one per line, order-free', r1f)); T.append(('POS', 'remedy records, three per line, order-free', r3f))
    tm = L.template(); NT = sum(map(sum, tm)); gart = pickle.load(open('work/german_tokens.pkl', 'rb'))['gart']
    T.append(('MID', 'Gart prose on the herbal A template', L.layout(L.code(gart[50000:50000 + NT], forms), tm)))
    T.append(('NEG', 'register A, shuffled in page', shuffle_pages(regA, rng)))
    T.append(('NEG', 'remedy records one per line, shuffled in page', shuffle_pages(r1, rng)))
    T.append(('NEG', 'remedy records three per line, shuffled in page', shuffle_pages(r3f, rng)))
    gen = {}
    for k in (1, 2, 3, 4):
        gen[k], bad = L.ts_pages(f'work/timm_herbal/herbal_selfcite_seed{k}.txt', True); T.append(('NEG', f'generator herbal-tuned s{k}', gen[k]))
    for k in (2, 3):
        p, bad = L.ts_pages(f'ext2/voynich-units/data/controls/selfcitation/selfcite_seed{k}.txt', False)
        for bi, blk in enumerate(L.blocks(p, NT)[:3]): T.append(('NEG', f'generator whole-MS s{k} block {bi + 1}', blk))
    T.append(('NEG', 'ending-coherent lines (generator s1)', coherent(gen[1], rng)))
    return T, {'register A, own lines', 'remedy records, one per line, order-free', 'generator herbal-tuned s1', 'generator herbal-tuned s2', 'ending-coherent lines (generator s1)'}

def heldout_texts():
    forms = L.chain_forms(12000, 20263311); rng = random.Random(20263312); reg = register_lines(); B = reg[len(reg) // 2:]; T = []
    regB = code_pages(paginate(B), forms); pa = code_pages(pa_pages('field', rng), forms); paf = code_pages(pa_pages('free', rng), forms)
    T.append(('POS', 'held-out register B, own lines', regB)); T.append(('POS', 'held-out Pseudo-Apuleius remedies, field order', pa)); T.append(('POS', 'held-out Pseudo-Apuleius remedies, order-free', paf))
    T.append(('NEG', 'held-out register B, shuffled in page', shuffle_pages(regB, rng))); T.append(('NEG', 'held-out Pseudo-Apuleius remedies, shuffled in page', shuffle_pages(pa, rng)))
    gen = {}
    for k in (6, 7, 8, 9, 10):
        gen[k], bad = L.ts_pages(f'work/timm_herbal/herbal_selfcite_seed{k}.txt', True); T.append(('NEG', f'held-out generator herbal-tuned s{k}', gen[k]))
    T.append(('NEG', 'held-out ending-coherent lines (generator s7)', coherent(gen[7], rng)))
    return T, {'held-out ending-coherent lines (generator s7)'}

def vms_texts():
    return [('VMS', name, L.vms_pages(pred)) for name, pred in L.sections().items()], set(L.sections())

def show(cls, name, r):
    i = lambda red, k: STATS.index((red, k)); lift = lambda j: r['real'][j] / r['mean'][j] if r['mean'][j] else float('nan')
    c = lambda red, k: f"{int(r['real'][i(red, k)])}/{r['mean'][i(red, k)]:.0f} z{r['z'][i(red, k)]:+.1f} lift {lift(i(red, k)):.2f}"
    jb = i(*r['best_all'])
    return (f"{cls:4s} {name:58s} [{r['null']:5s}] tok {r['tokens']:6d} pairs {r['pairs']:6d} mov {r['movable']:.2f} | full R {c('full vord', 'R'):>26s} | full Ru {c('full vord', 'Ru'):>24s} "
            f"| best {r['best_all'][0]} {r['best_all'][1]} z{r['maxz_all']:+.1f} lift {lift(jb):.2f} fw p {r['fw_p_all']:.4f} | Ru family z{r['maxz_Ru']:+.1f} p {r['fw_p_Ru']:.4f}")

if __name__ == '__main__':
    texts, also_edge = dict(dev=dev_texts, heldout=heldout_texts, vms=vms_texts)[MODE]()
    done = set()
    if os.path.exists(OUT): done = {(json.loads(l)['name'], json.loads(l)['null']) for l in open(OUT)}
    with open(OUT, 'a') as fh:
        for k, (cls, name, pages) in enumerate(texts):
            for null in (['piece', 'edge'] if name in also_edge else ['piece']):
                if (name, null) in done: continue
                r = measure(pages, null=null, seed=20263400 + k); r.update(cls=cls, name=name, mode=MODE, stats=[list(s) for s in STATS])
                fh.write(json.dumps(r) + '\n'); fh.flush(); print(show(cls, name, r), flush=True)
