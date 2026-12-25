"""T2 ORDER LADDER: do the same vord sequences come back on other pages, beyond what page vocabulary, line edges and
boundary glyph linking give?  A keyless plaintext-order detector, calibrated on known-answer texts.

Statistic S(n, reduction) = number of distinct sequences of n reduced vords (inside a line; neighbouring raw vords at least two
edits apart) that occur on at least two different pages.  F = the same, but the pages must be at least 3 apart.
Null = shuffle vords within a page among positions with the same place in the line (first / last / inside / alone), the same first
glyph unit and the same last glyph unit.  Family-wise p over all reductions and n from the same draws.

Usage: python3 -I s26_order_ladder.py dev|heldout|vms|power OUTJSONL [NDRAW]
Registered in out/RESULTS_running.md before running. Resumable (jsonl)."""
import sys, os, re, json, random, pickle, collections, importlib.util
import numpy as np
from rapidfuzz.distance import Levenshtein
MODE, OUT = sys.argv[1], sys.argv[2]; NDRAW = int(sys.argv[3]) if len(sys.argv) > 3 else 400
sys.argv = [sys.argv[0], 'vms', '/dev/null']
spec = importlib.util.spec_from_file_location('g', 'scripts/s18_grammar_surrogates.py'); g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
seg_crib = g.seg_crib

# ---------------------------------------------------------------- reductions (all naive; rule 19)
BENCH = ('cth', 'ckh', 'cph', 'cfh', 'ch', 'sh')
def first_unit(w):
    for u in BENCH:
        if w.startswith(u): return u
    return w[0]
def last_unit(w):
    for u in ('ch', 'sh'):
        if w.endswith(u): return u
    return w[-1]
_TR = str.maketrans('tfrm', 'kpln')
def eq(w): return re.sub('i+', 'i', re.sub('e+', 'e', w.replace('sh', 'ch').translate(_TR)))
RED = collections.OrderedDict([
    ('full vord', lambda w: w),
    ('drop last glyph', lambda w: w[:-1] if len(w) > 1 else w),
    ('drop last two', lambda w: w[:-2] if len(w) > 2 else w[:1]),
    ('drop first glyph', lambda w: w[1:] if len(w) > 1 else w),
    ('drop first and last', lambda w: w[1:-1] if len(w) > 2 else w),
    ('drop last piece', lambda w: ''.join(seg_crib(w)[:-1]) or w),
    ('drop first piece', lambda w: ''.join(seg_crib(w)[1:]) or w),
    ('merge look-alikes', eq),
    ('merge + drop last', lambda w: eq(w)[:-1] if len(eq(w)) > 1 else eq(w)),
])
STATS = [(r, n, k) for r in RED for n in (2, 3) for k in ('S', 'F')]
FAR = 3

# ---------------------------------------------------------------- the measurement
def measure(pages, ndraw=NDRAW, seed=0):
    toks, pg, ln, pos = [], [], [], []; lid = 0
    for pi, p in enumerate(pages):
        for L in p:
            n = len(L)
            for j, w in enumerate(L):
                toks.append(w); pg.append(pi); ln.append(lid); pos.append(3 if n == 1 else 0 if j == 0 else 1 if j == n - 1 else 2)
            lid += 1
    types = sorted(set(toks)); tid = {w: i for i, w in enumerate(types)}; T = len(types)
    tok = np.array([tid[w] for w in toks], dtype=np.int64); pg = np.array(pg, dtype=np.int64); ln = np.array(ln); pos = np.array(pos, dtype=np.int64)
    NP = int(pg.max()) + 1
    fu = {u: i for i, u in enumerate(sorted({first_unit(w) for w in types}))}; lu = {u: i for i, u in enumerate(sorted({last_unit(w) for w in types}))}
    f_of = np.array([fu[first_unit(w)] for w in types], dtype=np.int64); l_of = np.array([lu[last_unit(w)] for w in types], dtype=np.int64)
    strat = ((pg * 4 + pos) * len(fu) + f_of[tok]) * len(lu) + l_of[tok]
    order1 = np.lexsort((np.arange(len(tok)), strat))
    _, cnt = np.unique(strat, return_counts=True); movable = float(cnt[cnt > 1].sum()) / len(tok)
    labs = []
    for name, f in RED.items():
        m, arr = {}, np.empty(T, dtype=np.int64)
        for i, w in enumerate(types): arr[i] = m.setdefault(f(w) if not w.startswith('?') else w, len(m))
        labs.append((arr, len(m)))
    same2 = ln[:-1] == ln[1:]; same3 = same2[:-1] & same2[1:]; memo = {}
    def dissim(t):
        code = t[:-1] * T + t[1:]; u, inv = np.unique(code, return_inverse=True); res = np.empty(len(u), dtype=bool)
        for k, cd in enumerate(u.tolist()):
            v = memo.get(cd)
            if v is None:
                a, b = divmod(cd, T); v = Levenshtein.distance(types[a], types[b], score_cutoff=1) > 1; memo[cd] = v
            res[k] = v
        return res[inv]
    def stats(t):
        d = dissim(t); ok2 = same2 & d; ok3 = same3 & d[:-1] & d[1:]; out = []
        p2, p3 = pg[:-1][ok2], pg[:-2][ok3]
        for arr, M in labs:
            lab = arr[t]
            for k, p in (((lab[:-1] * M + lab[1:])[ok2], p2), (((lab[:-2] * M + lab[1:-1]) * M + lab[2:])[ok3], p3)):
                if len(k) == 0: out += [0, 0]; continue
                kp = np.unique(k * NP + p); kk, pp = kp // NP, kp % NP
                b = np.flatnonzero(np.r_[True, kk[1:] != kk[:-1]]); e = np.r_[b[1:], len(kk)]
                out += [int(((e - b) >= 2).sum()), int(((pp[e - 1] - pp[b]) >= FAR).sum())]
        return out
    real = np.array(stats(tok), dtype=float); rng = np.random.default_rng(seed); null = np.empty((ndraw, len(real)))
    for dI in range(ndraw):
        order2 = np.lexsort((rng.random(len(tok)), strat)); t2 = np.empty_like(tok); t2[order1] = tok[order2]; null[dI] = stats(t2)
    mean, sd = null.mean(0), null.std(0, ddof=1); sds = np.where(sd > 0, sd, np.inf)
    z = (real - mean) / sds; zn = (null - mean) / sds
    res = dict(tokens=len(tok), types=T, pages=NP, lines=int(lid), movable=round(movable, 3), ndraw=ndraw,
               real=real.tolist(), mean=mean.round(3).tolist(), sd=sd.round(3).tolist(), z=np.round(z, 2).tolist())
    fams = {'S': lambda st: st[2] == 'S', 'F': lambda st: st[2] == 'F', 'S2': lambda st: st[2] == 'S' and st[1] == 2, 'S3': lambda st: st[2] == 'S' and st[1] == 3,
            'F2': lambda st: st[2] == 'F' and st[1] == 2, 'F3': lambda st: st[2] == 'F' and st[1] == 3}
    for kind, sel in fams.items():
        idx = [i for i, st in enumerate(STATS) if sel(st)]
        mr = float(z[idx].max()); mx = zn[:, idx].max(1)
        res['fw_p_' + kind] = (1 + int((mx >= mr).sum())) / (ndraw + 1); res['best_' + kind] = STATS[idx[int(np.argmax(z[idx]))]][:2]; res['maxz_' + kind] = round(mr, 2)
    return res

# ---------------------------------------------------------------- layouts and sources
D = None
def slim():
    global D
    if D is None: D = json.load(open('ext/Voynichdecomp/voynich_transcriptions_slim.json'))
    return D
def vms_pages(pred, gaps=True):
    """Pages -> lines -> vords from slim ZLZB. Where the aligned field marks a dropped word ('*'), a unique placeholder keeps
    the two neighbours from being counted as adjacent."""
    out, k = [], 0
    for f, Ls in slim()['pages'].items():
        if not pred(f): continue
        page = []
        for r in Ls.values():
            t = (r.get('t') or {}).get('ZLZB')
            if not t: continue
            a = (r.get('s') or {}).get('ZLZB') if gaps else None
            line = []
            for w in re.split(r'[ .]+', a or t):
                if not w: continue
                if re.fullmatch(r'[a-z]+', w): line.append(w)
                else: k += 1; line.append(f'?{k}?')
            if line: page.append(line)
        if page: out.append(page)
    return out
def sections():
    sm = json.load(open('work/vms_folio_section.json')); lang = json.load(open('work/zl3b_folio_lang.json'))
    fnum = lambda f: int(re.match(r'f(\d+)', f).group(1)); byn = {}
    for f, sec in sm.items(): byn.setdefault(fnum(f), sec)
    herb = lambda f: (1 <= fnum(f) <= 57 and f != 'f57v') or fnum(f) in (65, 66); sec = lambda f: sm.get(f) or byn.get(fnum(f)); L = lambda f: lang.get(f, ['?'])[0]
    return collections.OrderedDict([('herbal A', lambda f: herb(f) and L(f) == 'A'), ('herbal B', lambda f: herb(f) and L(f) == 'B'),
                                    ('pharma', lambda f: sec(f) == 'Pharmaceutical'), ('bathing', lambda f: sec(f) == 'Balneological'), ('stars', lambda f: sec(f) == 'Stars')])
def template():
    """Herbal A page and line lengths (token counts only; no vord identities leave this function)."""
    return [[sum(1 for w in L if not w.startswith('?')) for L in p] for p in vms_pages(sections()['herbal A'], gaps=False)]
def layout(units, tmpl):
    out, i = [], 0
    for p in tmpl:
        page = []
        for n in p:
            if n and i + n <= len(units): page.append(units[i:i + n]); i += n
        if page: out.append(page)
    return out
def shuffle_in_page(units, tmpl, rng):
    out, i = [], 0
    for p in tmpl:
        n = sum(p); blk = units[i:i + n]; rng.shuffle(blk); out += blk; i += n
    return out + units[i:]
def ts_pages(path, herbal_only):
    """Timm-Schinner stream lines -> pages, using the template rows the Rozanova-Temerev port generated them from."""
    sys.path.insert(0, 'ext2/voynich-units/analysis'); import reproduce_selfcitation_control as R
    from pathlib import Path
    b = Path('ext2/voynich-units/voynich_decipherment_repro_bundle'); pk = R.load_package(b); plant_crib = pk[1]
    rows = R.voynich_template(b, plant_crib.LOCUS_RE, plant_crib.clean_tokens)
    if herbal_only:
        def herbal(page):
            m = re.match(r'f(\d+)([rv])', page)
            return bool(m) and ((1 <= int(m.group(1)) <= 57 and page != 'f57v') or int(m.group(1)) in (65, 66))
        rows = [r for r in rows if herbal(r[0])]
    lines = [l.split() for l in open(path) if l.split()]
    rows = R.extend_template(rows, sum(map(len, lines)) + 500)
    pages, cur, last, bad = [], [], None, 0
    for L, r in zip(lines, rows):
        if len(L) != r[1]: bad += 1
        if r[0] != last and cur: pages.append(cur); cur = []
        cur.append(L); last = r[0]
    if cur: pages.append(cur)
    return pages, bad

# ---------------------------------------------------------------- known-answer cipher designs
def chain_forms(need, seed):
    src = [w for l in open('ext2/voynich-units/data/controls/selfcitation/selfcite_seed1.txt') for w in l.split() if w.isalpha()]
    model = g.fit(src, list, 2); rng = np.random.default_rng(seed); forms, seen = [], set()
    while len(forms) < need:
        for w in g.gen(model, 2, 20000, rng):
            if len(w) >= 2 and w not in seen: seen.add(w); forms.append(w)
    return forms[:need]
def code(units, forms):
    book = {}
    return [book.setdefault(u, forms[len(book)]) for u in units]
E1 = list('ynlrsmod'); E2 = ['dy', 'ey', 'in', 'ar', 'ol', 'al', 'or', 'am', 'os', 'ky']
def two_layer(units, forms, rng, endings=E1, nalt=3, p_null=0.12, link=True):
    stem, alts = {}, {}
    for u in units:
        if u not in stem: stem[u] = forms[len(stem)]; alts[u] = rng.sample(endings, nalt)
    out, recent = [], collections.deque(maxlen=5)
    for i, u in enumerate(units):
        opts = alts[u]; nxt = stem[units[i + 1]] if i + 1 < len(units) else ''
        yopt = [e for e in opts if e.endswith('y')]
        if link and nxt.startswith('q') and yopt and rng.random() < 0.8: e = yopt[0]
        else: e = rng.choice([x for x in opts if x not in recent] or opts)
        recent.append(e); out.append(stem[u] + e)
        if rng.random() < p_null:
            s = rng.choice(out[-6:]); k = rng.randrange(len(s)); out.append(s[:k] + rng.choice('aoeydklrchtsiqn') + s[k + 1:])
    return out
VOW = set('aeiouyäöüáéíóúàèìòùâêîôû')
def syllables(w):
    runs, i, n = [], 0, len(w)
    while i < n:
        if w[i] in VOW:
            j = i
            while j < n and w[j] in VOW: j += 1
            runs.append((i, j)); i = j
        else: i += 1
    if len(runs) <= 1: return [w]
    cuts = []
    for (a, b), (c, d) in zip(runs, runs[1:]):
        cons = w[b:c]
        if len(cons) <= 1: cuts.append(b); continue
        for u in ('sch', 'ch', 'ck', 'tz', 'pf', 'ph', 'th', 'qu'):
            if cons.endswith(u): cuts.append(c - len(u)); break
        else: cuts.append(c - 1)
    out, last = [], 0
    for c in cuts: out.append(w[last:c]); last = c
    out.append(w[last:])
    return [x for x in out if x]
def records(order):
    H = json.load(open('dl_gpt/slots/input/historical.json')); P104 = set(H['p104']); ROLE = {'med': 0, 'part': 1, 'prep': 2, 'admin': 3}; out = []
    for name in ('verse', 'silvatico', 'dictionary', 'short', 'simon'):
        for ent in H['texts'][name].values():
            run, gap = [], 0
            def flush():
                nonlocal run
                seen = []; [seen.append(c) for c in run if c not in seen]
                for i in range(0, len(seen), 4):
                    b = seen[i:i + 4]
                    out.extend(sorted(b, key=lambda c: ROLE[c.split('/')[0]]) if order == 'role' else b)
                run = []
            for w, t in ent:
                if t in P104:
                    if run and gap > 2: flush()
                    run.append(t); gap = 0
                else: gap += 1
            if run: flush()
    return out

def dev_texts():
    tm = template(); NT = sum(map(sum, tm)); forms = chain_forms(12000, 20261601); rng = random.Random(20261602)
    gart = pickle.load(open('work/german_tokens.pkl', 'rb'))['gart']; macer = pickle.load(open('work/latin_expanded.pkl', 'rb'))
    G = [gart[o:o + NT] for o in (0, 50000, 100000)]; M = [macer[o:o + NT] for o in (0, 15000)]
    sy = lambda toks: [s for w in toks for s in syllables(w)]
    Gs = [sy(gart[o:o + NT])[:NT] for o in (0, 50000)]
    T = []
    for i, c in enumerate(G): T.append(('POS', f'word code Gart #{i + 1}', layout(code(c, forms), tm)))
    for i, c in enumerate(M): T.append(('POS', f'word code Macer #{i + 1}', layout(code(c, forms), tm)))
    for i, c in enumerate(G): T.append(('POS', f'two-layer word Gart #{i + 1}', layout(two_layer(c, forms, rng), tm)))
    T.append(('POS', 'two-layer word Macer #1', layout(two_layer(M[0], forms, rng), tm)))
    for i, c in enumerate(Gs): T.append(('POS', f'syllable code Gart #{i + 1}', layout(code(c, forms), tm)))
    for i, c in enumerate(Gs): T.append(('POS', f'two-layer syllable Gart #{i + 1}', layout(two_layer(c, forms, rng), tm)))
    for o in ('text', 'role'):
        r = records(o); T.append(('MID', f'keyword records, {o} order', layout(code(r[:NT], forms), tm)))
    T.append(('NEG', 'word code Gart #1, shuffled in page', layout(code(shuffle_in_page(G[0][:], tm, rng), forms), tm)))
    gl = G[0][:]; rng.shuffle(gl); T.append(('NEG', 'two-layer word Gart #1, shuffled globally', layout(two_layer(gl, forms, rng), tm)))
    T.append(('NEG', 'two-layer word Gart #2, shuffled in page', layout(two_layer(shuffle_in_page(G[1][:], tm, rng), forms, rng), tm)))
    T.append(('NEG', 'syllable code Gart #1, shuffled in page', layout(code(shuffle_in_page(Gs[0][:], tm, rng), forms), tm)))
    T.append(('NEG', 'keyword records, shuffled in page', layout(code(shuffle_in_page(records('text')[:NT], tm, rng), forms), tm)))
    for k in (1, 2, 3, 4):
        p, bad = ts_pages(f'work/timm_herbal/herbal_selfcite_seed{k}.txt', True); T.append(('NEG', f'generator herbal-tuned s{k}', p))
    for k in (2, 3):
        p, bad = ts_pages(f'ext2/voynich-units/data/controls/selfcitation/selfcite_seed{k}.txt', False); T.append(('NEG', f'generator whole-MS s{k}', p))
        for bi, blk in enumerate(blocks(p, NT)[:5]): T.append(('NEG', f'generator whole-MS s{k} block {bi + 1}', blk))   # variant V2: size-matched blocks
    return T
def blocks(pages, nt):
    out, cur, n = [], [], 0
    for p in pages:
        cur.append(p); n += sum(map(len, p))
        if n >= nt: out.append(cur); cur, n = [], 0
    return out

def heldout_texts():
    tm = template(); NT = sum(map(sum, tm)); forms = chain_forms(12000, 20261611); rng = random.Random(20261612)
    en = pickle.load(open('work/german_tokens.pkl', 'rb'))['enikel']; T = []
    kw = dict(endings=E2, nalt=4, p_null=0.15)
    for i, o in enumerate((0, 8000)):
        c = en[o:o + NT]
        T.append(('POS', f'held-out two-layer Enikel #{i + 1}', layout(two_layer(c, forms, rng, **kw), tm)))
        T.append(('NEG', f'held-out two-layer Enikel #{i + 1}, shuffled in page', layout(two_layer(shuffle_in_page(c[:], tm, rng), forms, rng, **kw), tm)))
    Dn = 'ext2/voynich-units/data/controls/naibbe/'
    for nm, fn in (('nathist', 'greshko_nathist_output_ciphertext.txt'), ('caesar', 'naibbe_caesar_ciphertext_lines.txt')):
        w = [x for l in open(Dn + fn) for x in l.split() if x.isalpha()]
        T.append(('POS?', f'held-out Naibbe {nm}', layout(w[:NT], tm)))
    for k in (6, 7, 8, 9, 10):
        p, bad = ts_pages(f'work/timm_herbal/herbal_selfcite_seed{k}.txt', True); T.append(('NEG', f'held-out generator herbal-tuned s{k}', p))
    return T

def vms_texts():
    return [('VMS', name, vms_pages(pred)) for name, pred in sections().items()]

def show(cls, name, r):
    i = lambda red, n, k: STATS.index((red, n, k))
    def cell(red, n, k='S'):
        j = i(red, n, k); return f"{int(r['real'][j])}/{r['mean'][j]:.0f} z{r['z'][j]:+.1f}"
    j2 = i(r['best_S2'][0], 2, 'S'); lift = lambda j: r['real'][j] / r['mean'][j] if r['mean'][j] else float('nan')
    return (f"{cls:5s} {name:44s} tok {r['tokens']:6d} mov {r['movable']:.2f} | full n2 {cell('full vord', 2):>18s} lift {lift(i('full vord', 2, 'S')):.2f} | n2 family: best {r['best_S2'][0]:20s} "
            f"{cell(r['best_S2'][0], 2):>18s} lift {lift(j2):.2f} fw p {r['fw_p_S2']:.4f} | full n3 {cell('full vord', 3):>15s} n3 family z{r['maxz_S3']:+.1f} fw p {r['fw_p_S3']:.4f}")

if __name__ == '__main__':
    texts = dict(dev=dev_texts, heldout=heldout_texts, vms=vms_texts)[MODE]() if MODE != 'power' else []
    done = set()
    if os.path.exists(OUT): done = {json.loads(l)['name'] for l in open(OUT)}
    with open(OUT, 'a') as fh:
        for k, (cls, name, pages) in enumerate(texts):
            if name in done: continue
            r = measure(pages, seed=20261700 + k); r.update(cls=cls, name=name, mode=MODE, stats=[list(s) for s in STATS])
            fh.write(json.dumps(r) + '\n'); fh.flush(); print(show(cls, name, r), flush=True)
