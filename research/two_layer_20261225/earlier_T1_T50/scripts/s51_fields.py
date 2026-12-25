"""T6 FIELDS: find the pieces by free combination.  Model: a vord is K consecutive fields; each field's filler (a string of glyph
units, possibly empty) is drawn independently from that field's own list.  Fitted by EM with a small count discount (sparse lists).
Read-outs on held-out text: bits per vord for K = 1..4 and for a glyph-unit trigram; GLUE = extra bits per vord, on vords seen in
training, for the K-field description over the whole-item description; share of unseen vords the fitted pieces can build; on known
answers, precision and recall of the fitted cuts.   Usage: python3 -I s51_fields.py dev|heldout|vms OUTJSONL"""
import sys, re, csv, json, math, random, itertools, collections, pickle, importlib.util
MODE, OUT = sys.argv[1], sys.argv[2]; DISC = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5; LMAX = int(sys.argv[4]) if len(sys.argv) > 4 else 3   # a piece is at most LMAX glyph units (K = 1, the whole item, is exempt)
sys.argv = [sys.argv[0], 'none', '/dev/null', '400']
spec = importlib.util.spec_from_file_location('L', 'scripts/s26_order_ladder.py'); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
UNIT = re.compile(r'c[ktpf]h|ch|sh|[a-z]'); U = lambda w: tuple(UNIT.findall(w)); _C = {}
def segs(w, K):
    key = (len(w), K)
    if key not in _C: _C[key] = [b for b in ((0,) + c + (len(w),) for c in itertools.combinations_with_replacement(range(len(w) + 1), K - 1)) if K == 1 or all(b[i + 1] - b[i] <= LMAX for i in range(K))]
    return [tuple(w[b[i]:b[i + 1]] for i in range(K)) for b in _C[key]]
def fit(cnt, K, seed, iters=30, warm=6, disc=DISC):
    rng = random.Random(seed); S = {w: segs(w, K) for w in cnt}; P = [collections.defaultdict(float) for _ in range(K)]
    for w, c in cnt.items():
        ws = [rng.random() + 0.5 for _ in S[w]]; t = sum(ws)
        for s, x in zip(S[w], ws):
            for k in range(K): P[k][s[k]] += c * x / t
    for it in range(iters):
        tot = [sum(p.values()) for p in P]; LP = [{s: math.log(v / tot[k]) for s, v in P[k].items() if v > 0} for k in range(K)]; N = [collections.defaultdict(float) for _ in range(K)]
        for w, c in cnt.items():
            sc = []
            for s in S[w]:
                v = 0.0
                for k in range(K):
                    x = LP[k].get(s[k])
                    if x is None: v = None; break
                    v += x
                sc.append(v)
            m = max((x for x in sc if x is not None), default=None)
            if m is None: continue
            ps = [math.exp(x - m) if x is not None else 0.0 for x in sc]; t = sum(ps)
            for s, x in zip(S[w], ps):
                if x > 1e-9 * t:
                    for k in range(K): N[k][s[k]] += c * x / t
        P = N if it < warm else [collections.defaultdict(float, {s: v - disc for s, v in N[k].items() if v > disc}) for k in range(K)]
    return P
class Scorer:
    def __init__(self, P, cnt):
        self.K = len(P); self.P = P; self.N = [sum(p.values()) for p in P]; self.T = [len(p) for p in P]; uc = collections.Counter()
        for w, c in cnt.items():
            for u in w: uc[u] += c
        n = sum(uc.values()); self.u = {x: (v + 1) / (n + len(uc) + 1) for x, v in uc.items()}; self.u0 = 1 / (n + len(uc) + 1)
    def B(self, s):
        p = 0.5
        for x in s: p *= 0.5 * self.u.get(x, self.u0)
        return p
    def pf(self, k, s): lam = self.T[k] / (self.N[k] + self.T[k]); return (1 - lam) * self.P[k].get(s, 0.0) / self.N[k] + lam * self.B(s)
    def prob(self, w): return sum(math.prod(self.pf(k, s[k]) for k in range(self.K)) for s in segs(w, self.K)) or self.B(w)
    def cuts(self, w):
        segs(w, self.K); cand = _C[(len(w), self.K)]
        if not cand: return frozenset()
        best = max(cand, key=lambda b: math.prod(self.pf(k, w[b[k]:b[k + 1]]) for k in range(self.K)))
        return frozenset(x for x in best[1:-1] if 0 < x < len(w))
    def buildable(self, w): return any(all(s[k] in self.P[k] for k in range(self.K)) for s in segs(w, self.K))
def trigram(cnt):
    c3, c2, c1 = collections.Counter(), collections.Counter(), collections.Counter(); f3, f2 = collections.defaultdict(set), collections.defaultdict(set)
    for w, c in cnt.items():
        s = ('^', '^') + w + ('$',)
        for i in range(2, len(s)): c3[s[i - 2:i + 1]] += c; c2[s[i - 1:i + 1]] += c; c1[s[i]] += c; f3[s[i - 2:i]].add(s[i]); f2[s[i - 1]].add(s[i])
    n3, n2 = collections.Counter(), collections.Counter()
    for (a, b, x), c in c3.items(): n3[(a, b)] += c
    for (b, x), c in c2.items(): n2[b] += c
    N = sum(c1.values()); V = len(c1) + 1
    def lp(w):
        s = ('^', '^') + w + ('$',); t = 0.0
        for i in range(2, len(s)):
            a, b, x = s[i - 2], s[i - 1], s[i]; p1 = (c1[x] + 1) / (N + V); t2 = len(f2[b]); p2 = (c2[(b, x)] + t2 * p1) / (n2[b] + t2) if n2[b] else p1
            t3 = len(f3[(a, b)]); p3 = (c3[(a, b, x)] + t3 * p2) / (n3[(a, b)] + t3) if n3[(a, b)] else p2; t -= math.log2(p3)
        return t
    return lp
def bundle_lang(seed, n, recombine):
    rng = random.Random(seed); rows = [[r['topics'].split('|')[0].strip(), r['material'].strip(), r['preparation'].split('|')[0].strip(), r['administration_104'].split('|')[0].strip()] for r in csv.DictReader(open('src/Herbal_bundles.csv', encoding='utf-8-sig'))]
    order = [0, 1, 2, 3]; rng.shuffle(order); pool = ['q', 'o', 'k', 't', 'p', 'f', 'ch', 'sh', 'e', 'd', 'y', 'a', 'i', 'n', 'l', 'r', 's', 'm', 'ckh', 'cth']; rng.shuffle(pool); sub = [pool[i * 4:i * 4 + 9] or pool[-9:] for i in range(4)]; book = []
    for fi in range(4):
        vals = collections.Counter(r[fi] for r in rows if r[fi]); codes, m = set(), {'': ()}
        for rank, (v, _) in enumerate(vals.most_common()):
            ln = 1 if rank < 4 else 2 if rank < 30 else 3
            while True:
                c = tuple(rng.choice(sub[fi]) for _ in range(ln))
                if c not in codes: codes.add(c); break
            m[v] = c
        book.append(m)
    toks, cuts = [], []
    while len(toks) < n:
        r = list(rng.choice(rows))
        if rng.random() < recombine: fi = rng.randrange(4); r[fi] = rng.choice(rows)[fi]
        parts = [book[fi][r[fi]] for fi in order]; w = tuple(u for p in parts for u in p)
        if not w: continue
        b = list(itertools.accumulate(len(p) for p in parts)); toks.append(w); cuts.append(frozenset(x for x in b[:-1] if 0 < x < len(w)))
    return toks, cuts, [len(set(r[fi] for r in rows if r[fi])) for fi in order]
def split(toks, extra=None, block=40):
    tr, te, ce = [], [], []
    for i, w in enumerate(toks):
        if (i // block) % 2 == 0: tr.append(w)
        else: te.append(w); ce.append(extra[i] if extra else None)
    return tr, te, ce
def run(cls, name, tr, te, truth=None, seed=1, show=False):
    cnt = collections.Counter(tr); tc = collections.Counter(te); n = len(te); lp3 = trigram(cnt); r = dict(cls=cls, name=name, train=len(tr), test=n, types_train=len(cnt), disc=DISC, K={})
    r['trigram_bits'] = round(sum(c * lp3(w) for w, c in tc.items()) / n, 3); seen = [w for w in tc if w in cnt]; ns = sum(tc[w] for w in seen); new = [w for w in tc if w not in cnt]; sc1 = None
    for K in (1, 4):
        P = fit(cnt, K, seed); sc = Scorer(P, cnt); lw = {w: -math.log2(max(sc.prob(w), 1e-300)) for w in tc}
        if K == 1: sc1 = lw
        d = dict(bits=round(sum(tc[w] * lw[w] for w in tc) / n, 3), glue=round(sum(tc[w] * (lw[w] - sc1[w]) for w in seen) / ns, 3), new_buildable=round(sum(sc.buildable(w) for w in new) / max(len(new), 1), 3), pieces=[len(p) for p in P])
        d['coverage'] = round(sum(tc[w] for w in tc if segs(w, K)) / n, 3)
        if truth is not None and K > 1:
            hit = pred = true = 0
            for w, t in zip(te, truth):
                c = sc.cuts(w); hit += len(c & t); pred += len(c); true += len(t)
            d.update(cut_precision=round(hit / max(pred, 1), 3), cut_recall=round(hit / max(true, 1), 3))
        if show and K > 1: d['lists'] = [[(''.join(s) or '∅', round(v / sc.N[k], 4)) for s, v in sorted(p.items(), key=lambda x: -x[1])[:16]] for k, p in enumerate(P)]; d['n95'] = [next(i + 1 for i, a in enumerate(itertools.accumulate(sorted(p.values(), reverse=True))) if a >= 0.95 * sc.N[k]) for k, p in enumerate(P)]
        r['K'][K] = d
    r['seen_share'] = round(ns / n, 3); r['new_types'] = len(new)
    d = r['K'][4]
    print(f"{cls:6s} {name[:60]:60s} types {len(cnt)} | trigram {r['trigram_bits']:.2f} | whole item {r['K'][1]['bits']:.2f} | four fields {d['bits']:.2f} | GLUE {d['glue']:+.2f} | new vords buildable {d['new_buildable']:.2f} | pieces {d['pieces']}" + (f" | cuts precision {d['cut_precision']:.2f} recall {d['cut_recall']:.2f}" if 'cut_precision' in d else ''), flush=True)
    return r
if __name__ == '__main__':
    dev = MODE == 'dev'; jobs = []
    if MODE in ('dev', 'heldout'):
        for rho in (0.0, 0.3, 0.6, 1.0):
            toks, cuts, sizes = bundle_lang(20267001 if dev else 20267101, 7000, rho); tr, te, ce = split(toks, cuts); jobs.append(('BUNDLE', f"bundle language {'A' if dev else 'B'}, {int(rho * 100)}% of fields drawn freely (field sizes {sizes})", tr, te, ce))
        forms = L.chain_forms(12000, 20263501 if dev else 20263511); gart = pickle.load(open('work/german_tokens.pkl', 'rb'))['gart']; off = 50000 if dev else 90000; g = gart[off:off + 7000]
        tr, te, _ = split([U(w) for w in L.code(g, forms)]); jobs.append(('WORD', 'invented whole-word vocabulary (Gart prose, arbitrary forms)', tr, te, None))
        ts = [U(w) for l in open(f"work/timm_herbal/herbal_selfcite_seed{1 if dev else 6}.txt") for w in l.split()][:7000]; tr, te, _ = split(ts); jobs.append(('GEN', f"self-citation generator, herbal-tuned s{1 if dev else 6}", tr, te, None))
        nb = [U(w) for l in open('ext2/voynich-units/data/controls/naibbe/' + ('greshko_nathist_output_ciphertext.txt' if dev else 'naibbe_caesar_ciphertext_lines.txt')) for w in l.split() if re.fullmatch(r'[a-z]+', w)][:7000]; tr, te, _ = split(nb); jobs.append(('CIPH', f"Naibbe ciphertext ({'Pliny' if dev else 'Caesar'})", tr, te, None))
    else:
        secs = L.sections()
        for name in ('herbal A', 'herbal B', 'bathing', 'stars', 'pharma'):
            pages = L.vms_pages(secs[name]); tr = [U(w) for i, p in enumerate(pages) if i % 2 == 0 for ln in p for w in ln if not w.startswith('?')]; te = [U(w) for i, p in enumerate(pages) if i % 2 == 1 for ln in p for w in ln if not w.startswith('?')]
            jobs.append(('VMS', name, tr, te, None))
            if name == 'herbal A':                                  # power brackets on the manuscript's own inventory
                rng = random.Random(20267300); P = fit(collections.Counter(tr), 4, 20267200); tot = [sum(p.values()) for p in P]; items = [list(p.items()) for p in P]; toks, cuts = [], []
                while len(toks) < len(tr) + len(te):
                    parts = [rng.choices([x for x, _ in items[k]], weights=[v for _, v in items[k]])[0] for k in range(4)]; w = tuple(u for q in parts for u in q)
                    if not w: continue
                    b = list(itertools.accumulate(len(q) for q in parts)); toks.append(w); cuts.append(frozenset(x for x in b[:-1] if 0 < x < len(w)))
                t2, e2, c2 = split(toks, cuts); jobs.append(('PLANT', 'herbal A fitted pieces, combined freely (free bracket)', t2, e2, c2))
                types = sorted(set(tr) | set(te)); sh = types[:]; rng.shuffle(sh); m = dict(zip(types, sh)); jobs.append(('PLANT', 'herbal A with forms dealt at random to its vords (whole-item bracket)', [m[w] for w in tr], [m[w] for w in te], None))
    with open(OUT, 'w') as fh:
        for i, (cls, name, tr, te, ce) in enumerate(jobs): fh.write(json.dumps(run(cls, name, tr, te, ce, seed=20267200 + i, show=(cls == 'VMS'))) + '\n'); fh.flush()
