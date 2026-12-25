"""T7 TREE: split again.  A two-way split applied recursively.  At a node every string is a left part plus a right part (either may
be empty) drawn independently; fitted by EM in which a vord type must be built from parts supported by OTHER types (leave-one-type-out),
so whole vords cannot be memorised and no length cap is needed.  A split is kept if its held-out GLUE (extra bits per string for the
split description over the whole-item description, on strings seen in training) is at or below THETA and at least 20% of the node's
mass has both parts non-empty.   Usage: python3 -I s53_tree.py dev|heldout|vms OUTJSONL [THETA]"""
import sys, re, json, math, random, itertools, collections, pickle
MODE, OUT = sys.argv[1], sys.argv[2]; THETA = float(sys.argv[3]) if len(sys.argv) > 3 else None; MODE_RULE = sys.argv[4] if len(sys.argv) > 4 else 'closure'
src = open('scripts/s51_fields.py').read().split("if __name__ == '__main__':")[0]
sys.argv = [sys.argv[0], 'dev', '/dev/null', '0.5', '3']; ns = {'__name__': 'F'}; exec(compile(src, 's51_head', 'exec'), ns); L, U, bundle_lang, split = ns['L'], ns['U'], ns['bundle_lang'], ns['split']
def fit_node(cnt, iters=40, seed=0):
    rng = random.Random(seed); W = [w for w in cnt if len(w) >= 1]; post = {}
    for w in W: x = [rng.random() + 0.5 for _ in range(len(w) + 1)]; t = sum(x); post[w] = [v / t for v in x]
    for it in range(iters + 1):
        CL, CR = collections.defaultdict(float), collections.defaultdict(float)
        for w in W:
            c = cnt[w]
            for i, p in enumerate(post[w]):
                if p > 0: CL[w[:i]] += c * p; CR[w[i:]] += c * p
        if it == iters: break
        new = {}
        for w in W:
            c = cnt[w]; sc = [max(CL[w[:i]] - c * p, 0.0) * max(CR[w[i:]] - c * p, 0.0) for i, p in enumerate(post[w])]; t = sum(sc); new[w] = [v / t for v in sc] if t > 0 else post[w]
        post = new
    return {s: v for s, v in CL.items() if v > 1e-6}, {s: v for s, v in CR.items() if v > 1e-6}
class Split:
    def __init__(self, CL, CR, cnt):
        self.C = (CL, CR); self.N = (sum(CL.values()), sum(CR.values())); self.T = (len(CL), len(CR)); uc = collections.Counter()
        for w, c in cnt.items():
            for u in w: uc[u] += c
        n = sum(uc.values()); self.u = {x: (v + 1) / (n + len(uc) + 1) for x, v in uc.items()}; self.u0 = 1 / (n + len(uc) + 1); self.n1 = sum(cnt.values()); self.t1 = len(cnt); self.cnt = cnt
    def B(self, s):
        p = 0.5
        for x in s: p *= 0.5 * self.u.get(x, self.u0)
        return p
    def p(self, k, s): lam = self.T[k] / (self.N[k] + self.T[k]); return (1 - lam) * self.C[k].get(s, 0.0) / self.N[k] + lam * self.B(s)
    def prob(self, w): return sum(self.p(0, w[:i]) * self.p(1, w[i:]) for i in range(len(w) + 1))
    def whole(self, w): lam = self.t1 / (self.n1 + self.t1); return (1 - lam) * self.cnt.get(w, 0) / self.n1 + lam * self.B(w)
    def cut(self, w): return max(range(len(w) + 1), key=lambda i: self.p(0, w[:i]) * self.p(1, w[i:]))
def grow(train, test, theta, depth=0, path='', seed=0, log=None, maxdepth=3):
    n = sum(train.values()); leaf = dict(leaf=True, path=path or 'root', fill=train, n=n)
    if depth >= maxdepth or n < 200 or max((len(w) for w in train), default=0) < 2: return leaf
    CL, CR = fit_node(train, seed=seed); m = Split(CL, CR, train); seen = [w for w in test if w in train and len(w) >= 1]; ns_ = sum(test[w] for w in seen)
    glue = sum(test[w] * (math.log2(m.whole(w)) - math.log2(m.prob(w))) for w in seen) / max(ns_, 1); cuts = {w: m.cut(w) for w in set(train) | set(test)}
    both = sum(c for w, c in train.items() if 0 < cuts[w] < len(w)) / n; nulls = []; rng = random.Random(seed + 7919)
    if both >= 0.2:                                           # the node's own yardstick: same forms, counts dealt at random among them
        ty = sorted(set(train) | set(test))
        for r in range(4):
            sh = ty[:]; rng.shuffle(sh); mp = dict(zip(ty, sh)); t2 = collections.Counter({mp[w]: c for w, c in train.items()}); e2 = collections.Counter({mp[w]: c for w, c in test.items()}); a2, b2 = fit_node(t2, seed=seed + r + 1); m2 = Split(a2, b2, t2)
            s2 = [w for w in e2 if w in t2]; nulls.append(sum(e2[w] * (math.log2(m2.whole(w)) - math.log2(m2.prob(w))) for w in s2) / max(sum(e2[w] for w in s2), 1))
    null = sum(nulls) / len(nulls) if nulls else float('nan')
    pl, pr, pairs = collections.Counter(), collections.Counter(), set()          # closure: do the two lists over-generate?  attested distinct (left, right) pairs / expected under free combination
    for w, c in train.items(): pl[w[:cuts[w]]] += c / n; pr[w[cuts[w]:]] += c / n; pairs.add(cuts[w] * 1000003 + hash(w))
    import numpy as np
    a_, b_ = np.array(list(pl.values())), np.array(list(pr.values())); exp_ = float((1 - np.exp(n * np.log1p(-np.minimum(np.outer(a_, b_), 1 - 1e-12)))).sum()); closure = len(train) / max(exp_, 1e-9)
    score = closure - (glue / null if null and null > 0 else 9.9)          # variant 3: free-combination score = closure minus (real GLUE / dealt GLUE)
    ok = both >= 0.2 and score >= theta
    if log is not None: log.append(dict(path=path or 'root', n=n, types=len(train), glue=round(glue, 3), null=round(null, 3) if nulls else None, closure=round(closure, 3), score=round(score, 3), both=round(both, 3), kept=ok))
    if not ok: return leaf
    tl, tr, el, er = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
    for w, c in train.items(): tl[w[:cuts[w]]] += c; tr[w[cuts[w]:]] += c
    for w, c in test.items(): el[w[:cuts[w]]] += c; er[w[cuts[w]:]] += c
    return dict(leaf=False, path=path or 'root', m=m, glue=glue, L=grow(tl, el, theta, depth + 1, path + 'L', seed + 1, log, maxdepth), R=grow(tr, er, theta, depth + 1, path + 'R', seed + 2, log, maxdepth))
def cuts_of(t, w, off=0):
    if t['leaf'] or len(w) < 1: return set()
    i = t['m'].cut(w); out = {off + i} if 0 < i < len(w) else set(); return out | cuts_of(t['L'], w[:i], off) | cuts_of(t['R'], w[i:], off + i)
def leaves(t): return [t] if t['leaf'] else leaves(t['L']) + leaves(t['R'])
def report(cls, name, tr, te, truth, theta, seed, show=False):
    log = []; T = grow(collections.Counter(tr), collections.Counter(te), theta, seed=seed, log=log); lv = leaves(T); r = dict(cls=cls, name=name, theta=theta, train=len(tr), types=len(set(tr)), nodes=log, leaves=len(lv), root_glue=log[0]['glue'] if log else None,
             leaf_sizes=[len([s for s in l['fill'] if s]) for l in lv], leaf_empty=[round(l['fill'].get((), 0) / max(l['n'], 1), 3) for l in lv])
    if truth is not None:
        hit = pred = true = 0
        for w, t in zip(te, truth): c = cuts_of(T, w); hit += len(c & t); pred += len(c); true += len(t)
        r.update(cut_precision=round(hit / max(pred, 1), 3), cut_recall=round(hit / max(true, 1), 3))
    if show:
        r['lists'] = []
        for l in lv:
            f = sorted(((s, c) for s, c in l['fill'].items()), key=lambda x: -x[1]); tot = sum(c for _, c in f); acc = 0; n95 = 0
            for s, c in f:
                acc += c; n95 += 1
                if acc >= 0.95 * tot: break
            r['lists'].append(dict(path=l['path'], n95=n95, top=[(''.join(s) or '∅', round(c / tot, 4)) for s, c in f[:18]]))
    print(f"{cls:6s} {name[:52]:52s} theta {theta} | root GLUE {r['root_glue']} | leaves {r['leaves']} sizes {r['leaf_sizes']}" + (f" | cuts precision {r['cut_precision']:.2f} recall {r['cut_recall']:.2f}" if truth is not None else '') + ' | nodes ' + ' '.join(f"{x['path']}:{x['score']:+.2f}{'' if x['kept'] else 'x'}" for x in log), flush=True)
    return r, T
def known(dev):
    J = []
    for nm, sd in ((('A', 20267001), ('D', 20267201)) if dev else (('C1', 20267301), ('C2', 20267401))):
        for rho in (1.0, 0.6):
            toks, cuts, sizes = bundle_lang(sd, 7000, rho); tr, te, ce = split(toks, cuts); J.append(('BUNDLE', f"bundle language {nm}, {int(rho * 100)}% free", tr, te, ce))
    forms = L.chain_forms(12000, 20263501 if dev else 20263511); gart = pickle.load(open('work/german_tokens.pkl', 'rb'))['gart']; off = 50000 if dev else 90000
    tr, te, _ = split([U(w) for w in L.code(gart[off:off + 7000], forms)]); J.append(('WORD', 'invented whole-word vocabulary', tr, te, None))
    ts = [U(w) for l in open(f"work/timm_herbal/herbal_selfcite_seed{1 if dev else 6}.txt") for w in l.split()][:7000]; tr, te, _ = split(ts); J.append(('GEN', f"self-citation generator s{1 if dev else 6}", tr, te, None))
    nb = [U(w) for l in open('ext2/voynich-units/data/controls/naibbe/' + ('greshko_nathist_output_ciphertext.txt' if dev else 'naibbe_caesar_ciphertext_lines.txt')) for w in l.split() if re.fullmatch(r'[a-z]+', w)][:7000]; tr, te, _ = split(nb); J.append(('CIPH', f"Naibbe ({'Pliny' if dev else 'Caesar'})", tr, te, None))
    return J
if __name__ == '__main__':
    with open(OUT, 'w') as fh:
        if MODE in ('dev', 'heldout'):
            for i, (cls, name, tr, te, ce) in enumerate(known(MODE == 'dev')):
                for th in ((0.0,) if THETA is None else (THETA,)): r, _ = report(cls, name, tr, te, ce, th, 20267500 + i); fh.write(json.dumps(r) + '\n'); fh.flush()
        else:
            secs = L.sections(); flat = lambda ps: [U(w) for p in ps for ln in p for w in ln if not w.startswith('?')]; put = lambda r: (fh.write(json.dumps(r) + '\n'), fh.flush())
            pages = L.vms_pages(secs['herbal A']); tr, te = flat(pages[0::2]), flat(pages[1::2]); r, T = report('VMS', 'herbal A', tr, te, None, THETA, 20267600, show=True); put(r); alltok = tr + te
            rng = random.Random(20267610); lv = leaves(T); items = [(list(l['fill'].keys()), list(l['fill'].values())) for l in lv]; toks, cuts = [], []      # power bracket 1: the fitted pieces combined freely
            while len(toks) < len(alltok):
                parts = [rng.choices(k, weights=v)[0] for k, v in items]; w = tuple(u for q in parts for u in q)
                if not w: continue
                b = list(itertools.accumulate(len(q) for q in parts)); toks.append(w); cuts.append(frozenset(x for x in b[:-1] if 0 < x < len(w)))
            t2, e2, c2 = split(toks, cuts); r2, _ = report('PLANT', 'herbal A fitted pieces, combined freely', t2, e2, c2, THETA, 20267620); put(r2)
            types = sorted(set(alltok)); sh = types[:]; rng.shuffle(sh); m = dict(zip(types, sh)); r3, _ = report('PLANT', 'herbal A with forms dealt at random to its vords', [m[w] for w in tr], [m[w] for w in te], None, THETA, 20267630); put(r3)
            main = [cuts_of(T, w) for w in alltok]                                                                                                   # stability across page splits
            for k in range(4):
                if k == 0: a, b = flat(pages[1::2]), flat(pages[0::2]); nm = 'herbal A, halves swapped'
                else: idx = list(range(len(pages))); random.Random(20267640 + k).shuffle(idx); h = len(idx) // 2; a, b = flat([pages[i] for i in idx[:h]]), flat([pages[i] for i in idx[h:]]); nm = f'herbal A, random page split {k}'
                r4, T4 = report('VMS', nm, a, b, None, THETA, 20267650 + k); alt = [cuts_of(T4, w) for w in alltok]; r4['agreement'] = round(sum(len(x & y) for x, y in zip(main, alt)) / max(sum(len(x | y) for x, y in zip(main, alt)), 1), 3); put(r4); print('   agreement of cuts with the main tree:', r4['agreement'], flush=True)
            for name in ('herbal B', 'pharma', 'bathing', 'stars'):
                pg = L.vms_pages(secs[name]); r5, _ = report('VMS', name, flat(pg[0::2]), flat(pg[1::2]), None, THETA, 20267700, show=True); put(r5)
