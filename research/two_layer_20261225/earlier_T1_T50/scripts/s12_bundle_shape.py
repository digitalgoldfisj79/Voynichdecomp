"""BUNDLE SHAPE test (herbal pages only on the VMS side). Does the SHAPE of within-vord opening->ending dependence on the
herbal pages look like a remedy-bundle code, or like spelled words / a copy-modify generator?
Every stream gets the same treatment: vords -> (opening, ending) pieces; a stream of real words learns its own 32-merge split
(GPT's three-field method); synthetic bundle codes are already pieces. All features are computed at a fixed n of pairs.
Features (all invariant to relabelling pieces, i.e. key-free):
  ZERO  share of well-supported cells (expected count >= 5 under independence) that are empty      -> structural zeros
  TOP5  share of total MI carried by the 5 largest positive cell contributions                     -> concentration
  AX1   share of correspondence-analysis inertia on the first axis (rows/cols with >= 5 counts)    -> dimensionality
  XMI   MI minus shuffle mean (level; already seen on the herbal pages, reported not used)
Usage: python3 -I s12_bundle_shape.py phase1 OUTPKL"""
import sys, os, json, csv, random, pickle, re, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
NPAIRS = int(os.environ.get('SHAPE_N', '1500'))
def apply(w, steps):
    a = tuple(w)
    for x, y in steps:
        out, i = [], 0
        while i < len(a):
            if i + 1 < len(a) and a[i] == x and a[i + 1] == y: out.append(x + y); i += 2
            else: out.append(a[i]); i += 1
        a = tuple(out)
    return a
def learn(freq, n=32):
    a = {w: tuple(w) for w in freq}; steps = []
    for _ in range(n):
        pairs = collections.Counter()
        for w, v in a.items():
            for p in zip(v, v[1:]): pairs[p] += freq[w]
        if not pairs: break
        pair = min(pairs, key=lambda q: (-pairs[q], q)); steps.append(pair)
        a = {w: apply(v, [pair]) for w, v in a.items()}
    return steps
def oe_pairs_from_words(words):
    steps = learn(collections.Counter(words)); out = []
    for w in words:
        v = apply(w, steps)
        if len(v) > 1: out.append((v[0], v[-1]))
    return out
def features(pairs, rng, R=50):
    O = [a for a, _ in pairs]; E = [b for _, b in pairs]; n = len(pairs)
    oi = {x: i for i, x in enumerate(sorted(set(O)))}; ei = {x: i for i, x in enumerate(sorted(set(E)))}
    T = np.zeros((len(oi), len(ei)))
    for a, b in pairs: T[oi[a], ei[b]] += 1
    r = T.sum(1, keepdims=True); c = T.sum(0, keepdims=True); Ex = r @ c / n
    P = T / n; pr = r / n; pc = c / n
    nz = T > 0; contrib = np.zeros_like(P); contrib[nz] = P[nz] * np.log2(P[nz] / (pr @ pc)[nz])
    mi = contrib.sum()
    pos = np.sort(contrib[contrib > 0])[::-1]; top5 = pos[:5].sum() / mi if mi > 0 else np.nan
    sup = Ex >= 5; zero = float(((T == 0) & sup).sum() / max(1, sup.sum()))
    rk = (r[:, 0] >= 5); ck = (c[0] >= 5); Tk = T[np.ix_(rk, ck)]; m = Tk.sum()
    if Tk.shape[0] > 1 and Tk.shape[1] > 1:
        rr = Tk.sum(1, keepdims=True) / m; cc = Tk.sum(0, keepdims=True) / m
        S = (Tk / m - rr @ cc) / np.sqrt(rr @ cc); sv = np.linalg.svd(S, compute_uv=False) ** 2
        ax1 = float(sv[0] / sv.sum())
    else: ax1 = np.nan
    sh = []
    for _ in range(R):
        Es = E[:]; rng.shuffle(Es); J = collections.Counter(zip(O, Es)); A = collections.Counter(O); B = collections.Counter(Es)
        sh.append(sum(k / n * np.log2(k * n / (A[x] * B[y])) for (x, y), k in J.items()))
    return dict(ZERO=zero, TOP5=float(top5), AX1=ax1, XMI=float(mi - np.mean(sh)), n=n, rows=len(oi), cols=len(ei))
# ---------------- sources ----------------
HIST = json.load(open('dl_gpt/slots/input/historical.json')); P104 = set(HIST['p104'])
def tagged_pairs(text, window=6):
    """Concept bundles from a tagged historical text: consecutive 104-concept tags within `window` tokens of one entry."""
    out = []
    for entry, toks in HIST['texts'][text].items():
        idx = [(i, t) for i, (_, t) in enumerate(toks) if t in P104]
        for (i, a), (j, b) in zip(idx, idx[1:]):
            if j - i <= window and a != b: out.append((a, b))
    return out
sp = lambda s: [x.strip() for x in s.split('|') if x.strip()]
def remedy_pairs():
    out = []
    for r in csv.DictReader(open('src/Herbal_bundles.csv', encoding='utf-8-sig')):
        f = [sp(r[k]) for k in ('administration_104', 'preparation', 'material', 'topics')]
        f = [x[0] for x in f if x]
        if len(f) >= 2: out.append((f[0], f[-1]))
    return out
def encode(pairs, n, rng):
    """Random key: each concept -> one piece label per position (labels are arbitrary, features are key-free); sample n pairs."""
    A = sorted({a for a, _ in pairs}); B = sorted({b for _, b in pairs})
    ka = {a: f'o{i}' for i, a in enumerate(rng.sample(A, len(A)))}; kb = {b: f'e{i}' for i, b in enumerate(rng.sample(B, len(B)))}
    return [(ka[a], kb[b]) for a, b in (rng.choice(pairs) for _ in range(n))]
def word_blocks(words, rng, k):
    """Split learned on the WHOLE text; k random contiguous blocks giving NPAIRS opening/ending pairs each."""
    allp = oe_pairs_from_words(words); out = []
    for _ in range(k):
        s = rng.randrange(0, max(1, len(allp) - NPAIRS)); out.append(allp[s:s + NPAIRS])
    return out
def subset(pairs, rng):
    return rng.sample(pairs, NPAIRS) if len(pairs) >= NPAIRS else list(pairs)
def hist_words(text):
    return [re.sub(r'[^a-z]', '', w.lower()) for e in HIST['texts'][text].values() for w, _ in e if re.sub(r'[^a-z]', '', w.lower())]
def main():
    mode, OUT = sys.argv[1:3]; rng = random.Random(20261250); res = collections.defaultdict(list)
    arms = {}
    # positives: concept-bundle codes
    gb = tagged_pairs('dictionary') + tagged_pairs('verse') + tagged_pairs('short'); sv = tagged_pairs('silvatico')
    import importlib.util
    spec = importlib.util.spec_from_file_location('b11', 'scripts/s11_bundle_phase1.py'); b11 = importlib.util.module_from_spec(spec)
    _argv = sys.argv; sys.argv = ['x', '/dev/null']; spec.loader.exec_module(b11); sys.argv = _argv
    def relabel(P):
        ka = b11.key_for({a for a, _ in P}, 0, rng); kb = b11.key_for({b for _, b in P}, 2, rng)   # many-to-one onto 44/46 non-herbal pieces
        return [(ka[a], kb[b]) for a, b in P]
    arms['BUNDLE dev  Georgenberg tags'] = ('pos', 'dev', lambda: relabel(subset(gb, rng)))
    arms['BUNDLE held Silvatico tags'] = ('pos', 'held', lambda: relabel(subset(sv, rng)))
    arms['BUNDLE info Pseudo-Apuleius (own n=360)'] = ('pos', 'info', lambda: relabel(remedy_pairs()))
    arms['BUNDLE info Simon tags (own n=124)'] = ('pos', 'info', lambda: relabel(tagged_pairs('simon')))
    # negatives: spelled period words, and copy-modify generator
    gart = pickle.load(open('work/german_tokens.pkl', 'rb'))['gart']
    arms['WORDS dev   German Gart 1487'] = ('neg', 'dev', None); wb_gart = word_blocks(gart, rng, 10)
    lat = pickle.load(open('work/latin_expanded.pkl', 'rb'))
    arms['WORDS dev   Latin herbal (K-work corpus)'] = ('neg', 'dev', None); wb_lat = word_blocks(lat, rng, 10)
    sil = hist_words('silvatico') + hist_words('simon')
    arms['WORDS held  Silvatico+Simon Latin'] = ('neg', 'held', None); wb_sil = word_blocks(sil, rng, 10)
    timm = [[w for l in open(f'ext2/voynich-units/data/controls/selfcitation/selfcite_seed{s}.txt') for w in l.split()] for s in (1, 2, 3)]
    arms['TIMM  dev   seeds 1-2'] = ('neg', 'dev', None); arms['TIMM  held  seed 3'] = ('neg', 'held', None)
    blocks = {'WORDS dev   German Gart 1487': wb_gart, 'WORDS dev   Latin herbal (K-work corpus)': wb_lat, 'WORDS held  Silvatico+Simon Latin': wb_sil,
              'TIMM  dev   seeds 1-2': [p for t in timm[:2] for p in word_blocks(t, rng, 5)], 'TIMM  held  seed 3': word_blocks(timm[2], rng, 5)}
    for name, (kind, split, gen) in arms.items():
        reps = [gen() for _ in range(15 if 'info' not in name else 1)] if gen else blocks[name]
        for pairs in reps: res[name].append(features(pairs, rng))
        F = {k: np.array([x[k] for x in res[name]]) for k in ('ZERO', 'TOP5', 'AX1', 'XMI')}
        print(f"{name:42s} reps {len(res[name]):2d}  ZERO {F['ZERO'].mean():.3f}±{F['ZERO'].std():.3f}  TOP5 {F['TOP5'].mean():.3f}±{F['TOP5'].std():.3f}  AX1 {F['AX1'].mean():.3f}±{F['AX1'].std():.3f}  XMI {F['XMI'].mean():.3f}  size {res[name][0]['rows']}x{res[name][0]['cols']}", flush=True)
    pickle.dump(dict(res=dict(res), arms={k: v[:2] for k, v in arms.items()}), open(OUT, 'wb'))
if __name__ == '__main__':
    main()
