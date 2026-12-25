import sys, pickle, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/claude/fresh_20261223/scripts')
from t61_labels import *
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import roc_auc_score
MARKS = {'ch', 'sh', 'cth', 'ckh', 'cph', 'cfh', 'k', 't', 'p', 'f'}; STAGE = sys.argv[1]; rng = random.Random(6161)
L, P = labels()
GR = {'zodiac': [x for x in L if x[3] == 'Lz'], 'bathing': [x for x in L if x[3] in ('Ln', 'Lt')], 'stars': [x for x in L if x[3] == 'Ls'], 'pharma': [x for x in L if x[1] == 'P' and x[3] in ('Lf', 'Lc')]}
TX = {'zodiac': text_lines(P, lambda p: p['I'] == 'Z', 'C'), 'bathing': text_lines(P, lambda p: p['I'] == 'B'), 'stars': text_lines(P, lambda p: p['I'] == 'H' and p['L'] == 'A'), 'pharma': text_lines(P, lambda p: p['I'] == 'P')}
AT = collections.Counter(w for l in text_lines(P, lambda p: p['L'] == 'A') for w in l if clean(w)); BT = collections.Counter(w for l in text_lines(P, lambda p: p['L'] == 'B') for w in l if clean(w))
ok = lambda w: clean(w) and len(glyphs(w)) > 1
first = lambda g: [x[4][0] for x in GR[g] if ok(x[4][0])]
kind = lambda s: 'e' if s[0] == 'e' else 'rest'; draw = lambda c: rng.choices(list(c), weights=list(c.values()))[0]
def counts(lines):
    F_, S_, plain_ = collections.defaultdict(collections.Counter), collections.Counter(), collections.Counter()
    for l in lines:
        for i, w in enumerate(l):
            if not clean(w): continue
            if not any(g in MARKS for g in glyphs(w)) and len(glyphs(w)) <= 3: plain_[w] += 1
            f, s = split(w)
            if s is None or len(glyphs(w)) < 2: continue
            S_[s] += 1
            if i and glyphs(l[i - 1])[-1] in ('n', 'r'): F_[kind(s)][f] += 1
    return F_, S_, plain_
def label_row(others):
    F_ = collections.defaultdict(collections.Counter)
    for g in others:
        for w in first(g):
            f, s = split(w)
            if s: F_[kind(s)][f] += 1 / len(first(g))
    return F_
def recipes(g):
    others = [o for o in GR if o not in (g, 'pharma')]; Fn, Sg, Pl = counts(TX[g]); LR = label_row(others); T = [w for l in TX[g] for w in l if ok(w)]; S15 = collections.Counter(dict(Sg.most_common()[15:]))
    def R2(S=Sg, F_=LR):
        s = draw(S); return draw(F_[kind(s)]) + s
    # p from the other groups: how much longer their labels are than R2 built on their own text
    ps = []
    for o in others:
        Fo, So, Po = counts(TX[o]); Lo = label_row([x for x in others if x != o]); b = np.mean([len(glyphs((lambda s: draw(Lo[kind(s)]) + s)(draw(So)))) for _ in range(4000)]); add = np.mean([len(glyphs(draw(Po))) for _ in range(4000)]); ps.append(max(0, min(1, (np.mean([len(glyphs(w)) for w in first(o)]) - b) / add)))
    p = float(np.mean(ps))
    return {'R0 as text': lambda: rng.choice(T), 'R1 fixed start (after -n, -r)': lambda: R2(Sg, Fn), 'R2 label start': R2, 'R3 label start, no common signs': lambda: R2(S15), 'R4 label start, joined': lambda: R2() + (draw(Pl) if rng.random() < p else ''), 'R5 other labels as they are': lambda: rng.choice(first(rng.choice(others)))}, p, ps, Pl
def feat(w): g = glyphs(w); return {'a1=' + g[0]: 1, 'a2=' + '.'.join(g[:2]): 1, 'z1=' + g[-1]: 1, 'z2=' + '.'.join(g[-2:]): 1, 'n': len(g) / 3, 'n%d' % min(len(g), 10): 1}
def auc1(A, B, seed=0, swap=False):
    X = DictVectorizer().fit_transform([feat(w) for w in A + B]); y = np.array([1] * len(A) + [0] * len(B)); 
    if swap: y = np.array(rng.sample(list(y), len(y)))
    q = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y): q[te] = LogisticRegression(max_iter=2000, C=0.3).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return float(roc_auc_score(y, q))
def joins(g, C, nd=500, least=10):
    com = {w for w, v in C.items() if v >= least}; sp = lambda w: any(''.join(glyphs(w)[:i]) in com and ''.join(glyphs(w)[i:]) in com for i in range(1, len(glyphs(w))))
    lab = [w for w in first(g) if len(glyphs(w)) >= 3]; pool = collections.defaultdict(list)
    for w, v in C.items():
        if len(glyphs(w)) >= 3: pool[(len(glyphs(w)), glyphs(w)[0])] += [w] * v
    lab = [w for w in lab if len(pool[(len(glyphs(w)), glyphs(w)[0])]) >= 5]; types_ = {k: sorted(set(v)) for k, v in pool.items()}; k = lambda w: (len(glyphs(w)), glyphs(w)[0])
    obs = np.mean([sp(w) for w in lab]); a = [np.mean([sp(rng.choice(pool[k(w)])) for w in lab]) for _ in range(nd)]; b = [np.mean([sp(rng.choice(types_[k(w)])) for w in lab]) for _ in range(nd)]
    return len(lab), float(obs), float(np.mean(a)), float(np.std(a, ddof=1)), float(np.mean(b)), float(np.std(b, ddof=1))
out = {}
for g in (['zodiac', 'bathing', 'stars'] if STAGE == 'dev' else ['pharma']):
    lab = first(g); R, p, ps, Pl = recipes(g); n = len(lab); print(f"\n== {g}: {n} label vords | joined share p {p:.2f} (from the other groups {[round(x, 2) for x in ps]}) | plain pieces {Pl.most_common(8)}"); nul = [auc1(lab, [R['R2 label start']() for _ in range(n)], i, True) for i in range(60)]; ns = float(np.std(nul, ddof=1)); bar = float(np.percentile(nul, 95)); print(f"null {np.mean(nul):.3f} SD {ns:.3f}, 95% point {bar:.3f}"); out[g] = dict(null=(float(np.mean(nul)), ns, bar), p=p)
    for k, f in R.items():
        B = [[f() for _ in range(n)] for _ in range(40)]; a = [auc1(lab, b, i) for i, b in enumerate(B)]; big = [w for b in B for w in b]; out[g][k] = a
        print(f"{k:34s} AUC {np.mean(a):.3f} (SD {np.std(a, ddof=1):.3f}) {'cannot tell apart' if np.mean(a) <= bar else ''} | opens o {np.mean([w[0] == 'o' for w in big]):.0%} q {np.mean([w[0] == 'q' for w in big]):.0%} | glyphs {np.mean([len(glyphs(w)) for w in big]):.2f} | types/vord {np.mean([len(set(b)) / n for b in B]):.2f} | e.g. {' '.join(B[0][:9])}", flush=True)
    com = AT if P[GR[g][0][0]]['L'] != 'B' else BT
    print(f"real labels: opens o {np.mean([w[0] == 'o' for w in lab]):.0%} q {np.mean([w[0] == 'q' for w in lab]):.0%} | glyphs {np.mean([len(glyphs(w)) for w in lab]):.2f} | types/vord {len(set(lab)) / n:.2f} | commonest 15 text signs carry {np.mean([split(w)[1] in dict(counts(TX[g])[1].most_common(15)) for w in lab]):.0%} of labels, {np.mean([split(w)[1] in dict(counts(TX[g])[1].most_common(15)) for l in TX[g] for w in l if ok(w)]):.0%} of text | label vords also in any paragraph text {np.mean([w in AT or w in BT for w in lab]):.0%}")
    j = joins(g, com); out[g]['joins'] = j; print(f"join check: {j[0]} vords; split into two common vords {j[1]:.1%} | text matched, by vord {j[2]:.1%} (SD {j[3]:.1%}, ratio {(j[1] - j[2]) / j[3]:+.1f}) | text matched, by type {j[4]:.1%} (SD {j[5]:.1%}, ratio {(j[1] - j[4]) / j[5]:+.1f})")
pickle.dump(out, open(f'/home/claude/fresh_20261223/work/t61_{STAGE}.pkl', 'wb'))
