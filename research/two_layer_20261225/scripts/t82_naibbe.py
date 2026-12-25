"""T82, Naibbe arm: T70 recipe on herbal A. our pair of tables per section against Naibbe refitted per section and Naibbe with his own tables, same herbal plaintext, same layout."""
import sys, os, csv, json, subprocess, pickle, math
SRC69 = open('/home/claude/fresh_20261223/scripts/t82_a69.py').read(); exec(SRC69.split("\nnb = {os.path.basename")[0])
rng = random.Random(8282); nr = np.random.default_rng(8282); W70 = BASE + 'work/t82n/'; os.makedirs(W70, exist_ok=True)
SK = list(SEC); HK = {k: [[p for p in H[h] if secof[p[0]] == k] for h in (0, 1)] for k in SK}
vlist = lambda L: [w for _, ls in L for _, l in ls for w in l if OK.fullmatch(w)]
# --- his codes, ranked by how often his procedure uses each cell on this plaintext
REPO = BASE + 'ext_naibbe/repo/'; HIS = [r for r in csv.reader(open(REPO + 'references/naibbe_tables.csv', encoding='utf-8-sig'))][1:]
sys.path.insert(0, REPO); import unicodedata
def clean(t):
    t = ''.join(c for c in unicodedata.normalize('NFD', t) if unicodedata.category(c) != 'Mn'); t = ''.join(c for c in t if c.isalpha()).upper().replace('W', 'UU').replace('J', 'I').replace('K', 'C').lower(); return re.sub('[^a-z]', '', t)
ENTS = [' '.join(w for w, t in e) for *_, e in ENT]; txt = ''.join(clean(e) for e in ENTS); cnt = {s: collections.Counter() for s in ('unigram', 'prefix', 'suffix')}; r_ = random.Random(1)
for _ in range(3):
    i = 0
    while i < len(txt):
        if i == len(txt) - 1 or r_.random() < 17 / 36: cnt['unigram'][txt[i]] += 1; i += 1
        else: cnt['prefix'][txt[i]] += 1; cnt['suffix'][txt[i + 1]] += 1; i += 2
P52 = dict(alpha=20, beta1=8, beta2=8, beta3=8, gamma1=4, gamma2=4); P78 = dict(alpha=28, beta1=14, beta2=11, beta3=11, gamma1=7, gamma2=7); PT = {t: (P52[t] / 52 + P78[t] / 78) / 2 for t in P52}
def rank(state): return sorted([c for c, _ in HIS if c.startswith(state + '_')], key=lambda c: (-cnt[state][c.split('_')[2]] * PT[c.split('_')[1]], c))
HISG = dict((c, g) for c, g in HIS); RK = {s: rank(s) for s in cnt}
T1 = {'ch', 'sh', 'cfh', 'ckh', 'cph', 'cth', 'f', 'k', 'p', 't', 'x'}; T2 = {'a', 'e', 'g', 'm', 'n'}
def cut(w):
    g = glyphs(w); i1 = max([i for i, x in enumerate(g) if x in T1], default=-1)
    if 0 <= i1 < len(g) - 1: return ''.join(g[:i1 + 1]), ''.join(g[i1 + 1:])
    i2 = min([i for i, x in enumerate(g) if x in T2], default=-1)
    return (''.join(g[:i2]), ''.join(g[i2:])) if i2 > 0 else None
def fit(L):
    c = collections.Counter(vlist(L)); top = [w for w, _ in sorted(c.items(), key=lambda x: (-x[1], x[0]))]; uni = top[:138]; pc, sc = collections.Counter(), collections.Counter()
    for w in top[138:]:
        x = cut(w)
        if x: pc[x[0]] += c[w]; sc[x[1]] += c[w]
    rows, fill = [], {}
    for state, mine in (('unigram', uni), ('prefix', [p for p, _ in sorted(pc.items(), key=lambda x: (-x[1], x[0]))]), ('suffix', [s for s, _ in sorted(sc.items(), key=lambda x: (-x[1], x[0]))])):
        mine = mine[:138]; n0 = len(mine)
        for code in RK[state]:
            if len(mine) >= 138: break
            if HISG[code] not in mine: mine.append(HISG[code])
        fill[state] = 138 - n0; rows += list(zip(RK[state], mine))
    return rows, fill
def run(tag, rows, need, seed):
    d = W70 + tag + '/'; os.makedirs(d + 'references', exist_ok=True)
    with open(d + 'references/naibbe_tables.csv', 'w', encoding='utf-8', newline='') as f: w = csv.writer(f); w.writerow(['code', 'glyphs']); w.writerows(rows)
    json.dump({'entries': ENTS, 'need': need, 'seed': seed, 'draws': 10, 'out': d + 'out.json'}, open(d + 'cfg.json', 'w'))
    subprocess.run([sys.executable, '-I', BASE + 'scripts/t70_driver.py', d + 'cfg.json'], cwd=d, check=True, capture_output=True); return json.load(open(d + 'out.json'))
NB = {'naibbe refitted': {}, 'naibbe his tables': {}}; FILL = {}; AMB = collections.defaultdict(list)
for k in SK:
    for h in (0, 1):
        need = len(vlist(HK[k][h])) + sum(1 for _, ls in HK[k][h] for _, l in ls for w in l if not OK.fullmatch(w)); rows, FILL[(k, h)] = fit(HK[k][1 - h])
        for arm, rr in (('naibbe refitted', rows), ('naibbe his tables', HIS)):
            o = run(f"{arm.split()[1]}_{k.replace(' ', '')}_{h}", rr, need, 70 + 10 * h + 100 * SK.index(k)); NB[arm][(k, h)] = [x['tokens'] for x in o]; AMB[arm] += [x['two_readings'] for x in o]
print('cells filled from his own strings (unigram, prefix, suffix):', {f'{k} {h}': tuple(v.values()) for (k, h), v in FILL.items()})
print('vords readable two ways:', {a: f"{np.mean(v):.2%}" for a, v in AMB.items()})
def pour_half(L, toks):
    it = iter(toks); return [[[next(it) for _ in l] for _, l in ls] for _, ls in L]
def assemble(arm, d):
    W = {}
    for k in SK:
        for h in (0, 1):
            for (f, _), pg in zip(HK[k][h], pour_half(HK[k][h], NB[arm][(k, h)][d])): W[f] = pg
    return [W[f] for f, _ in ALLP]
def ours_sec():
    W, rb = {}, [0, 0]
    for k in SK:
        for h in (0, 1):
            l1, l2 = leaves2(HK[k][1 - h], PL, 'K2', 'S11'); P, said = write5(HK[k][h], laps(HK[k][h]), l1, l2, 'none', 'kind', 'same', [0, 0]); o, n = readback(P, said, l1); rb[0] += o; rb[1] += n
            for (f, _), pg in zip(HK[k][h], P): W[f] = pg
    return [W[f] for f, _ in ALLP], rb
os_ = [ours_sec() for _ in range(10)]; print('ours read-back', sum(x[1][0] for x in os_), 'of', sum(x[1][1] for x in os_))
T = {'manuscript': [MSB], 'ours sections': [x[0] for x in os_], 'naibbe refitted': [assemble('naibbe refitted', d) for d in range(10)], 'naibbe his tables': [assemble('naibbe his tables', d) for d in range(10)]}
os.makedirs(BASE + 'work/t82n_txt', exist_ok=True)
for k, Ws in T.items():
    for i, W in enumerate(Ws): open(BASE + f"work/t82n_txt/{k.replace(' ', '_')} - {i:02d}.txt", 'w').write('\n'.join(' '.join(w for w in l if OK.fullmatch(w)) for pg in W for l in pg) + '\n')
b = SRC69.split("from t52_zl3b import F as ZLF")[1].split("\nR = {k: [score(W)")[0]; exec("from t52_zl3b import F as ZLF" + b)
R = {k: [score(W) for W in Ws] for k, Ws in T.items()}; XM = chunks(MSW, 120); R['auc'] = {k: [auc(XM, chunks([w for pg in W for l in pg for w in l if OK.fullmatch(w)], 120)) for W in Ws] for k, Ws in T.items() if k != 'manuscript'}; R['amb'] = AMB; R['fill'] = FILL
pickle.dump(R, open(BASE + 'work/t82n_scores.pkl', 'wb'))
print(f"{'measure':32s} {'manuscript':>10s} | {'ours sections':>14s} {'SD':>6s} | {'Naibbe refit':>12s} {'SD':>6s} | {'his tables':>10s} | ours vs refit")
for k in R['manuscript'][0]:
    M = 0.0 if 'misplaced' in k else R['manuscript'][0][k]; a, n_, u = ([x[k] for x in R[q]] for q in ('ours sections', 'naibbe refitted', 'naibbe his tables')); ga, gn = abs(np.mean(a) - M), abs(np.mean(n_) - M); s = math.hypot(np.std(a, ddof=1), np.std(n_, ddof=1))
    print(f"{k:32s} {M:10.3f} | {np.mean(a):14.3f} {np.std(a, ddof=1):6.3f} | {np.mean(n_):12.3f} {np.std(n_, ddof=1):6.3f} | {np.mean(u):10.3f} | {'LEVEL' if abs(ga - gn) <= 2 * s else 'BETTER' if ga < gn else 'WORSE'}")
print('classifier 120:', {k: (round(float(np.mean(v)), 3), round(float(np.std(v, ddof=1)), 3)) for k, v in R['auc'].items()})
