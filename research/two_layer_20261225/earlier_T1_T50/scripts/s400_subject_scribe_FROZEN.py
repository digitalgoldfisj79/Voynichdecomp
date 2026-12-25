"""T50: which cut of the vord follows the SUBJECT and which follows the SCRIBE?  (the "one key under both languages" kill test)
Stages:  data | dev | held | real | plant        Usage: python3 -I s400_subject_scribe.py STAGE
Groups (ZL3b paragraph text; hand $H, language $L, illustration $I, quire $Q from the page headers):
  HA = hand 1, language A, herbal, quires D-G     HB = hand 2, language B, herbal     BB = hand 2, language B, balneological
  language gap (same subject): HA against HB      subject gap (same hand and language): HB against BB
Measure for a cut: Jensen-Shannon divergence (bits) between two groups' distributions of that cut on equal-size samples,
  minus the same between random page-halves of one group (EXCESS).   S = subject excess / (subject excess + language excess)."""
import sys, os, re, json, pickle, random, collections, math
import numpy as np
os.chdir('/home/claude'); STAGE = sys.argv[1]; W = 'work/T50/'
U = re.compile(r'c[ktpf]h|ch|sh|[a-z]').findall; MARK = {'ch', 'sh', 'k', 't', 'p', 'f', 'ckh', 'cth', 'cph', 'cfh'}; TALLS = MARK - {'ch', 'sh'}; STARTS = ('qo', 'ol', 'o', 'd', 'y', 'l', 's'); okw = lambda w: re.fullmatch(r'[a-z]+', w) is not None
def parse(w):                       # the reader of s360_desk_writer.py: (start, opening, ending)
    u = U(w); m = [i for i, x in enumerate(u) if x in MARK]
    if m:
        pre, e = ''.join(u[:m[-1] + 1]), ''.join(u[m[-1] + 1:])
        for s in STARTS:
            if pre.startswith(s) and U(pre[len(s):]) and U(pre[len(s):])[0] in MARK: return s, pre[len(s):], e
        return '', pre, e
    for s in STARTS:
        if w.startswith(s) and len(U(w[len(s):])) >= 2: return s, '', w[len(s):]
    return '', '', w
CUTS = ['start (reader)', 'opening (reader)', 'ending (reader)', 'first 1', 'first 2', 'last 1', 'last 2', 'last 3', 'whole vord']
def cuts(w):
    u = U(w); s, o, e = parse(w); return (s, o, e, u[0], ''.join(u[:2]), u[-1], ''.join(u[-2:]), ''.join(u[-3:]), w)
# ------------------------------------------------------------------ manuscript pages with their header labels
Z = 'ext2/voynich-units/voynich_decipherment_repro_bundle/voynich_calibration_sources/ZL3b.txt'; LOC = re.compile(r'^<(f\w+?)\.(\w+),(.)(\w+)>\s*(.*)$'); HDR = re.compile(r'^<(f\w+)>\s+<!\s*(.*?)>')
def manuscript():
    pages = collections.OrderedDict(); hdr = {}
    for raw in open(Z, encoding='utf-8', errors='replace'):
        h = HDR.match(raw)
        if h: hdr[h.group(1)] = dict(x.split('=', 1) for x in h.group(2).split() if '=' in x); continue
        m = LOC.match(raw.rstrip('\n'))
        if not m or not m.group(4).startswith('P'): continue
        fol, body = m.group(1), m.group(5); pf = '<%>' in body; body = re.sub(r'<![^>]*>', '', body).replace('<%>', '').replace('<$>', ''); body = re.sub(r'\[([^:\]]*):[^\]]*\]', r'\1', body); body = re.sub(r'\{([^}]*)\}', r'\1', body); body = re.sub(r'@\d+;', '?', body).replace('!', '').replace("'", '')
        ws = [t for seg in re.split(r'<[^>]*>', body) for t in re.split(r'[.,]+', seg.strip().strip('.,')) if t and okw(t)]
        if ws: pages.setdefault(fol, []).append(dict(pf=pf, vords=ws))
    return pages, hdr
def groups():
    P, H = manuscript(); g = lambda **kw: [dict(source=f, lines=P[f]) for f in P if all(H.get(f, {}).get('$' + k) in (v if isinstance(v, tuple) else (v,)) for k, v in kw.items())]
    return dict(HA=g(H='1', L='A', I='H', Q=('D', 'E', 'F', 'G')), HB=g(H='2', L='B', I='H'), BB=g(H='2', L='B', I='B'), HA_all=g(H='1', L='A', I='H'), PA=g(H='1', L='A', I='P'), HB3=g(H='3', L='B', I='H'), SB3=g(H='3', L='B', I='S')), H
# ------------------------------------------------------------------ the measure
def jsd(a, b):
    ka = set(a) | set(b); na, nb = sum(a.values()), sum(b.values()); out = 0.0
    for k in ka:
        p, q = a.get(k, 0) / na, b.get(k, 0) / nb; m = (p + q) / 2
        if p: out += 0.5 * p * math.log2(p / m)
        if q: out += 0.5 * q * math.log2(q / m)
    return out
def halves(pages, rnd, n):
    """two random page-halves (by vords), each cut down to n vords drawn at random; returns the cut tuples"""
    ps = pages[:]; rnd.shuffle(ps); tot = sum(len(l['vords']) for p in ps for l in p['lines']); a, b, acc = [], [], 0
    for p in ps:
        ws = [w for l in p['lines'] for w in l['vords']]; (a if acc < tot / 2 else b).extend(ws); acc += len(ws)
    return [[cuts(w) for w in rnd.sample(h, min(n, len(h)))] for h in (a, b)]
def excess(G1, G2, n, R=200, seed=0):
    rnd = random.Random(seed); out = np.zeros((R, len(CUTS), 3))
    for r in range(R):
        a = halves(G1, rnd, n); b = halves(G2, rnd, n)
        for k in range(len(CUTS)):
            c = [[collections.Counter(x[k] for x in h) for h in g] for g in (a, b)]; bet = np.mean([jsd(c[0][i], c[1][j]) for i in (0, 1) for j in (0, 1)]); wit = (jsd(c[0][0], c[0][1]) + jsd(c[1][0], c[1][1])) / 2; out[r, k] = (bet - wit, bet, wit)
    return out
def table(lang, subj):
    res = {}
    for k, nm in enumerate(CUTS):
        el, es = lang[:, k, 0], subj[:, k, 0]; s = es.mean() / (es.mean() + el.mean()) if es.mean() > 0 and el.mean() > 0 else (1.0 if es.mean() > 0 and el.mean() <= 0 else 0.0); sr = es / (es + el); sr = sr[np.isfinite(sr) & (es + el > 0)]
        res[nm] = dict(language_excess=float(el.mean()), language_sd=float(el.std(ddof=1)), subject_excess=float(es.mean()), subject_sd=float(es.std(ddof=1)), S=float(s), S_sd=float(sr.std(ddof=1)) if len(sr) > 2 else float('nan'), within=float((lang[:, k, 2].mean() + subj[:, k, 2].mean()) / 2))
    return res
def show(name, res):
    print(f"\n{name}\n  {'cut':18s} language gap (SD)   subject gap (SD)    S (SD)")
    for nm, r in res.items(): print(f"  {nm:18s} {r['language_excess']:+.4f} ({r['language_sd']:.4f})   {r['subject_excess']:+.4f} ({r['subject_sd']:.4f})   {r['S']:.2f} ({r['S_sd']:.2f})")
# ------------------------------------------------------------------ known answers: a desk writer with a chosen key
klass = lambda o: 'none' if not o else 'tall' if any(x in TALLS for x in U(o)) else 'bench'; grp = lambda g: g if g in ('y', 'n') else 'l or r' if g in ('l', 'r') else 'other'
def share(counter, k):
    tot = sum(counter.values()); it = sorted(counter.items(), key=lambda x: (-x[1], x[0])); q = [(c * k / tot, a) for a, c in it]; n = {a: int(x) for x, a in q}; left = k - sum(n.values())
    for x, a in sorted(q, key=lambda t: -(t[0] - int(t[0])))[:left]: n[a] += 1
    return [a for a, _ in it for _ in range(n[a])]
def leaves(pages):
    obs = []
    for pg in pages:
        for ln in pg['lines']:
            prev = None
            for j, w in enumerate(ln['vords']): s, o, e = parse(w); obs.append(dict(s=s, o=o, e=e, row=('paragraph start' if ln['pf'] else 'line start') if j == 0 else prev, first=j == 0, prev=prev)); prev = U(w)[-1]
    OC = collections.Counter(x['o'] for x in obs if x['e']); OPEN = [o for o, _ in OC.most_common(14)]; good = [x for x in obs if x['e'] and x['o'] in OPEN]
    LAST = [g for g, _ in collections.Counter(x['prev'] for x in good if x['prev']).most_common(8)]; rowof = lambda r: r if r in ('paragraph start', 'line start') or r in LAST else 'other'
    L2 = collections.defaultdict(collections.Counter); L3 = collections.defaultdict(collections.Counter); LE = collections.defaultdict(collections.Counter); TAKES = collections.defaultdict(collections.Counter)
    for x in good: L2[rowof(x['row'])].update([x['o']]); L2['general'].update([x['o']]); L3[(('first',) if x['first'] else ('in', grp(x['prev']))) + (klass(x['o']),)].update([x['s']]); LE[rowof(x['row'])].update([x['e']]); LE['general'].update([x['e']]); TAKES[x['e']].update([x['o']])
    EC = collections.Counter(x['e'] for x in good if parse(x['e']) == ('', '', x['e'])); FC = collections.Counter(x['s'] + x['o'] for x in obs if x['e'] and x['s'] + x['o'])   # every front seen, not only the fourteen commonest openings (fix of 19:23, before any held-out figure)
    return dict(OPEN=OPEN, rowof=rowof, L2={r: share(c, 5) for r, c in L2.items()}, L3={r: share(c, 6) for r, c in L3.items()}, LE={r: share(c, 12) for r, c in LE.items()}, TAKES=TAKES, EC=EC, FC=FC)
def write(LV, layout, content, KEY, rnd, where):
    """where = 'ending': the key gives the ending, the scribe's leaves give opening and start.   where = 'front': the key gives start+opening, the scribe's leaf gives the ending by what was just written."""
    out = []; die = lambda k: rnd.randint(1, k)
    for pg, items in zip(layout, content):
        it = iter(items); lines = []
        for ln in pg['lines']:
            vs = []; prev = None
            for j in range(len(ln['vords'])):
                c = next(it); row = ('paragraph start' if ln['pf'] else 'line start') if j == 0 else LV['rowof'](prev)
                if where == 'ending':
                    e = KEY[c]; cells = LV['L2'].get(row) or LV['L2']['general']; o = cells[die(5) - 1]; tk = LV['TAKES'].get(e)
                    if tk and o not in tk: o = next((x for x in cells if x in tk), None) or tk.most_common(1)[0][0]
                    c3 = LV['L3'].get((('first',) if j == 0 else ('in', grp(prev))) + (klass(o),)) or ['']; s = c3[die(6) - 1]
                    if not o and s and parse(s + e) != (s, '', e): s = ''
                    w = s + o + e
                else: cells = LV['LE'].get(row) or LV['LE']['general']; w = KEY[c] + cells[die(12) - 1]
                vs.append(w); prev = U(w)[-1]
            lines.append(dict(pf=ln['pf'], vords=vs))
        out.append(dict(source=pg['source'], lines=lines))
    return out
def world(G, seed, where, shared):
    """three texts: scribe 1 on subject X (as HA), scribe 2 on subject X (as HB), scribe 2 on subject Y (as BB)"""
    rnd = random.Random(seed); ITEMS = [e[0] for d in ('AB', 'BA') for pg in pickle.load(open(f'work/T45/content_{d}_20261222.pkl', 'rb'))['PAGES'] for e in pg['entries']]; use = collections.Counter(ITEMS); props = [c for c, _ in use.most_common()]
    wX = [4.0 if c.split('/')[0] in ('part', 'prep') else 1.0 for c in ITEMS]; wY = [1.0 if c.split('/')[0] in ('part', 'prep') else 4.0 for c in ITEMS]
    def content(layout, wt): return [rnd.choices(ITEMS, weights=wt, k=sum(len(l['vords']) for l in pg['lines'])) for pg in layout]
    L1, L2 = leaves(G['HA']), leaves(G['HB']); pool = (L1['EC'] + L2['EC']) if where == 'ending' else (L1['FC'] + L2['FC']); signs = [x for x, _ in pool.most_common(len(props))]; assert len(signs) >= 60, len(signs); signs = (signs * 2)[:len(props)]   # if fewer signs than items, the rarest items share signs
    K1 = dict(zip(props, signs)); perm = signs[:]; rnd.shuffle(perm); K2 = K1 if shared else dict(zip(props, perm))
    return dict(HA=write(L1, G['HA'], content(G['HA'], wX), K1, rnd, where), HB=write(L2, G['HB'], content(G['HB'], wX), K2, rnd, where), BB=write(L2, G['BB'], content(G['BB'], wY), K2, rnd, where))
def run(T, n, R=200, seed=0): return table(excess(T['HA'], T['HB'], n, R, seed), excess(T['HB'], T['BB'], n, R, seed + 1))
def verdict(res):
    """the repaired rule of 19:23: a cut counts only if it carries at least half of the whole vord's subject excess"""
    whole = res['whole vord']['subject_excess']; cnt = [k for k, r in res.items() if k != 'whole vord' and r['subject_excess'] >= 0.5 * whole and r['subject_excess'] > 2 * r['subject_sd']]
    cand = [k for k in cnt if res[k]['S'] >= 0.67]; return dict(counting=cnt, candidates=cand, verdict='CANDIDATE' if cand else 'DEAD' if all(res[k]['S'] <= 0.50 for k in cnt) else 'PARTIAL', S={k: round(res[k]['S'], 2) for k in cnt})
# ------------------------------------------------------------------ stages
G, HD = groups(); size = lambda g: sum(len(l['vords']) for p in g for l in p['lines']); N = 1000
if STAGE == 'data':
    info = {k: dict(pages=len(v), vords=size(v), folios=[p['source'] for p in v][:60]) for k, v in G.items()}; json.dump(info, open(W + 'groups.json', 'w'), indent=1)
    for k, v in info.items(): print(k, v['pages'], 'pages', v['vords'], 'vords', v['folios'][:6], '...')
    print('header fields', sorted({k for h in HD.values() for k in h}), '| quires of hand-1 herbal A pages', sorted(collections.Counter(HD[p['source']].get('$Q') for p in G['HA_all']).items()))
elif STAGE in ('dev', 'held'):
    seeds = (1, 2, 3) if STAGE == 'dev' else (11, 12, 13); where = 'ending' if STAGE == 'dev' else 'front'; out = {}
    for shared in (True, False):
        for sd in seeds: nm = f"{'ONE KEY' if shared else 'TWO KEYS'}, content in the {where}, seed {sd}"; out[nm] = run(world(G, sd, where, shared), N, 100, sd); show(nm, out[nm])
    json.dump(out, open(W + f'{STAGE}.json', 'w'), indent=1)
elif STAGE == 'held2':
    out = {}; ok = 0
    for where in ('ending', 'front'):
        for shared in (True, False):
            for sd in range(21, 27):
                r = run(world(G, sd, where, shared), N, 100, sd); v = verdict(r); front = {'start (reader)', 'opening (reader)', 'first 1', 'first 2'}
                good = (v['verdict'] == 'CANDIDATE' and all((c in front) == (where == 'front') for c in v['candidates'])) if shared else v['verdict'] == 'DEAD'; ok += good
                out[f"{'ONE KEY' if shared else 'TWO KEYS'}, key in the {where}, seed {sd}"] = dict(table=r, **v, as_it_should=bool(good)); print(f"{'ONE KEY ' if shared else 'TWO KEYS'} key in the {where:6s} seed {sd}: {v['verdict']:9s} candidates {v['candidates']} S of counting cuts {v['S']} {'ok' if good else 'WRONG'}")
    print('as it should be:', ok, 'of 24'); json.dump(out, open(W + 'held2.json', 'w'), indent=1)
elif STAGE == 'real':
    out = {'PRIMARY: language = HA against HB (herbal); subject = HB against BB (hand 2)': run(G, N, 300, 0)}
    out['SECOND SUBJECT GAP, hand 1: herbal A against pharma A (language gap as primary)'] = table(excess(G['HA'], G['HB'], N, 300, 0), excess(G['HA_all'], G['PA'], N, 300, 5))
    out['ALL hand-1 herbal A pages for the language gap'] = table(excess(G['HA_all'], G['HB'], N, 300, 7), excess(G['HB'], G['BB'], N, 300, 1))
    [show(k, v) for k, v in out.items()]; V = {k: verdict(v) for k, v in out.items()}; [print(k[:60], '->', v) for k, v in V.items()]; json.dump(dict(tables=out, verdicts=V), open(W + 'real.json', 'w'), indent=1)
elif STAGE == 'plant':
    # plant a shared key into the real pages: a share f of vords gets its ending replaced by the ending the ONE KEY gives to an item of the page's subject
    rnd = random.Random(99); T0 = world(G, 21, 'ending', True); ends = {k: [parse(w)[2] for p in T0[k] for l in p['lines'] for w in l['vords']] for k in T0}; out = {}
    for f in (0.2, 0.4, 0.6, 0.8, 1.0):   # the unplanted pages are opened only in stage 'real'
        T = {}
        for k in ('HA', 'HB', 'BB'):
            T[k] = []
            for pg in G[k]:
                lines = []
                for ln in pg['lines']:
                    vs = []
                    for w in ln['vords']:
                        if rnd.random() < f: s, o, e = parse(w); w = s + o + rnd.choice(ends[k])
                        vs.append(w)
                    lines.append(dict(pf=ln['pf'], vords=vs))
                T[k].append(dict(source=pg['source'], lines=lines))
        out[str(f)] = run(T, N, 100, int(f * 10)); r = out[str(f)]['ending (reader)']; r2 = out[str(f)]['last 2']; v = verdict(out[str(f)]); print(f"planted share {f:.1f}: {v['verdict']:9s} candidates {v['candidates']} |", end=' '); print(f"ending (reader) language {r['language_excess']:+.4f} subject {r['subject_excess']:+.4f} S {r['S']:.2f} | last 2: S {r2['S']:.2f}")
    json.dump(out, open(W + 'plant.json', 'w'), indent=1)
