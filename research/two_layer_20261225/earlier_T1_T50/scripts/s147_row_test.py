"""T26 ROW TEST: do lines behave as rows with columns of fixed kinds?
Kind codings: K (how the body opens, T25 reading rule), F (first glyph unit), L (last glyph unit).
R1  interior vords (not first, not last; lines of 5+): information between kind and role SECOND/EARLY/MIDDLE/LATE/PENULT, above interior shuffles within the line.
R1b deep interior (also not second, not penultimate; lines of 7+): kind against count from the line start (3rd..6th, later);  R1c: against count from the line end.
R2  neighbouring lines on a page: agreement of kind at the same count from the start minus agreement one place aside (interior only), above interior shuffles.
Usage: python3 -I s147_row_test.py MODE     MODE = dev | heldout | power | real"""
import sys, re, json, pickle, collections, numpy as np
MODE = sys.argv[1]; NSH = 300; UNIT = re.compile(r'c[ktpf]h|ch|sh|[a-z]'); U = lambda w: UNIT.findall(w); GAL = {'k', 't', 'p', 'f'}; FUSED = {'ckh': 'k', 'cth': 't', 'cph': 'p', 'cfh': 'f'}; BENCH = {'ch', 'sh'}; TALL = {'p': 't', 'f': 'k'}
RULE = pickle.load(open('work/T26_rule.pkl', 'rb')); SG = set(RULE['SIGNS']); MX = max(len(U(s)) for s in SG); LD = sorted((U(l) for l in RULE['LEADERS']), key=len, reverse=True); MARK = lambda x: x in GAL or x in FUSED or x in BENCH
def kindK(w, pf):
    u = U(w)
    if pf and len(u) > 1 and u[0] in GAL: u = u[1:]
    def body(u):
        for k in range(min(len(u), MX), 0, -1):
            if ''.join(u[-k:]) in SG: break
        else: return None
        e = u[-k:]; rest = u[:-k]; ld = []; b2 = g = b1 = ''
        for l in LD:
            if len(rest) >= len(l) and rest[-len(l):] == l: ld = l; rest = rest[:-len(l)]; break
        if rest and rest[-1] in BENCH: b2 = rest.pop()
        if rest and rest[-1] in GAL: g = rest.pop()
        elif not b2 and rest and rest[-1] in FUSED: g = FUSED[rest.pop()]; b2 = 'ch'
        if g:
            if rest and rest[-1] in BENCH: b1 = rest.pop()
            elif len(rest) >= 2 and rest[-1] == 'o' and rest[-2] in BENCH: rest.pop(); b1 = rest.pop()
        return ('B' if b1 else 'T' + TALL.get(g, g) if g else 'B' if b2 else 'E' + (ld + e)[0]), rest
    r = body(list(u))
    if r is None: return 'X'
    k, rest = r
    if any(MARK(x) for x in rest):
        r2 = body(rest)
        if r2 is None or r2[0][0] == 'E': return 'X'
        k = r2[0]
    return k
CODERS = dict(K=kindK, F=lambda w, pf: U(w)[0], L=lambda w, pf: U(w)[-1])
def mi(a, b, ka, kb):
    j = np.bincount(a * kb + b, minlength=ka * kb).reshape(ka, kb).astype(float); n = j.sum()
    if n == 0: return 0.0
    p = j / n; pa = p.sum(1, keepdims=True); pb = p.sum(0, keepdims=True); m = p > 0; return float((p[m] * np.log2(p[m] / (pa @ pb)[m])).sum())
def roles5(n):                                                                   # roles of interior indices 1..n-2: 0 SECOND, 4 PENULT, 1/2/3 EARLY/MIDDLE/LATE
    r = np.zeros(n, dtype=int)
    for i in range(1, n - 1):
        if i == 1: r[i] = 0
        elif i == n - 2: r[i] = 4
        else: m = n - 4; r[i] = 1 + min(2, int(3 * (i - 2) / m))
    return r
def measure(lines, coder, rg, nsh=NSH):
    """lines: (page, pf, [vords]) in manuscript order"""
    lab = {}; L = [(pg, np.array([lab.setdefault(coder(w, pf and j == 0), len(lab)) for j, w in enumerate(ws)], dtype=int)) for pg, pf, ws in lines if len(ws) >= 1]; K = len(lab)
    def calc(L):
        a1, r1, ab, rb, rc = [], [], [], [], []; same = off = ns = no = 0
        for i, (pg, x) in enumerate(L):
            n = len(x)
            if n >= 5: a1.append(x[1:n - 1]); r1.append(roles5(n)[1:n - 1])
            if n >= 7: ab.append(x[2:n - 2]); rb.append(np.minimum(np.arange(2, n - 2), 6) - 2); rc.append(np.minimum(n - 1 - np.arange(2, n - 2), 6) - 2)
            if i + 1 < len(L) and L[i + 1][0] == pg and n >= 5 and len(L[i + 1][1]) >= 5:
                y = L[i + 1][1]; m = min(n, len(y)) - 1
                if m > 1:
                    same += int((x[1:m] == y[1:m]).sum()); ns += m - 1
                    if m > 2: off += int((x[1:m - 1] == y[2:m]).sum()) + int((x[2:m] == y[1:m - 1]).sum()); no += 2 * (m - 2)
        A1, R1_ = np.concatenate(a1), np.concatenate(r1); out = dict(R1=mi(A1, R1_, K, 5), n1=len(A1))
        if ab: AB = np.concatenate(ab); out.update(R1b=mi(AB, np.concatenate(rb), K, 5), R1c=mi(AB, np.concatenate(rc), K, 5), nb=len(AB))
        else: out.update(R1b=0.0, R1c=0.0, nb=0)
        out.update(R2=(same / max(ns, 1)) - (off / max(no, 1)), same=same / max(ns, 1), n2=ns); return out
    obs = calc(L); nl = collections.defaultdict(list)
    for _ in range(nsh):
        S = []
        for pg, x in L:
            y = x.copy(); n = len(y)
            if n >= 4: y[1:n - 1] = rg.permutation(y[1:n - 1])
            S.append((pg, y))
        c = calc(S)
        for k in ('R1', 'R2'): nl[k].append(c[k])
        S = []
        for pg, x in L:
            y = x.copy(); n = len(y)
            if n >= 7: y[2:n - 2] = rg.permutation(y[2:n - 2])
            S.append((pg, y))
        c = calc(S)
        for k in ('R1b', 'R1c'): nl[k].append(c[k])
    res = dict(n1=obs['n1'], nb=obs['nb'], n2=obs['n2'], same=round(obs['same'], 4), kinds=K)
    for k in ('R1', 'R1b', 'R1c', 'R2'): m, sd = float(np.mean(nl[k])), float(np.std(nl[k], ddof=1)); res[k] = dict(effect=round(obs[k] - m, 5), null_sd=round(sd, 5), z=round((obs[k] - m) / sd, 1) if sd > 0 else 0.0)
    return res
def built(path): B = pickle.load(open(path, 'rb')); return [(i, ln['pf'], list(ln['vords'])) for i, pg in enumerate(B['BUILT']) for ln in pg['lines']]
def herbalA(layer='ZLZB'):
    import importlib.util; keep = sys.argv; sys.argv = ['x', 'none', '/dev/null', '400']; spec = importlib.util.spec_from_file_location('L', 'scripts/s26_order_ladder.py'); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L); sys.argv = keep; S = L.slim()['pages']; hA = L.sections()['herbal A']; out = []
    for f, Ls in S.items():
        if not hA(f): continue
        for r in Ls.values():
            t = (r.get('t') or {}).get(layer)
            if not t: continue
            ws = [w for w in re.split(r'[ .,]+', ((r.get('s') or {}).get(layer) or t)) if re.fullmatch(r'[a-z]+', w)]
            if ws: out.append((f, (r.get('u') or '').startswith('@'), ws))
    return out
def plant(lines, share, rg, coder=kindK):
    """in a share of the lines of five or more, the interior vords are put in one fixed order of kinds (a row with columns); contents of every line are kept"""
    cnt = collections.Counter(coder(w, False) for _, _, ws in lines for w in ws); rank = {k: i for i, (k, _) in enumerate(cnt.most_common())}; out = []
    for pg, pf, ws in lines:
        ws = list(ws)
        if len(ws) >= 5 and rg.random() < share: mid = sorted(ws[1:-1], key=lambda w: rank[coder(w, False)]); ws = [ws[0]] + mid + [ws[-1]]
        out.append((pg, pf, ws))
    return out
def show(tag, r): print(f"{tag:46s} " + ' | '.join(f"{k} {r[k]['effect']:+.4f} ({r[k]['null_sd']:.4f}; {r[k]['z']:+.1f} SD)" for k in ('R1', 'R1b', 'R1c', 'R2')) + f" | n {r['n1']}/{r['nb']}/{r['n2']}", flush=True)
rg = np.random.default_rng(20262600 + dict(dev=0, heldout=1, power=2, real=3)[MODE]); OUT = {}
if MODE in ('dev', 'heldout'):
    SETS = dict(dev=[('POS table rows, parts first', 'T22_build_n2rows_%d', (0, 1, 2)), ('NEG Notation Two, flow', 'T22_build_n2flow_%d', (0, 1, 2)), ('NEG Notation Four B', 'T25_build_n4many_%d', (0, 1, 2))],
                heldout=[('POS table rows, place-blind start', 'T22_build_n2rowsblind_%d', (3, 4)), ('POS table rows, ailments first', 'T22_build_n2ailblind_%d', (0, 1)), ('NEG Notation Four D, ticket by place', 'T25_build_n4place_%d', (3, 4)), ('NEG Notation One, corrected', 'T19_build_late3_%d', (3, 4)), ('NEG Notation Three, fusing and row ends', 'T23_build_n3ends_%d', (3, 4))])[MODE]
    for nm, pat, idx in SETS:
        for i in idx:
            ln = built('work/' + pat % i + '.pkl')
            for cd in ('K', 'F', 'L'): r = measure(ln, CODERS[cd], rg); OUT[f'{nm} draw {i + 1} [{cd}]'] = r; show(f'{nm[:34]} d{i + 1} [{cd}]', r)
    base = built('work/T25_build_n4many_%d.pkl' % (0 if MODE == 'dev' else 4))
    for sh in (0.05, 0.1, 0.2, 0.4, 1.0):
        r = measure(plant(base, sh, rg), kindK, rg); OUT[f'PLANT in Notation Four B, share {sh} [K]'] = r; show(f'PLANT rows in Four B, share {sh} [K]', r)
elif MODE == 'power':
    A = herbalA(); print('herbal A lines', len(A), '| of 5+', sum(len(w) >= 5 for _, _, w in A), '| of 7+', sum(len(w) >= 7 for _, _, w in A))
    for sh in (0.0, 0.05, 0.1, 0.2, 0.4):
        hits = collections.Counter(); zs = collections.defaultdict(list); NP = 20
        for t in range(NP):
            base = [(pg, pf, [ws[0]] + list(rg.permutation(ws[1:-1])) + [ws[-1]] if len(ws) >= 4 else ws) for pg, pf, ws in A]; r = measure(plant(base, sh, rg), kindK, rg, 100)
            for k in ('R1', 'R1b', 'R1c', 'R2'): hits[k] += r[k]['z'] >= 3; zs[k].append(r[k]['z'])
        OUT[f'share {sh}'] = {k: dict(found=hits[k] / NP, median_z=float(np.median(zs[k]))) for k in zs}; print(f'planted share {sh}: found at 3 SD ' + ' | '.join(f"{k} {hits[k] / NP:.2f} (median {np.median(zs[k]):+.1f} SD)" for k in ('R1', 'R1b', 'R1c', 'R2')), flush=True)
elif MODE == 'real':
    for layer in ('ZLZB', 'TTLI'):
        A = herbalA(layer)
        for cd in ('K', 'F', 'L'): r = measure(A, CODERS[cd], rg, 1000); OUT[f'herbal A {layer} [{cd}]'] = r; show(f'herbal A {layer} [{cd}]', r)
json.dump(OUT, open(f'work/s147_{MODE}.json', 'w'), indent=1)
