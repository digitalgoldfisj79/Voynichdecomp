"""T20 bounds (registered after the real run): the start-by-page result with the WHOLE rest of the vord held fixed, without the 'other' class, class by class, and on page halves.
Usage: python3 -I s130_start_bounds.py"""
import sys, re, json, pickle, collections, numpy as np
src = open('scripts/s129_start_page.py').read().split("\nres = {}\nif MODE in ('dev', 'heldout'):")[0] + "\n" + open('scripts/s129_start_page.py').read().split("json.dump(res, open(OUT, 'w'), indent=1)\n")[0].split("    for s in seeds:")[1].split("def vms_rows():")[1].join(["def vms_rows_():", ""]).split("if MODE == 'power':")[0]
keep = sys.argv; sys.argv = ['s129', 'none']; ns = {}; exec(compile(src, 's129_head', 'exec'), ns); sys.argv = keep
load, U, cls, pc, code, cmi, readouts, plant, TALL, built_pages = (ns[k] for k in ('load', 'U', 'cls', 'pc', 'code', 'cmi', 'readouts', 'plant', 'TALL', 'built_pages'))
def toks2(pages, P):
    R = []
    for i, (name, lines) in enumerate(pages):
        leaf = int(re.match(r'f(\d+)', name).group(1))
        for pfl, ws in lines:
            n = len(ws); prev = '^'
            for j, w in enumerate(ws):
                if not re.fullmatch(r'[a-z]+', w): prev = '^'; continue
                pf = pfl and j == 0; p = P(w, pf); u = U(w)
                if p is not None:
                    g = TALL.get(p['G'], p['G']); x = ('G' + g) if g else 'B' if p['B'] else 'E' + U(p['L'] + p['E'])[0]
                    R.append((i, leaf, cls(p['D']), x, 'pf' if pf else 'lf' if j == 0 else 'll' if j == n - 1 else 'in', pc(prev), u[0], x[0], w[len(p['cap']) + len(p['D']):]))
                prev = u[-1]
    return R
def fixed(R, rs):
    pg = code([r[0] for r in R]); C = code([r[2] for r in R]); return dict(A3=cmi(C, code([r[8] for r in R], [r[4] for r in R]), pg, rs), B3=cmi(C, code([r[1] for r in R], [r[8] for r in R]), pg, rs))
res = {}; m = load(20261222, full=False); R = toks2([(f, [(ln['pf'], ln['words']) for ln in pg]) for f, pg in m['REAL']], m['parse_lead']); names = [f for f, _ in m['REAL']]
rest = collections.Counter(r[8] for r in R); pages_of = collections.defaultdict(set)
for r in R: pages_of[r[8]].add(r[0])
print('herbal A: vords', len(R), '| different rests of vord', len(rest), '| share of vords whose rest occurs on two or more pages', round(sum(1 for r in R if len(pages_of[r[8]]) > 1) / len(R), 3))
for s in (20261222, 1, 2, 3, 4):
    b = load(s); res[f'built negative seed {s}'] = fixed(toks2(built_pages(b), b['parse_key']), np.random.default_rng(20261800 + s)); print('built negative', s, {k: (v['excess'], v['z']) for k, v in res[f'built negative seed {s}'].items()}, flush=True)
rg = np.random.default_rng(20261810)
for tau in (0.0, 0.5):
    z = [fixed(plant(R, tau, 'page', rg), np.random.default_rng(20261820 + d)) for d in range(10)]; res[f'herbal A inventory, page taste {tau}'] = dict(A3_found=sum(x['A3']['z'] >= 3 for x in z) / 10, B3_found=sum(x['B3']['z'] >= 3 for x in z) / 10, A3_excess=round(float(np.mean([x['A3']['excess'] for x in z])), 4), B3_excess=round(float(np.mean([x['B3']['excess'] for x in z])), 4), A3_z=round(float(np.mean([x['A3']['z'] for x in z])), 1), B3_z=round(float(np.mean([x['B3']['z'] for x in z])), 1)); print('planted', tau, res[f'herbal A inventory, page taste {tau}'], flush=True)
rs = np.random.default_rng(20261830); res['herbal A, whole rest fixed'] = fixed(R, rs); print('HERBAL A whole rest fixed', res['herbal A, whole rest fixed'])
R1 = [r for r in R if r[2] != 'x']; res['B1 without the other class'] = {k: v for k, v in readouts(R1, rs, which=('A', 'A2', 'B')).items()}; res['B1 without the other class'].update(fixed(R1, rs)); print('B1', {k: (v['excess'], v['z']) for k, v in res['B1 without the other class'].items() if isinstance(v, dict)})
for c in ('-', 'd', 'o', 'qo', 'y', 's', 'b', 'x'):
    Rc = [(r[0], r[1], 'yes' if r[2] == c else 'no') + r[3:] for r in R]; o = readouts(Rc, rs, which=('A', 'B')); res[f'B2 class {c} against the rest'] = o; print('B2', c, 'share', round(sum(r[2] == c for r in R) / len(R), 3), {k: (o[k]['excess'], o[k]['z']) for k in ('A', 'B')})
for nm, par in (('odd pages', 1), ('even pages', 0)):
    Rh = [r for r in R if r[0] % 2 == par]; o = readouts(Rh, rs, which=('A', 'A2')); res[f'B4 {nm} (counting from 0)'] = o; print('B4', nm, {k: (o[k]['excess'], o[k]['z']) for k in ('A', 'A2')})
try:
    sc = pickle.load(open('work/s76_breaks.pkl', 'rb'))['scribes']; res['B5 hands'] = dict(collections.Counter(str(sc.get(f)) for f in names)); print('B5 hands of the 86 pages', res['B5 hands'])
except Exception as e: print('B5 hands not available:', repr(e)[:120])
json.dump(res, open('work/s130_bounds.json', 'w'), indent=1, default=str)
