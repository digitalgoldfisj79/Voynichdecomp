"""T5-A Phase 1 (KNOWN ANSWERS ONLY, Voynich arrangement sealed): does the frozen T4 statistic give a false positive on text whose
only line structure is "written until the line is full", and which null removes it without removing real records?
Nulls compared on every text:  N0 piece null (T4) | N1 piece null + line length in thirds | N3 piece null + exact vord length |
N2(b) WIDTH dealer: frames kept, every line kept near its own width, strength b (larger = tighter).
Usage: python3 -I s45_width_dev.py dev|heldout OUTJSONL"""
import sys, re, json, random, pickle, importlib.util
import numpy as np
MODE, OUT = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location('H', 'scripts/s43_linehabit.py'); H = importlib.util.module_from_spec(spec); spec.loader.exec_module(H)
L, S = H.L, H.S
sys.argv = [sys.argv[0], '/dev/null']; spec = importlib.util.spec_from_file_location('PW', 'scripts/s36_record_power.py'); PW = importlib.util.module_from_spec(spec); spec.loader.exec_module(PW)
BW = (0.125, 0.25, 0.5, 1.0)
def width_fill(flat, rows):
    """Greedy line filling: each line takes vords from the stream, in stream order, until the next one would not fit its width."""
    mlen = float(np.mean([len(w) for w in flat])); pages, cur, last, i = [], [], None, 0
    for pg, n in rows:
        if i >= len(flat): break
        w = n * (mlen + 1) - 1; line = [flat[i]]; used = len(flat[i]); i += 1
        while i < len(flat) and used + 1 + len(flat[i]) <= w: used += 1 + len(flat[i]); line.append(flat[i]); i += 1
        if pg != last and cur: pages.append(cur); cur = []
        cur.append(line); last = pg
    if cur: pages.append(cur)
    return pages
def count_fill(flat, rows):
    pages, cur, last, i = [], [], None, 0
    for pg, n in rows:
        if i + n > len(flat): break
        if pg != last and cur: pages.append(cur); cur = []
        cur.append(flat[i:i + n]); i += n; last = pg
    if cur: pages.append(cur)
    return pages
def stream(path): return [w for l in open(path) for w in l.split()]
def measure(cls, name, pages, seed):
    rng = np.random.default_rng(seed); P = H.Prep(pages, nextline=False); N0 = P.null(rng, 600)
    th, _ = H.thirds_of_length(pages); P1 = H.Prep(pages, line_class=th, nextline=False); N1 = P1.null(rng, 600)
    P3 = H.Prep(pages, nextline=False, tclass=len); N3 = P3.null(rng, 600)
    r = dict(cls=cls, name=name, mode=MODE, tokens=P.n, types=P.T, lines=len(P.lines), movable=round(P.movable, 3), real=N0['real'].tolist(), N0_z=np.round(N0['z'], 2).tolist(), N0_p=np.round(N0['p'], 4).tolist(),
             N1_z=np.round(N1['z'], 2).tolist(), N1_movable=round(P1.movable, 3), N3_z=np.round(N3['z'], 2).tolist(), N3_movable=round(P3.movable, 3), N2={})
    for bw in BW:
        w = P.width_null(bw, rng); r['N2'][str(bw)] = dict(z=np.round(w['resid_z'], 2).tolist(), p=np.round(w['resid_p'], 4).tolist(), rms=round(w['rms_dev'], 2), moved=round(w['moved'], 3))
    n0moved = float(np.mean([(P.draw(rng) != P.tok).mean() for _ in range(20)])); r['N0_moved'] = round(n0moved, 3)
    print(f"{cls:5s} {name:58s} tok {P.n:5d} | N0 z{N0['z'][0]:+5.1f}{N0['z'][1]:+5.1f} | N1 z{N1['z'][0]:+5.1f}{N1['z'][1]:+5.1f} | N3 z{N3['z'][0]:+5.1f}{N3['z'][1]:+5.1f} mov {P3.movable:.2f} | N2 " +
          ' | '.join(f"b{bw}: z{r['N2'][str(bw)]['z'][0]:+5.1f}{r['N2'][str(bw)]['z'][1]:+5.1f} rms {r['N2'][str(bw)]['rms']:.1f} mv {r['N2'][str(bw)]['moved']:.2f}" for bw in BW) + f" | N0 mv {n0moved:.2f}", flush=True)
    return r
def texts():
    cal = json.load(open('work/timm_bathing/bathing_calibration.json')); brows = [(p, n) for p, n in cal['rows']][:792]; tm = L.template(); hrows = [(pi, n) for pi, p in enumerate(tm) for n in p]
    dev = MODE == 'dev'; fs = 20263501 if dev else 20263511; forms = L.chain_forms(12000, fs); rng = random.Random(20264600 if dev else 20264700); reg = S.register_lines()
    half = reg[:len(reg) // 2] if dev else reg[len(reg) // 2:]; A = S.paginate(half); voc = S.ts_types(f"work/timm_bathing/bathing_selfcite_seed{1 if dev else 4}.txt"); T = []
    bs = (1, 2, 3) if dev else (4, 5, 6); hs = (1, 2) if dev else (6, 7)
    for k in bs:
        fl = stream(f'work/timm_bathing/bathing_selfcite_seed{k}.txt'); T.append(('JUST', f'generator bathing-tuned s{k}, lines filled to width', width_fill(fl, brows))); T.append(('GEN', f'generator bathing-tuned s{k}, count template', count_fill(fl, brows)))
    for k in hs:
        fl = stream(f'work/timm_herbal/herbal_selfcite_seed{k}.txt'); T.append(('JUST', f'generator herbal-tuned s{k}, lines filled to width', width_fill(fl, hrows)))
    regg = S.rank_pages(A, voc, forms); fl = [w for p in regg for ln in p for w in ln]; rng.shuffle(fl); T.append(('JUST', 'register vords in random order, lines filled to width', width_fill(fl, brows)))
    gart = pickle.load(open('work/german_tokens.pkl', 'rb'))['gart']; off = 50000 if dev else 90000; pr = L.code(gart[off:off + 7000], forms)
    T.append(('PROSE', 'Gart prose in code, lines filled to width', width_fill(pr, brows))); T.append(('PROSE', 'Gart prose in code, count template', count_fill(pr, brows)))
    T.append(('REC', 'register, graded code (own lines)', regg)); T.append(('REC', 'register, arbitrary code (own lines)', S.code_pages(A, forms)))
    T.append(('REC', 'remedy keywords 3 per line, graded code', S.rank_pages(S.remedy_pages('free', 3, rng) if dev else S.pa_pages('free', rng), voc, forms)))
    base = width_fill(stream(f'work/timm_bathing/bathing_selfcite_seed{bs[0]}.txt'), brows)
    for lam in (0.4, 1.0): T.append(('MIX', f'width-filled generator s{bs[0]} with register planted on {int(lam * 100)}% of pages', PW.plant(base, lam, random.Random(rng.randrange(10 ** 9)), 'register')))
    T.append(('NEG', 'register graded, shuffled within the page', S.shuffle_pages(regg, rng)))
    return T
if __name__ == '__main__':
    with open(OUT, 'w') as fh:
        for k, (cls, name, pages) in enumerate(texts()): fh.write(json.dumps(measure(cls, name, pages, (20264610 if MODE == 'dev' else 20264710) + k)) + '\n'); fh.flush()
