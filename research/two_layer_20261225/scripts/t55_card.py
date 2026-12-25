"""T55: one fixed plain yardstick; desk version and Naibbe against ZL3b paragraph text. Fresh code."""
import sys, re, math, pickle, random, collections, numpy as np
sys.path.insert(0, '/home/claude/fresh_20261223/scripts')
from t52_zl3b import parse
from t51_data import glyphs
BD = '/home/claude/up_BUILD_TEXTS/build_texts/'; rnd = random.Random(6010)
def mi(pairs):
    n = len(pairs); c = collections.Counter(pairs); a = collections.Counter(x for x, _ in pairs); b = collections.Counter(y for _, y in pairs)
    return sum(v / n * math.log2(v * n / (a[x] * b[y])) for (x, y), v in c.items()) if n else 0.0
def links(P):
    L = [ln for pg in P for ln in pg]
    j = [(glyphs(a)[-1], glyphs(b)[0]) for ln in L for a, b in zip(ln, ln[1:])]
    p = [(glyphs(w)[0], 'F' if i == 0 else ('L' if i == len(ln) - 1 else 'M')) for ln in L if len(ln) >= 3 for i, w in enumerate(ln)]
    return mi(j), mi(p)
def card(P):
    J, Q = links(P); S = [links([[rnd.sample(ln, len(ln)) for ln in pg] for pg in P]) for _ in range(30)]
    t = [w for pg in P for ln in pg for w in ln]; c = collections.Counter(t); x = np.array([len(w) for w in t], float)
    return np.array([J - np.mean([s[0] for s in S]), Q - np.mean([s[1] for s in S]), len(c) / len(t), sum(v == 1 for v in c.values()) / len(c), x.mean(), np.corrcoef(x[:-1], x[1:])[0, 1]])
def build(tag):
    P, names = [], []
    for ln in open(BD + f'T41__build_{tag}.txt', encoding='utf-8', errors='replace'):
        m = re.match(r'== page \d+ \| source: (\S+)', ln)
        if m: names.append(m.group(1)); P.append([]); continue
        if P:
            ws = [w for w in ln.split() if re.fullmatch(r'[a-z]+', w)]
            if ws: P[-1].append(ws)
    return names, P
def real(pages, fol):
    return [[[p for seg in lo['segs'] for w in seg for p in w.split(',') if p] for lo in pages[f]['loci'] if lo['type'] == 'P'] for f in fol]
if __name__ == '__main__':
    pages = parse(); R = {}; ROWS = ['join', 'line', 'types', 'one-offs', 'length', 'pairing']
    lo = np.array([0.5, 0.5, 0.75, 0.75, 0.9, 0.5]); hi = np.array([1.5, 1.5, 1.25, 1.25, 1.1, 1.5])
    fol = {h: [f for f in build(f'k{h}_0')[0] if f != 'f66r'] for h in ('ab', 'ba')}
    ref = {h: card(real(pages, fol[h])) for h in fol}
    for h in fol: print(f"manuscript, pages of {h} ({len(fol[h])}):", dict(zip(ROWS, ref[h].round(3))))
    oth = {'ab': ref['ba'] / ref['ab'], 'ba': ref['ab'] / ref['ba']}
    print('real other half / this half:', {h: oth[h].round(2).tolist() for h in oth}, 'rows held', int(((oth['ab'] >= lo) & (oth['ab'] <= hi) & (oth['ba'] >= lo) & (oth['ba'] <= hi)).sum()))
    for name, pre in (('DESK', 'k'), ('V9 from halves', 'h'), ('Naibbe Nat. Hist.', 'n'), ('Naibbe Caesar', 'c')):
        out = {}
        for h in fol:
            rows = []
            for i in range(5):
                names, P = build(f'{pre}{h}_{i}'); kn = build(f'k{h}_0')[0]; assert len(P) == len(kn)
                rows.append(card([pg for f, pg in zip(kn, P) if f != 'f66r']) / ref[h])
            out[h] = np.mean(rows, 0)
        ok = (out['ab'] >= lo) & (out['ab'] <= hi) & (out['ba'] >= lo) & (out['ba'] <= hi)
        R[name] = dict(ratio=out, held=ok.tolist()); print(f"{name:18s} build/manuscript ab {out['ab'].round(2).tolist()} ba {out['ba'].round(2).tolist()} | held: {[r for r, k in zip(ROWS, ok) if k]} ({int(ok.sum())} of 6)", flush=True)
    pickle.dump(dict(ref=ref, R=R, rows=ROWS), open('/home/claude/fresh_20261223/work/t55_card.pkl', 'wb'))
