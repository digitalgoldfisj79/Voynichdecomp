"""T56: the exported desk builds with one extra step (the next property's ending may be written onto the vord). Emulation, fresh code."""
import sys, re, pickle, random, numpy as np
sys.path.insert(0, '/home/claude/fresh_20261223/scripts')
from t52_zl3b import parse
from t55_card import card, real, build, BD
ROWS = ['join', 'line', 'types', 'one-offs', 'length', 'pairing']
lo = np.array([0.5, 0.5, 0.75, 0.75, 0.9, 0.5]); hi = np.array([1.5, 1.5, 1.25, 1.25, 1.1, 1.5])
def key(tag):
    return dict(l.rstrip('\n').split('\t') for l in open(BD + f'T41__build_{tag}.key.txt', encoding='utf-8') if l.count('\t') == 1 and '/' in l.split('\t')[0])
def said(tag):
    P = []
    for ln in open(BD + f'T41__build_{tag}.said.txt', encoding='utf-8', errors='replace'):
        if re.match(r'== page \d+', ln): P.append([]); continue
        if P and ' ' in ln.strip() or (P and '/' in ln):
            it = [x.strip() for x in ln.lstrip('= ').split(' | ') if x.strip()]
            if it: P[-1].append(it)
    return P
def marked(K):
    E = set(K.values())
    def ways(t): return sum(1 for i in range(1, len(t)) if t[:i] in E and t[i:] in E)
    return {e for e in E if all((x + e) not in E and ways(x + e) == 1 for x in E)}
def fuse(P, S, K, M, k, rng):
    out, n, f, bad, endok = [], 0, 0, 0, 0
    for pg, sg in zip(P, S):
        q = []
        for ln, sl in zip(pg, sg):
            if len(ln) != len(sl): bad += 1; q.append(list(ln)); n += len(ln); continue
            new, j = [], 0
            while j < len(ln):
                w = ln[j]; n += 1; endok += w.endswith(K.get(sl[j], '\0'))
                if j + 1 < len(ln) and rng.randint(1, 6) <= k and K.get(sl[j + 1]) in M and w.endswith(K.get(sl[j], '\0')):
                    w = w + K[sl[j + 1]]; f += 1; n += 1; j += 1
                new.append(w); j += 1
            q.append(new)
        out.append(q)
    return out, dict(vords_in=n, joined=f, misaligned_lines=bad, end_in_key=endok)
if __name__ == '__main__':
    pages = parse(); rng = random.Random(6111); R = {}
    fol = {h: [f for f in build(f'k{h}_0')[0] if f != 'f66r'] for h in ('ab', 'ba')}; ref = {h: card(real(pages, fol[h])) for h in fol}
    def score(k, draws):
        out, info = {}, []
        for h in fol:
            rows = []
            for i in draws:
                names, P = build(f'k{h}_{i}'); S = said(f'k{h}_{i}'); K = key(f'k{h}_{i}'); M = marked(K)
                Q, d = fuse(P, S, K, M, k, rng) if k else (P, dict(vords_in=sum(len(l) for p in P for l in p), joined=0, misaligned_lines=0, end_in_key=0)); d.update(endings=len(set(K.values())), marked=len(M)); info.append(d)
                rows.append(card([pg for f, pg in zip(names, Q) if f != 'f66r']) / ref[h])
            out[h] = np.mean(rows, 0)
        ok = (out['ab'] >= lo) & (out['ab'] <= hi) & (out['ba'] >= lo) & (out['ba'] <= hi)
        rate = sum(d['joined'] for d in info) / max(1, sum(d['vords_in'] for d in info))
        return out, ok, rate, info
    best = None
    for k in (0, 1, 2, 3):
        out, ok, rate, info = score(k, (0, 1)); R[('dev', k)] = (out, ok.tolist(), rate)
        print(f"DEV k={k}: ab {out['ab'].round(2).tolist()} ba {out['ba'].round(2).tolist()} held {[r for r, x in zip(ROWS, ok) if x]} | joined {rate:.1%} | endings {info[0]['endings']} marked {info[0]['marked']} misaligned lines {sum(d['misaligned_lines'] for d in info)} end-in-key {sum(d['end_in_key'] for d in info)}", flush=True)
        if k and best is None and ok[2] and ok[3] and ok[4]: best = k
    if best is None: best = max((1, 2, 3), key=lambda k: sum(R[('dev', k)][1]))
    out, ok, rate, info = score(best, (2, 3, 4)); R['held'] = (best, out, ok.tolist(), rate)
    print(f"HELD OUT k={best}: ab {out['ab'].round(2).tolist()} ba {out['ba'].round(2).tolist()} held {[r for r, x in zip(ROWS, ok) if x]} ({int(ok.sum())} of 6) | joined {rate:.1%}")
    pickle.dump(R, open('/home/claude/fresh_20261223/work/t56_two_in_one.pkl', 'wb'))
