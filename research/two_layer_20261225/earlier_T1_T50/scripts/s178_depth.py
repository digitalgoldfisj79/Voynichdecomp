"""T30 checks, post hoc and labelled so: (1) do the chain texts carry the join at full strength?  (2) how many places from the line's start must the writer know before the slope comes back?"""
import sys, collections; sys.argv = ['x', 'none']; exec(compile(open('/home/claude/scripts/s177_chain_real.py').read().rsplit("if __name__ ==", 1)[0], 's177', 'exec'), globals())
def join(lines, rg, nsh=60):
    """bits between a vord's last glyph unit and the next vord's first, places 2 to last but one, above shuffles of the followers"""
    a, b = zip(*[(ws[i - 1][-1], ws[i][0]) for _, ws in lines for i in range(1, len(ws) - 1)]); A = np.unique(a, return_inverse=True)[1]; B = np.unique(b, return_inverse=True)[1]
    def mi(x, y): c = np.zeros((A.max() + 1, B.max() + 1)); np.add.at(c, (x, y), 1); p = c / c.sum(); q = p.sum(1, keepdims=True) * p.sum(0, keepdims=True); k = p > 0; return float((p[k] * np.log2(p[k] / q[k])).sum())
    return mi(A, B) - np.mean([mi(A, rg.permutation(B)) for _ in range(nsh)])
class Deep(Chain):
    """chain A, but at the first `d` interior places the writer knows the place: drawn from real vords at that same place after the same last glyph (five or more on other pages, else that place alone)"""
    def __init__(s, lines):
        super().__init__(lines); s.Z = collections.defaultdict(list)
        for pg, ws in lines:
            for i in range(1, len(ws) - 1): s.Z[(i, ws[i - 1][-1])].append((pg, ws[i])); s.Z[(i, None)].append((pg, ws[i]))
    def deep(s, d, rg):
        out = []
        for pg, ws in s.lines:
            n = len(ws); v = [ws[0]]
            for i in range(1, n - 1):
                if i <= d:
                    c = [w for p, w in s.Z[(i, v[-1][-1])] if p != pg]
                    if len(c) < 5: c = [w for p, w in s.Z[(i, None)] if p != pg]
                else: c = s.pool(1, v, i, pg)
                v.append(c[int(rg.integers(len(c)))])
            out.append((pg, v + ([ws[-1]] if n > 1 else [])))
        return out
if __name__ == '__main__':
    OUT = {}
    for lay in ('ZLZB', 'TTLI'):
        L = herbal(lay); rg = np.random.default_rng(5); C = Deep(L); real = slope(L, 9, 1000); j = join(L, rg); jj = [join(C.write(1, rg), rg, 20) for _ in range(40)]; OUT[lay] = dict(join_real=j, join_chain=[float(np.mean(jj)), float(np.std(jj))], real=real)
        print(f'\n{lay}: join in the real lines {j:.3f} bits; in the chain-A texts {np.mean(jj):.3f} (SD {np.std(jj):.3f})'); row = []
        for d in range(0, 8): x = [slope(C.deep(d, rg), 100 + r) for r in range(60)]; row.append((d, float(np.mean(x)), float(np.std(x)))); print(f'   place known for the first {d} interior vords: slope {np.mean(x):+.4f} (SD {np.std(x):.4f})  share {np.mean(x) / real:.2f}')
        OUT[lay]['depth'] = row
    json.dump(OUT, open('work/T30_depth.json', 'w'), indent=1)
