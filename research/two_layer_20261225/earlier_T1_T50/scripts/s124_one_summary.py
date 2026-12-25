"""T19 summary: five-draw scorecard for Notation One beside herbal A and Notation Zero, the attribution runs, the look-ahead curve, and the split of the join.
Usage: python3 -I s124_one_summary.py"""
import json, pickle, re, collections, statistics as st, numpy as np, csv
UNIT = re.compile(r'c[ktpf]h|ch|sh|[a-z]'); U = lambda w: UNIT.findall(w); GAL = {'k', 't', 'p', 'f'}; FUSED = {'ckh', 'cth', 'cph', 'cfh'}; BENCH = {'ch', 'sh'}
def row(tag):
    J = lambda p: json.load(open(f'work/s120_{tag}_{p}.json')); cs, lk, gl, od, inv = J('consensus'), J('links'), J('glue'), J('order'), J('inventory'); t = lk['built']
    return dict(root=cs['root_score_mean'], kept=cs['root_kept'], decided=cs['decided_share'], join=t['first 1']['after the word before']['excess'], line=t['first 1']['place in line']['excess'], page2=t['first 2']['page']['excess'], page1=t['first 1']['page']['excess'], own1=t['first 1']['own word']['excess'], glue=gl['built']['glue'], order_p=od['built']['fw_p_S2'],
                types=inv['built']['types'], once=inv['built']['once_share_of_types'], top10=inv['built']['top10_share'], adj=inv['built']['adjacent_repeat'], prec=cs['cut_precision'], rec=cs['cut_recall'], valb=cs['value_boundary_found'], nodes=cs['node_kept'])
def split(pkl):
    B = pickle.load(open(pkl, 'rb')); S_ = set(B['SIGNS']); mx = max(len(U(s)) for s in S_); LD = sorted((U(l) for l in B.get('LEADERS', [])), key=len, reverse=True); R = []
    for pg in B['BUILT']:
        for ln in pg['lines']:
            prev = None
            for j, w in enumerate(ln['vords']):
                u = U(w)
                if ln['pf'] and j == 0 and len(u) > 1 and u[0] in GAL: u = u[1:]
                for k in range(min(len(u), mx), 0, -1):
                    if ''.join(u[-k:]) in S_: break
                e = u[-k:]; rest = u[:-k]; ld = []
                for l in LD:
                    if len(rest) >= len(l) and rest[-len(l):] == l: ld = l; rest = rest[:-len(l)]; break
                b = rest.pop() if rest and rest[-1] in BENCH else ''; g = rest.pop() if rest and (rest[-1] in GAL or (not b and rest[-1] in FUSED)) else ''
                x = ('G' + g) if g else 'B' if b else 'E' + (ld + e)[0]
                if prev is not None: R.append((prev, ''.join(rest), x, U(w)[0]))
                prev = U(w)[-1]
    ent = lambda c: -sum(v / sum(c.values()) * np.log2(v / sum(c.values())) for v in c.values()); mi = lambda pr: ent(collections.Counter(a for a, _ in pr)) + ent(collections.Counter(b for _, b in pr)) - ent(collections.Counter(pr)); rs = np.random.default_rng(5); out = {}
    for nm, i in (('start string', 1), ('what follows the start', 2), ('first glyph unit', 3)):
        pr = [(r[0], r[i]) for r in R]; xs = [a for a, _ in pr]; ys = [b for _, b in pr]; nl = [mi(list(zip(xs, [ys[j] for j in rs.permutation(len(ys))]))) for _ in range(200)]; out[nm] = (round(mi(pr) - float(np.mean(nl)), 4), round(float(np.std(nl, ddof=1)), 4))
    return out, B
D = ('n1', 'n1s1', 'n1s2', 'n1s3', 'n1s4'); R = {t: row(t) for t in D + ('n1bare', 'n1A', 'n1B')}; Z = json.load(open('work/s120_seeds_summary.json')); zm = lambda k: st.mean(Z[d][k] for d in ('v2', 's1', 's2', 's3', 's4'))
J = lambda p: json.load(open(f'work/s120_v2_{p}.json')); lk, gl, od, inv = J('links')['herbal_A'], J('glue')['herbal_A'], J('order')['herbal_A'], J('inventory')['herbal_A']
HA = dict(root=0.77, decided=0.276, join=lk['first 1']['after the word before']['excess'], line=lk['first 1']['place in line']['excess'], page2=lk['first 2']['page']['excess'], page1=lk['first 1']['page']['excess'], own1=lk['first 1']['own word']['excess'], glue=gl['glue'], order_p=od['fw_p_S2'], types=inv['types'], once=inv['once_share_of_types'], top10=inv['top10_share'], adj=inv['adjacent_repeat'])
print('row      | herbal A | Zero mean | One mean (SD) | draws | bare | A only | B only')
for k in ('root', 'decided', 'join', 'line', 'page2', 'page1', 'own1', 'glue', 'order_p', 'types', 'once', 'top10', 'adj', 'prec', 'rec', 'valb'):
    v = [R[d][k] for d in D]; print(f"{k:8s} | {HA.get(k, float('nan')):.3f} | {zm(k) if k in Z['v2'] else float('nan'):.3f} | {st.mean(v):.3f} ({st.stdev(v):.3f}) | {' '.join(f'{x:.3f}' for x in v)} | {R['n1bare'][k]:.3f} | {R['n1A'][k]:.3f} | {R['n1B'][k]:.3f}")
print('root kept', [R[d]['kept'] for d in R]); print('nodes kept, five draws:', [R[d]['nodes'] for d in D])
SP = {}; LS = {}
for d, pk in zip(D + ('n1A', 'n1B'), ['work/T19_build.pkl'] + [f'work/T19_build_s{i}.pkl' for i in (1, 2, 3, 4)] + ['work/T19_build_Aonly.pkl', 'work/T19_build_Bonly.pkl']):
    SP[d], B = split(pk); n = B['readback'][1]; bl = B['built_leaders']; LS[d] = dict(leader_share=round((bl.get('e', 0) + bl.get('od', 0)) / n, 4), e_bare=round(bl.get('e bare', 0) / max(bl.get('e', 0), 1), 4), od_bare=round(bl.get('od bare', 0) / max(bl.get('od', 0), 1), 4), out_of_order=B['writer_stat'].get('entries written out of source order', 0), redrawn=B['writer_stat'].get('redrawn: would have read differently', 0), fallback=B['writer_stat'].get('fallback, bare ticket', 0))
for nm in ('start string', 'what follows the start', 'first glyph unit'): v = [SP[d][nm][0] for d in D]; print(f"last glyph before x {nm:24s}: One mean {st.mean(v):.4f} (SD {st.stdev(v):.4f}; shuffle SD {SP['n1'][nm][1]}) | A only {SP['n1A'][nm][0]} | B only {SP['n1B'][nm][0]}")
for k in ('leader_share', 'e_bare', 'od_bare', 'out_of_order', 'redrawn', 'fallback'): print(k, [LS[d][k] for d in D], '| A only', LS['n1A'][k], '| B only', LS['n1B'][k])
CV = {}
for w, b in ((1, 1), (2, 1), (4, 1), (8, 1), (4, 3), (8, 3)):
    tag = 'n1A' if (w, b) == (1, 1) else 'n1' if (w, b) == (4, 1) else f'n1w{w}b{b}'; t = json.load(open(f'work/s120_{tag}_links.json'))['built']; o = json.load(open(f'work/s120_{tag}_order.json'))['built']; i = json.load(open(f'work/s120_{tag}_inventory.json'))['built']
    CV[f'W{w} power{b}'] = dict(join=t['first 1']['after the word before']['excess'], line=t['first 1']['place in line']['excess'], page2=t['first 2']['page']['excess'], own1=t['first 1']['own word']['excess'], order_p=round(o['fw_p_S2'], 3), order_z=o['maxz_S2'], types=i['types'], adj=i['adjacent_repeat']); print('curve', f'W{w} power{b}', CV[f'W{w} power{b}'])
json.dump(dict(rows={d: {k: v for k, v in R[d].items()} for d in R}, herbal_A=HA, zero_mean={k: zm(k) for k in Z['v2'] if k != 'kept'}, split=SP, leaders=LS, curve=CV), open('work/s124_one_summary.json', 'w'), indent=1, default=str)
