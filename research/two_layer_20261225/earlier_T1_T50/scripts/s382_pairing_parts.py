"""T47 third count: which part of the vord (start, opening, ending by the notation's reader) makes lines run long or short.  Usage: python3 -I s382_pairing_parts.py"""
import os, re, json, pickle, random, numpy as np
os.chdir('/home/claude'); rnd = np.random.RandomState(20261223); okw = lambda w: re.fullmatch(r'[a-z]+', w) is not None
U = re.compile(r'c[ktpf]h|ch|sh|[a-z]').findall; MARK = {'ch', 'sh', 'k', 't', 'p', 'f', 'ckh', 'cth', 'cph', 'cfh'}; STARTS = ('qo', 'ol', 'o', 'd', 'y', 'l', 's')
def parse(w):                       # copied from s360_desk_writer.py
    u = U(w); m = [i for i, x in enumerate(u) if x in MARK]
    if m:
        pre, e = ''.join(u[:m[-1] + 1]), ''.join(u[m[-1] + 1:])
        for s in STARTS:
            if pre.startswith(s) and U(pre[len(s):]) and U(pre[len(s):])[0] in MARK: return s, pre[len(s):], e
        return '', pre, e
    for s in STARTS:
        if w.startswith(s) and len(U(w[len(s):])) >= 2: return s, '', w[len(s):]
    return '', '', w
lag1 = lambda x: float(np.corrcoef(x[:-1], x[1:])[0, 1])
out = {}
for sec in ('herbalB', 'herbalA'):
    V = []; lid = []; k = 0
    for pg in pickle.load(open(f'work/T37/real_{sec}.pkl', 'rb'))['BUILT']:
        for l in pg['lines']:
            ws = [w for w in l['vords'] if okw(w)]
            for w in ws: s, o, e = parse(w); V.append((len(s), len(o), len(e), len(w))); lid.append(k)
            k += 1
    V = np.array(V, float); lid = np.array(lid); sizes = np.bincount(lid); keep = np.where(sizes >= 3)[0]; idx = [np.where(lid == i)[0] for i in keep]
    def linevar(order, col): return float(np.var([V[order[ix], col].mean() for ix in idx]))
    ident = np.arange(len(V)); res = {}
    for name, col in (('start', 0), ('opening', 1), ('ending', 2), ('whole vord', 3)):
        obs = linevar(ident, col); nul = [linevar(rnd.permutation(len(V)), col) for _ in range(2000)]; x = V[:, col]
        sh = []
        for _ in range(200):
            y = x.copy()
            for ix in idx: y[ix] = y[rnd.permutation(ix)]
            sh.append(lag1(y))
        res[name] = dict(mean_length=float(x.mean()), line_var=obs, random_var=float(np.mean(nul)), random_sd=float(np.std(nul, ddof=1)), excess=obs - float(np.mean(nul)), z=(obs - float(np.mean(nul))) / float(np.std(nul, ddof=1)), lag1_as_written=lag1(x), lag1_inside_line_shuffle=float(np.mean(sh)), shuffle_sd=float(np.std(sh, ddof=1)))
    # covariances between parts at line level also carry excess: whole = sum of the 3 variances + 2 * covariances
    tot = res['whole vord']['excess']; parts = sum(res[k]['excess'] for k in ('start', 'opening', 'ending')); res['excess_from_parts_moving_together'] = tot - parts
    for k in ('start', 'opening', 'ending'): res[k]['share_of_whole_excess'] = res[k]['excess'] / tot
    res['share_from_parts_moving_together'] = (tot - parts) / tot
    # cross: does a long front go with a long front next door, or with a long ending?
    f = V[:, 0] + V[:, 1]; e = V[:, 2]; res['neighbour_r'] = dict(front_front=float(np.corrcoef(f[:-1], f[1:])[0, 1]), ending_ending=float(np.corrcoef(e[:-1], e[1:])[0, 1]), front_then_ending=float(np.corrcoef(f[:-1], e[1:])[0, 1]), ending_then_front=float(np.corrcoef(e[:-1], f[1:])[0, 1]), same_vord_front_ending=float(np.corrcoef(f, e)[0, 1]))
    out[sec] = res; print(f"\n{sec}: {len(V)} vords, {len(keep)} lines of 3+")
    for k in ('start', 'opening', 'ending', 'whole vord'): r = res[k]; print(f"  {k:10s} mean {r['mean_length']:.2f} | line-mean variance {r['line_var']:.4f} against {r['random_var']:.4f} (SD {r['random_sd']:.4f}) z {r['z']:+.1f}" + (f" share of the whole excess {100 * r['share_of_whole_excess']:.0f}%" if k != 'whole vord' else '') + f" | lag-1 as written {r['lag1_as_written']:+.3f}, inside-line shuffle {r['lag1_inside_line_shuffle']:+.3f} (SD {r['shuffle_sd']:.3f})")
    print(f"  from parts moving together: {100 * res['share_from_parts_moving_together']:.0f}% | neighbours: {({k: round(v, 3) for k, v in res['neighbour_r'].items()})}")
json.dump(out, open('work/T47/pairing_parts.json', 'w'), indent=1)
