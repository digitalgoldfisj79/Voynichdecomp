"""T34, further bounds and plain counts.   Usage: python3 s225_dip_more.py"""
import sys; exec(compile(open('/home/claude/scripts/s224_dip_bounds.py').read().rsplit("if __name__ ==", 1)[0], 's224', 'exec'), globals())
def fj2(strict):
    F = pickle.load(open('work/T34/far.pkl', 'rb')); ids, K, c = G19['jump']()[:3]; a = np.array([F[int(i)][1][0] if F[int(i)][1] else np.nan for i in ids]); b = np.array([F[int(i)][0][0] if F[int(i)][0] else np.nan for i in ids]); L = [U(k['L']) for k in K]; R = [U(k['R']) for k in K]; C = [c['pg'], [tuple(x[-3:]) for x in L], [tuple(x[:3]) for x in R], [min(len(x), 8) for x in L], [min(len(x), 8) for x in R]] if strict else None; return {int(i): v for i, v in zip(ids, G19['free'](a - b, *C))}
if __name__ == '__main__':
    X = load4(); rg = np.random.default_rng(3425); OUT = {}; J = np.array([x['J'] for x in X]); Y = labels(); pd, _ = dipodds(J); fj, fa, fb = farjump(); y2 = np.array(list(Y.values())); lb = logit(np.array([fj.get(i, np.nan) for i in Y]), y2 / 2); far_all = np.array([fj.get(x['id'], np.nan) for x in X]); has = np.isfinite(far_all); P = lambda v, lb: 1 / (1 + np.exp(-(lb[0] + lb[1] * v)))
    say = lambda nm, b, se: (OUT.__setitem__(nm, [float(b[1]), float(se[1])]), print(f'   {nm:58s} b {b[1]:+.2f} (SE {se[1]:.2f}; 95% {b[1] - 1.96 * se[1]:+.2f} to {b[1] + 1.96 * se[1]:+.2f})', flush=True))
    s3 = fj2(True); v3 = np.array([s3.get(x['id'], np.nan) for x in X]); l3 = logit(np.array([s3.get(i, np.nan) for i in Y]), y2 / 2); h3 = np.isfinite(v3); say('far ink, freed of the three nearest glyphs AS A UNIT', *run([x for x, h in zip(X, h3) if h], P(v3[h3], l3)))
    for h in '23':
        m = np.array([x['H'] == h for x in X]); say(f'hand {h}, frozen measure', *run([x for x, z in zip(X, m) if z], pd[m])); mm = m & has; say(f'hand {h}, far ink', *run([x for x, z in zip(X, mm) if z], P(far_all[mm], lb)))
    e = np.array([x['e'] for x in X]); t3 = thirds(e)
    for k, nm in enumerate(('narrow', 'middle', 'wide')): m = t3 == k; say(f'{nm} third of spaces, frozen measure', *run([x for x, z in zip(X, m) if z], pd[m])); mm = m & has; say(f'{nm} third of spaces, far ink', *run([x for x, z in zip(X, mm) if z], P(far_all[mm], lb)))
    # both measures together: near and far must agree that it is a dip
    zj = J / J.std(); zf = np.where(has, far_all / np.nanstd(far_all), np.nan); both = zj + zf; lbb = logit(np.array([(lambda i: (dict(zip([x['id'] for x in X], both))).get(i, np.nan))(i) for i in Y]) if False else np.array([D.get(i, np.nan) for D in [dict(zip([x['id'] for x in X], both))] for i in Y]), y2 / 2); h = np.isfinite(both); pb = P(both[h], lbb); say('near and far ink together', *run([x for x, z in zip(X, h) if z], pb)); print(f'      chance of a dip in the top tenth of the joint measure {pb[pb >= np.quantile(pb, .9)].mean():.0%}, the rest {pb[pb < np.quantile(pb, .9)].mean():.0%}')
    pp = sorted(set(x['pg'] for x in X)); half = [set(pp[::2]), set(pp[1::2])]; [say(f'half of the pages, {n}', *run([x for x in X if x['pg'] in s], pd[[x['pg'] in s for x in X]])) for n, s in (('one', half[0]), ('other', half[1]))]
    # plain counts: what follows -y and what follows -n, -r, -l, -s at dips and elsewhere
    top = np.zeros(len(X), bool); top[np.where(h)[0]] = both[h] >= np.quantile(both[h], .9); low = np.zeros(len(X), bool); low[np.where(h)[0]] = both[h] < np.quantile(both[h], .7); last = np.array([x['L'][-1] for x in X]); first = np.array([KIND.get(x['R'][0], 9) for x in X]); names = [k for k, v in sorted(KIND.items(), key=lambda kv: kv[1])]; print('\nplain counts, next vord opening with q-, after a vord ending in ...'); pgs = np.array([x['pg'] for x in X])
    def share(m, y): u = sorted(set(pgs[m])); a = np.array([[(y & m & (pgs == p)).sum(), (m & (pgs == p)).sum()] for p in u]); s = a[rg.integers(0, len(u), (2000, len(u)))].sum(1); return float(a[:, 0].sum() / a[:, 1].sum()), float((s[:, 0] / s[:, 1]).std()), int(m.sum())
    q = np.array([x['R'][0] == 'q' for x in X]); aa = np.array([x['R'][0] == 'a' for x in X]); ch = np.array([x['R'][0] in ('ch', 'sh') for x in X])
    for nm, y in (('q-', q), ('a-', aa), ('ch-, sh-', ch)):
        for en in (('y',), ('n',), ('r', 's'), ('l',), ('o',)):
            m = np.isin(last, en)
            if (m & top).sum() < 25: continue
            A, B = share(m & top, y), share(m & low, y); OUT[f'{nm} after -{"/".join(en)}'] = [A, B]; print(f'   {nm:9s} after -{"/-".join(en):6s} at a dip {A[0]:5.0%} (SE {A[1]:.0%}, {A[2]}) | no dip {B[0]:5.0%} (SE {B[1]:.0%}, {B[2]})')
        A, B = share(top, y), share(low, y); print(f'   {nm:9s} whatever came before: at a dip {A[0]:.0%} ({A[2]}) | no dip {B[0]:.0%}')
    json.dump(OUT, open('work/T34/more.json', 'w'), indent=1)
