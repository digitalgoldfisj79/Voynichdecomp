"""T5-B which vords share lines (bathing): sub-statistics of the same-line Q under the frozen WIDTH dealer.
  gate : calibration of the feature scan on known answers (width-writer texts; planted gallows-letter and length agreement)
  vms  : B1 distance, B2 places, B3 line kinds, B4 features, B5 top pairs, halves - both text bases
  layout: B6' WIDTH dealer with line-length thirds (and paragraph ends on ZL3b) in the strata; planted register under the same strata
Usage: python3 -I s48_which.py MODE OUTJSONL"""
import sys, re, json, random, importlib.util, collections
import numpy as np
MODE, OUT = sys.argv[1], sys.argv[2]; sys.argv = [sys.argv[0], 'dev', '/dev/null']
spec = importlib.util.spec_from_file_location('F', 'scripts/s46_width_final.py'); F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)
H, PW = F.H, F.D.PW; L = H.L; secs = L.sections(); BW = F.BW; FN = list(H.FEATURES)
slim = L.vms_pages(secs['bathing']); Z, bad = H.zl3b_full(); zb = [p for f, p in Z.items() if re.match(r'f\d+', f) and secs['bathing'](f)]; zp = [[d['v'] for d in p] for p in zb]
def features(P, ND, seed):
    """Agreement share of form-unrelated same-line pairs on each feature; residual z under the WIDTH dealer; family-wise p over the features."""
    fids = [P.ids(H.FEATURES[k]) for k in FN]; rng = np.random.default_rng(seed); a = P.width_anneal(BW, rng, nsamp=ND, stat=lambda t: P.harmony(t, fids)[1::2])
    real = P.harmony(P.tok, fids)[1::2]; X = a['X']; m, sd = X.mean(0), X.std(0, ddof=1); ok = sd > 1e-12; z = np.where(ok, (real - m) / np.where(ok, sd, 1), np.nan); zn = (X[:, ok] - m[ok]) / sd[ok]
    fw = (1 + int((zn.max(1) >= np.nanmax(z)).sum())) / (ND + 1); top = int(np.nanargmax(z))
    return dict(z={k: (None if np.isnan(v) else round(float(v), 2)) for k, v in zip(FN, z)}, real={k: round(float(v), 4) for k, v in zip(FN, real)}, dealt={k: round(float(v), 4) for k, v in zip(FN, m)}, top=FN[top], topz=round(float(np.nanmax(z)), 2), fwp=round(fw, 4))
with open(OUT, 'w') as fh:
    def put(r): fh.write(json.dumps(r) + '\n'); fh.flush()
    if MODE == 'gate':
        for rep in range(6):
            P = H.Prep(H.width_writer(slim, np.random.default_rng(20266000 + rep)), nextline=False); r = features(P, 300, 20266010 + rep); r.update(kind='writer', rep=rep + 1); put(r)
            print(f"gate writer rep {rep + 1}: top {r['top']} z {r['topz']:+.2f} fw p {r['fwp']:.4f}", flush=True)
        for name, gam in (('gallows letter (k, t, p, f or none)', 0.3), ('length in letters (3 or fewer to 8+)', 0.3), ('gallows letter (k, t, p, f or none)', 0.15), ('length in letters (3 or fewer to 8+)', 0.15)):
            for rep in range(2):
                B = H.Prep(H.width_writer(slim, np.random.default_rng(20266100 + rep)), nextline=False); t = H.seq_fill(B, (gam * B.K_feat(name)).astype(np.float32), np.random.default_rng(20266110 + rep))
                P = H.Prep(B.pages_of(t), nextline=False); r = features(P, 300, 20266120 + rep); N0 = P.null(np.random.default_rng(1), 300); r.update(kind='planted', planted=name, gamma=gam, rep=rep + 1, N0_z=np.round(N0['z'], 2).tolist()); put(r)
                print(f"gate planted {name[:22]:22s} strength {gam} rep {rep + 1}: top {r['top'][:28]:28s} z {r['topz']:+.2f} fw p {r['fwp']:.4f} | planted feature z {r['z'][name]} | piece-null Q z {N0['z'][0]:+.1f} {N0['z'][1]:+.1f}", flush=True)
    elif MODE == 'vms':
        ND = 600
        for base, pages, flags in (('slim', slim, None), ('ZL3b', zp, zb)):
            seg = None if flags is None else [[d['seg'] for d in p] for p in flags]; P = H.Prep(pages, nextline=False, seg=seg); d = P.idx[P.PJ] - P.idx[P.PI]; first = P.idx[P.PI] == 0; last = P.pos[P.PJ] == 1; half = (P.pg[P.PI] % 2) == 0
            subs = collections.OrderedDict([('distance 1', d == 1), ('distance 2', d == 2), ('distance 3-4', (d >= 3) & (d <= 4)), ('distance 5+', d >= 5), ('distance 3+', d >= 3),
                                            ('involves the first vord', first), ('involves the last vord, not the first', last & ~first), ('two inside vords', ~first & ~last), ('pages half A', half), ('pages half B', ~half)])
            if flags is not None:
                pf = np.zeros(P.n, bool); k = 0
                for p in flags:
                    for dd in p: pf[k:k + len(dd['v'])] = dd['first']; k += len(dd['v'])
                subs['paragraph-first lines'] = pf[P.PI]; subs['other lines'] = ~pf[P.PI]; ss = P.seg[P.PI] == P.seg[P.PJ]; subs['same side of a drawing gap'] = ss; subs['across a drawing gap'] = ~ss
            masks = list(subs.values()); rng = np.random.default_rng(20266200); a = P.width_anneal(BW, rng, nsamp=ND, stat=lambda t: np.array(P.qsub(t, masks)))
            real = np.array(P.qsub(P.tok, masks)); X = a['X']; m, sd = X.mean(0), X.std(0, ddof=1); z = (real - m) / np.where(sd > 0, sd, np.inf); zt, mz, fp = H.family(a['real'], a['G'])
            r = dict(kind='sub', base=base, total_z=np.round(zt, 2).tolist(), total_fwp=round(fp, 4), npairs={k: int(v.sum()) for k, v in subs.items()},
                     sub={k: dict(real=[real[2 * i], real[2 * i + 1]], dealt=[round(float(m[2 * i]), 1), round(float(m[2 * i + 1]), 1)], sd=[round(float(sd[2 * i]), 2), round(float(sd[2 * i + 1]), 2)], z=[round(float(z[2 * i]), 2), round(float(z[2 * i + 1]), 2)]) for i, k in enumerate(subs)}); put(r)
            print(f"== {base}: residual z {zt[0]:+.2f} {zt[1]:+.2f} fw p {fp:.4f}"); [print(f"   {k:40s} pairs {r['npairs'][k]:6d} | Q all {v['real'][0]:8.0f} / {v['dealt'][0]:8.1f} z {v['z'][0]:+5.2f} | unrelated {v['real'][1]:8.0f} / {v['dealt'][1]:8.1f} z {v['z'][1]:+5.2f}") for k, v in r['sub'].items()]; sys.stdout.flush()
            f = features(P, ND, 20266210); f.update(kind='features', base=base); put(f); print(f"   features: top {f['top']} z {f['topz']:+.2f} fw p {f['fwp']:.4f} | all: " + ' | '.join(f"{k[:14]} {v}" for k, v in f['z'].items()), flush=True)
            for hname, hm in (('half A', 0), ('half B', 1)):
                Ph = H.Prep([p for i, p in enumerate(pages) if i % 2 == hm], nextline=False); fh2 = features(Ph, 300, 20266220 + hm); fh2.update(kind='features-half', base=base, half=hname); put(fh2)
                print(f"   features {hname}: top {fh2['top']} z {fh2['topz']:+.2f} fw p {fh2['fwp']:.4f} | all: " + ' | '.join(f"{k[:14]} {v}" for k, v in fh2['z'].items()), flush=True)
            # B5: pairs with the largest excess over the dealer's expectation (200 deals)
            acc = collections.Counter(); rng = np.random.default_rng(20266230); wt = None
            def keys(t):
                a_, b_ = t[P.PI], t[P.PJ]; mk = P.masks(a_, b_)[0]; key = np.minimum(a_, b_).astype(np.int64) * P.T + np.maximum(a_, b_); kp = np.unique(key[mk] * P.NP + P.PP[mk]); return np.unique(kp // P.NP, return_counts=True)
            w = P.width_anneal(BW, rng, nsamp=200, stat=lambda t: 0.0 if acc.update(dict(zip(*[x.tolist() for x in keys(t)]))) else 0.0); k, mm = keys(P.tok)
            ex = sorted(((int(c) - acc.get(int(kk), 0) / 200, int(kk), int(c)) for kk, c in zip(k, mm)), reverse=True)[:15]
            r = dict(kind='top', base=base, pairs=[(P.types[kk // P.T], P.types[kk % P.T], c, round(c - e, 2)) for e, kk, c in ex]); put(r); print('   largest excess (vord, vord, pages together, expected):', r['pairs'], flush=True)
    elif MODE == 'layout':
        th_s, _ = H.thirds_of_length(slim); th_z, _ = H.thirds_of_length(zp); comb = [[th_z[pi][li] * 3 + (0 if d['first'] else 1 if d['final'] else 2) for li, d in enumerate(p)] for pi, p in enumerate(zb)]
        jobs = [('bathing slim | WIDTH + line length in thirds', slim, th_s, 600), ('bathing ZL3b | WIDTH + line length in thirds', zp, th_z, 600), ('bathing ZL3b | WIDTH + length thirds + paragraph-first and -final lines', zp, comb, 600)]
        for rep in range(3):
            pl = PW.plant(slim, 1.0, random.Random(20263700 + 1000 * 3 + 100 * 10 + rep), 'register'); jobs.append((f'POWER register on every bathing page rep {rep + 1} | WIDTH + line length in thirds', pl, H.thirds_of_length(pl)[0], 300))
        for i, (name, pages, lc, nd) in enumerate(jobs):
            P = H.Prep(pages, line_class=lc, nextline=False); rng = np.random.default_rng(20266300 + i); N0 = P.null(rng, 600); a = P.width_anneal(BW, rng, nsamp=nd); z, mz, fp = H.family(a['real'], a['G'])
            r = dict(kind='layout', name=name, movable=round(P.movable, 3), N0_z=np.round(N0['z'], 2).tolist(), W_z=np.round(z, 2).tolist(), W_maxz=round(mz, 2), W_fwp=round(fp, 4), rms=round(a['rms_dev'], 2), reading=H.reading(mz, fp), real=a['real'].tolist(), dealt=np.round(a['mean'], 1).tolist(), sd=np.round(a['sd'], 2).tolist()); put(r)
            print(f"{name:84s} mov {P.movable:.2f} | strata-only z {N0['z'][0]:+5.2f} {N0['z'][1]:+5.2f} | WIDTH left z {z[0]:+5.2f} {z[1]:+5.2f} fw p {fp:.4f} | {r['reading']}", flush=True)
