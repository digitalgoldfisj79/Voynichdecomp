"""T5-B6 sixth bounding step of the T4 bathing effect: line length (in thirds) and, on ZL3b, paragraph-first and paragraph-final lines
added to the shuffle strata; power check with the planted register of T4 (same seeds) under the same strata.
Usage: python3 -I s44_b6_linelength.py OUTJSONL"""
import sys, re, json, random, importlib.util
import numpy as np
OUT = sys.argv[1]
spec = importlib.util.spec_from_file_location('H', 'scripts/s43_linehabit.py'); H = importlib.util.module_from_spec(spec); spec.loader.exec_module(H)
L, S = H.L, H.S; secs = L.sections()
sys.argv = [sys.argv[0], '/dev/null']; spec = importlib.util.spec_from_file_location('PW', 'scripts/s36_record_power.py'); PW = importlib.util.module_from_spec(spec); spec.loader.exec_module(PW)
def run(name, pages, line_class, seed, nd=2000, **kw):
    P = H.Prep(pages, line_class=line_class, nextline=False); N = P.null(np.random.default_rng(seed), nd)
    r = dict(name=name, tokens=P.n, lines=len(P.lines), movable=round(P.movable, 3), real=N['real'].tolist(), mean=np.round(N['mean'], 1).tolist(), sd=np.round(N['sd'], 2).tolist(),
             z=np.round(N['z'], 2).tolist(), p=np.round(N['p'], 4).tolist(), ndraw=nd, **kw)
    print(f"{name:86s} tok {P.n} mov {P.movable:.2f} | Q all {N['real'][0]:.0f}/{N['mean'][0]:.0f} sd {N['sd'][0]:.0f} z{N['z'][0]:+5.1f} p {N['p'][0]:.4f} | unrelated {N['real'][1]:.0f}/{N['mean'][1]:.0f} sd {N['sd'][1]:.0f} z{N['z'][1]:+5.1f} p {N['p'][1]:.4f}", flush=True)
    return r
slim = L.vms_pages(secs['bathing']); Z, bad = H.zl3b_full(); zb = [ls for f, ls in Z.items() if re.match(r'f\d+', f) and secs['bathing'](f)]; zp = [[d['v'] for d in p] for p in zb]
th_s, cut_s = H.thirds_of_length(slim); th_z, cut_z = H.thirds_of_length(zp)
comb = [[th_z[pi][li] * 3 + (0 if d['first'] else 1 if d['final'] else 2) for li, d in enumerate(p)] for pi, p in enumerate(zb)]
print('ZL3b lines whose segments did not re-join:', bad, '| slim length cuts', cut_s, '| ZL3b length cuts', cut_z, '| ZL3b bathing lines', sum(map(len, zb)), 'paragraph-first', sum(d['first'] for p in zb for d in p), 'paragraph-final', sum(d['final'] for p in zb for d in p))
jobs = [('bathing slim | frozen strata (check against T4)', slim, None), ('bathing slim | line length in thirds kept apart', slim, th_s),
        ('bathing ZL3b | frozen strata (check against T4)', zp, None), ('bathing ZL3b | line length in thirds kept apart', zp, th_z),
        ('bathing ZL3b | length thirds, paragraph-first and paragraph-final lines kept apart', zp, comb)]
with open(OUT, 'w') as fh:
    for i, (name, pages, lc) in enumerate(jobs): fh.write(json.dumps(run(name, pages, lc, 20264500 + i, kind='voynich')) + '\n'); fh.flush()
    for rep in range(3):
        planted = PW.plant(slim, 1.0, random.Random(20263700 + 1000 * 3 + 100 * 10 + rep), 'register'); th_p, _ = H.thirds_of_length(planted)
        for tag, lc in (('frozen strata', None), ('line length in thirds kept apart', th_p)):
            fh.write(json.dumps(run(f'POWER register planted on every bathing page, rep {rep + 1} | {tag}', planted, lc, 20264520 + rep, nd=600, kind='power')) + '\n'); fh.flush()
