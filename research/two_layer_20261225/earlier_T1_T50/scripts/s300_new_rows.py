"""T39: three further rows for the scorecard, the same code for the manuscript and for any build.
  echo        share of vords whose kind of body echoes a same-ending neighbour within 3 lines, less the sheet (T38's LOCAL, same code)
  page_kind   bits per vord the page adds to guessing the kind of body, over ending, glyph before and place (less the same on redrawn kinds)
  page_ending bits per vord the page adds to guessing the ENDING (15 commonest, rest pooled), over how the vord opens, glyph before and place
Usage: python3 -I s300_new_rows.py OUTJSON NSIM label=path ...   (path 'VMS:herbal B' reads the manuscript; a .pkl is a build named on the herbal B pages)"""
import sys, json, importlib.util, numpy as np
out, ns, items = sys.argv[1], int(sys.argv[2]), [a.split('=', 1) for a in sys.argv[3:]]; sys.argv = ['x', 'none']
sp = importlib.util.spec_from_file_location('K', '/home/claude/scripts/s291_kind_bounds.py'); K = importlib.util.module_from_spec(sp); sp.loader.exec_module(K)
rg = np.random.default_rng(39); OUT = {}
ll = lambda H, k, p: float(np.mean(np.log2(p[np.arange(H.n), k])))
def page_shift(T):
    H = K.Habit(T); full = H.F; lv, n = full[1]; sh = K.code([K.sheet_of(t[6]) for t in T]); o = {}
    def gain(k, F1):
        H.F = full; a = ll(H, k, H.fit(k)); H.F = [full[0], F1, full[2], full[3]]; p0 = H.fit(k); return a - ll(H, k, p0), p0
    for lab, F1 in (('page', (np.zeros_like(lv), 1)), ('page_over_sheet', sh)):
        g, p0 = gain(H.k, F1); nul = []
        for _ in range(ns): H.F = [full[0], F1, full[2], full[3]]; k = H.draw(p0, rg); nul.append(gain(k, F1)[0])
        o[lab] = dict(bits=g - float(np.mean(nul)), sd=float(np.std(nul)))
    return o
for lab, pth in items:
    P = K.vms((pth[4:],)) if pth.startswith('VMS:') else K.built(pth, __import__('os').environ.get('RSEC', 'herbalB'))
    e = K.shares(K.measure(K.tokens(P, 'kind'), rg, ns, (0.25, 0.5, 1.0))); pk = page_shift(K.tokens(P, 'kind')); pe = page_shift(K.tokens(P, 'ending'))
    OUT[lab] = dict(echo=e['local']['share'], echo_sd=e['local']['sd_share'], near=e['near']['share'], sheet=e['sheet']['share'], page_kind=pk['page']['bits'], page_kind_sd=pk['page']['sd'], page_kind_over_sheet=pk['page_over_sheet']['bits'], page_ending=pe['page']['bits'], page_ending_sd=pe['page']['sd'], page_ending_over_sheet=pe['page_over_sheet']['bits'], vords=e['near']['n'])
    o = OUT[lab]; print(f"{lab:10s} echo {o['echo']:+.3f} (SD {o['echo_sd']:.3f}) | page shifts kind {o['page_kind']:+.4f} (SD {o['page_kind_sd']:.4f}), over sheet {o['page_kind_over_sheet']:+.4f} | page shifts ending {o['page_ending']:+.4f} (SD {o['page_ending_sd']:.4f}), over sheet {o['page_ending_over_sheet']:+.4f} | {o['vords']} vords", flush=True)
    json.dump(OUT, open(out, 'w'), indent=1)
