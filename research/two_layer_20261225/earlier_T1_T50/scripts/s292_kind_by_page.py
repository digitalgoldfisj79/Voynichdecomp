"""T38 bound, written after opening: how much does the PAGE itself (and the sheet) shift the kind of body, over ending + glyph before + place?
Bits per vord by which the habit model with the page beats the one without, less the same on kinds redrawn from the no-page model (null mean and SD).
Usage: python3 -I s292_kind_by_page.py [NSIM]"""
import sys, json, importlib.util, numpy as np
ns = int(sys.argv[1]) if len(sys.argv) > 1 else 30; sys.argv = ['x', 'none']
sp = importlib.util.spec_from_file_location('K', '/home/claude/scripts/s290_kind_free_FROZEN.py'); K = importlib.util.module_from_spec(sp); sp.loader.exec_module(K)
rg = np.random.default_rng(38); OUT = {}
def ll(H, k, p): return float(np.mean(np.log2(p[np.arange(H.n), k])))
def run(nm, P, how='kind'):
    T = K.tokens(P, how); H = K.Habit(T); full = H.F; lv, n = full[1]
    def gain(k, F1):
        H.F = full; a = ll(H, k, H.fit(k)); H.F = [full[0], F1, full[2], full[3]]; p0 = H.fit(k); return a - ll(H, k, p0), p0
    none = (np.zeros_like(lv), 1); sh = K.code([K.sheet_of(t[6]) for t in T]); o = {}
    for lab, F1 in (('page over nothing', none), ('page over sheet', sh)):
        g, p0 = gain(H.k, F1); nul = []
        for _ in range(ns): H.F = [full[0], F1, full[2], full[3]]; k = H.draw(p0, rg); nul.append(gain(k, F1)[0])
        o[lab] = dict(bits=g - float(np.mean(nul)), sd=float(np.std(nul)), raw=g, null=float(np.mean(nul)))
    H.F = full; OUT[f'{nm} | {how}'] = dict(o, n=H.n, pages=n)
    print(f"   {nm:34s} {how:6s} {H.n:6d} vords, {n:3d} pages | page over nothing {o['page over nothing']['bits']:+.4f} bits (null SD {o['page over nothing']['sd']:.4f}) | page over sheet {o['page over sheet']['bits']:+.4f} (null SD {o['page over sheet']['sd']:.4f})", flush=True)
for nm, pth, sec in (('build, kind is content, no taste', 'work/T38/neg0_dev.pkl', 'herbalB'), ('build, kind free, no taste', 'work/T38/pos0_dev.pkl', 'herbalB'), ('build, kind is content, taste', 'work/T38/neg_dev.pkl', 'herbalB'), ('build, kind free, taste', 'work/T38/pos_dev.pkl', 'herbalB')): run(nm, K.built(pth, sec))
for nm, secs in (('herbal B', ('herbal B',)), ('bathing', ('bathing',)), ('stars', ('stars',)), ('herbal A', ('herbal A',))):
    P = K.vms(secs)
    for how in ('kind', 'first', 'start'): run(nm, P, how)
json.dump(OUT, open('/home/claude/work/T38/by_page.json', 'w'), indent=1)
