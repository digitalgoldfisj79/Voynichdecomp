"""T34, the FROZEN measure.  JUMP = red-channel ink density (all ink pixels in the letter band, one letter width) just after the space minus just before it, log scale; freed (additively) of page and of the two glyphs next to the space on each side.
Usage: python3 s219_dip.py heldout      other scripts import jump()"""
import sys; exec(compile(open('/home/claude/scripts/s216_jump.py').read().split("\nif __name__ ==", 1)[0], 's216', 'exec'), globals())
def jump(what='rall', W='1.0'):
    """ids, key rows, jump, raw jump, darkness before, darkness after (logs), rise inside the left and right vord (last part minus first part)"""
    Rz = pickle.load(open('/home/claude/work/T34/dark2.pkl', 'rb')); ids, K, _ = table(); c = cats(K); g = lambda side, k: np.array([(Rz[i][side] or {}).get(k, np.nan) for i in ids], float); aft, bef = g(1, f's{W}_{what}'), g(0, f'e{W}_{what}'); raw = aft - bef; return ids, K, c, free(raw, c['pg'], c['l1'], c['l2'], c['r1'], c['r2']), raw, bef, aft
if __name__ == '__main__':
    M = sys.argv[1]; ids, K, c, J, raw, bef, aft = jump(); Y = {int(k): v for k, v in json.load(open(f'work/T34/labels_{M}.json')).items()}; pos = {i: j for j, i in enumerate(ids)}; ix = np.array([pos[i] for i in Y]); y = np.array([Y[i] for i in Y]); o = {}
    for nm, x in (('jump, glyphs out (frozen)', J), ('raw', raw)):
        v = x[ix]; ok = np.isfinite(v); a = auc(v[ok & (y != 1)], (y[ok & (y != 1)] == 2).astype(int)); rg = np.random.default_rng(1); B = []
        for _ in range(1000): b = rg.integers(0, len(v), len(v)); q = ok[b] & (y[b] != 1); B.append(auc(v[b][q], (y[b][q] == 2).astype(int)))
        t = np.quantile(x[np.isfinite(x)], [.8, .9]); o[nm] = [a, float(np.std(B))]; print(f'{M}, {nm}: AUC clear against none {a:.3f} (SE {np.std(B):.3f}); mean jump none {np.nanmean(v[y == 0]):+.3f}, perhaps {np.nanmean(v[y == 1]):+.3f}, clear {np.nanmean(v[y == 2]):+.3f}'); [print(f'      top {nm2} of all jumps: {int((v >= th).sum())} labelled spaces: clear {np.mean(y[v >= th] == 2):.0%}, perhaps {np.mean(y[v >= th] == 1):.0%}, none {np.mean(y[v >= th] == 0):.0%}  | below it: clear {np.mean(y[v < th] == 2):.0%}, perhaps {np.mean(y[v < th] == 1):.0%}') for nm2, th in (('fifth', t[0]), ('tenth', t[1]))]
    json.dump(o, open(f'work/T34/frozen_{M}.json', 'w'), indent=1)
