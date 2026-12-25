"""T34: variants of the jump against the labels.  Usage: python3 s218_variants.py dev"""
import sys; M = sys.argv[1]; exec(compile(open('/home/claude/scripts/s216_jump.py').read().split("\nif __name__ ==", 1)[0], 's216', 'exec'), globals())
Rz = pickle.load(open('work/T34/dark2.pkl', 'rb')); ids, K, V = table(); c = cats(K); g = lambda side, k: np.array([(Rz[i][side] or {}).get(k, np.nan) for i in ids], float); Y = {int(k): v for k, v in json.load(open(f'work/T34/labels_{M}.json')).items()}; pos = {i: j for j, i in enumerate(ids)}; ix = np.array([pos[i] for i in Y]); y = np.array([Y[i] for i in Y]); w = y != 1; O = {}
def show(nm, x): v = x[ix]; ok = w & np.isfinite(v); O[nm] = auc(v[ok], (y[ok] == 2).astype(int)); return f'{O[nm]:.3f}'
for q in ('lum', 'b', 'g', 'r', 'ball', 'gall', 'rall', 'rb', 'sum'):
    t = []
    for W in ('1.0', '1.5', '2.2'): j = g(1, f's{W}_{q}') - g(0, f'e{W}_{q}'); t.append(show(f'{q} {W} raw', j) + ' / ' + show(f'{q} {W}', free(j, c['pg'], c['l1'], c['l2'], c['r1'], c['r2'])))
    j = g(1, f'a_{q}') - g(0, f'a_{q}'); t.append(show(f'{q} whole raw', j) + ' / ' + show(f'{q} whole', free(j, c['pg'], c['l1'], c['l2'], c['r1'], c['r2']))); print(f'{q:5s} raw / glyphs out: window 1.0 {t[0]} | 1.5 {t[1]} | 2.2 {t[2]} | whole vord {t[3]}')
json.dump(O, open(f'work/T34/variants_{M}.json', 'w'), indent=1)
