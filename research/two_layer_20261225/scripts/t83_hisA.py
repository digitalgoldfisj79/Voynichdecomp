"""T83: Greshko's own Voynich A recipe (paper s4.5) on herbal A. His naibbe_v2.py unchanged except card weights and the N cells."""
import sys
exec(open('/home/claude/fresh_20261223/scripts/t82_a74.py').read().split("os.makedirs(BASE + 'work/t74_txt'")[0])
import json, csv, subprocess, os
D = BASE + 'work/t83/'; os.makedirs(D + 'references', exist_ok=True); os.makedirs(BASE + 'work/t83_txt', exist_ok=True)
HIS = [r for r in csv.reader(open(BASE + 'ext_naibbe/repo/references/naibbe_tables.csv', encoding='utf-8-sig'))]; n = 0
for r in HIS:
    if re.fullmatch(r'unigram_\w+_n', r[0]): r[1] = 'daiin'; n += 1
print('one-letter N cells set to daiin:', n)
with open(D + 'references/naibbe_tables.csv', 'w', encoding='utf-8', newline='') as f: csv.writer(f).writerows(HIS)
drv = open(BASE + 'scripts/t70_driver.py').read().replace("cfg = json.load", "N.CARD_WEIGHTS[False] = {'alpha': 8, 'beta1': 8, 'beta2': 8, 'beta3': 20, 'gamma1': 4, 'gamma2': 0}\ncfg = json.load", 1).replace('use_78=(d >= 5)', 'use_78=False'); open(D + 'driver.py', 'w').write(drv)
json.dump({'entries': [' '.join(w for w, t in e) for *_, e in ENT], 'need': NEED, 'seed': 83, 'draws': 10, 'out': D + 'out.json'}, open(D + 'cfg.json', 'w'))
p = subprocess.run([sys.executable, '-I', D + 'driver.py', D + 'cfg.json'], cwd=D, capture_output=True, text=True); assert p.returncode == 0, p.stderr[-1500:]
o = json.load(open(D + 'out.json')); R = []
for i, x in enumerate(o):
    W = pourn(x['tokens']); R.append(score(W)); open(BASE + f'work/t83_txt/naibbe_A_recipe - {i:02d}.txt', 'w').write('\n'.join(' '.join(w for w in l if OK.fullmatch(w)) for pg in W for l in pg) + '\n')
pickle.dump(R, open(BASE + 'work/t83.pkl', 'wb')); ms = score(MSB); t = ' '.join(o[0]['tokens']).split(); print('commonest vords', collections.Counter(t).most_common(6), 'manuscript', collections.Counter(MSW).most_common(6)); print('two readings', round(np.mean([x['two_readings'] for x in o]), 4))
for r in ('different vords in all', 'types seen once', 'commonest vord', '70 commonest vords', 'different per 1,000', 'conditional entropy', 'place in line, first glyph', 'last glyph to next first', 'paragraph opens with tall sign', 'long-range slope', 'page drift'): print(f"{r:32s} ms {ms[r]:.4g} | A recipe {np.mean([x[r] for x in R]):.4g} ({np.std([x[r] for x in R], ddof=1):.2g})")
