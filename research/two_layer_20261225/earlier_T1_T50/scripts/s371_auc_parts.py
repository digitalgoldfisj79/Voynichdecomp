"""T46 descriptive follow-up (decided AFTER the registered AUCs were read): which of the eight measures tells each text apart. One measure alone, and all but one.  Usage: python3 -I s371_auc_parts.py"""
import os, sys, json, pickle, numpy as np
os.chdir('/home/claude'); sys.argv = ['x', '120']; src = open('scripts/s370_auc.py').read(); ns = {}; exec(src.split('# ---- texts')[0], ns); auc, FE = ns['auc'], ns['FE']
D = pickle.load(open('work/T46/chunks_120.pkl', 'rb')); R = D['real']; out = {}
for name in ('DESK', 'V9 from halves', 'Naibbe, Natural History', 'ANCHOR real, words shuffled inside each page', 'ANCHOR real, words shuffled across the pages'):
    C = D['texts'][name]; one = [float(np.mean([auc(R[:, [k]], c[:, [k]]) for c in C])) for k in range(8)]; drop = [float(np.mean([auc(np.delete(R, k, 1), np.delete(c, k, 1)) for c in C])) for k in range(8)]
    nolen = float(np.mean([auc(R[:, 3:], c[:, 3:]) for c in C])); nopair = drop[2]; out[name] = dict(alone=dict(zip(FE, one)), without=dict(zip(FE, drop)), without_three_length_measures=nolen)
    print(f"\n{name}\n  alone:   " + ' | '.join(f'{f} {v:.2f}' for f, v in zip(FE, one)) + "\n  without: " + ' | '.join(f'{f} {v:.2f}' for f, v in zip(FE, drop)) + f"\n  without the three length measures: {nolen:.3f}")
json.dump(out, open('work/T46/parts.json', 'w'), indent=1)
