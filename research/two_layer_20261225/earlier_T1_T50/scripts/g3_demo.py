"""G3 draft demonstration (DESCRIPTIVE register, no test): encipher period German with the draft German key and
set its fingerprint beside the Voynich herbal pages. Usage: python3 -I g3_demo.py KEYDIR GART ENIKEL S3PKL OUTDIR"""
import sys, os, re, collections, pickle, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import k3_engine as E3, k1_engine as E1
from german_norm import dehyphen, norm_de, tokens
keydir, gart, en, s3p, out = sys.argv[1:6]
K = E3.load(keydir)
V = pickle.load(open(s3p, 'rb'))['VW']
G = tokens(open(gart, encoding='utf-8').read()); N = tokens(open(en, encoding='utf-8').read())
cG = E3.encrypt(G, K); cN = E3.encrypt(N, K)
def fin(w):
    for f in ('aiin', 'ain', 'iin', 'dy', 'y', 'ol', 'al', 'or', 'ar', 'am', 'm', 's', 'o', 'l', 'r'):
        if w.endswith(f): return f
    return 'other'
def ons(w):
    for p in ('qo', 'cth', 'ckh', 'cph', 'cfh', 'ch', 'sh', 'o', 'd', 's', 'y', 'k', 't', 'p', 'f', 'a', 'l', 'r'):
        if w.startswith(p): return p
    return 'other'
rows = {}
for name, ws in (('VOYNICH herbal', V), ('G3(Gart 1487)', cG), ('G3(Enikel 1397)', cN)):
    c = E1.card(ws); n = len(ws)
    F = collections.Counter(map(fin, ws)); O = collections.Counter(map(ons, ws))
    rows[name] = dict(card={k: v for k, v in c.items() if k != 'top10'}, top10=c['top10'], fin={k: v / n for k, v in F.items()}, ons={k: v / n for k, v in O.items()})
keys = ['tokens', 'types', 'TTR', 'mean_len_chars', 'top10_share', 'q_initial', 'y_final', 'n_final', 'l_final', 'r_final', 'adjacent_repeat', 'hapax_share_types']
print(f"{'metric':18s}" + ''.join(f'{k:>18s}' for k in rows))
for k in keys:
    print(f'{k:18s}' + ''.join(f"{(r['card'][k] if isinstance(r['card'][k], int) else round(r['card'][k], 3)):>18}" for r in rows.values()))
for lab, fld, order in (('FINAL', 'fin', ['y', 'dy', 'aiin', 'ain', 'ol', 'al', 'or', 'ar', 'o', 's', 'am', 'm', 'other']), ('ONSET', 'ons', ['ch', 'o', 'd', 'sh', 'qo', 'y', 'k', 's', 't', 'cth', 'a', 'p', 'ckh', 'cph', 'other'])):
    print(f'\n{lab} class % ' + ' '.join(f'{x:>6s}' for x in order))
    for name, r in rows.items():
        print(f'  {name:16s} ' + ' '.join(f"{r[fld].get(x, 0) * 100:6.1f}" for x in order))
for name, r in rows.items(): print(f'\n{name} top10:', r['top10'])
# ambiguity: German types per code
idx = collections.defaultdict(set)
for w in set(G): idx[E3.enc_word(w, K)[0]].add(w)
amb = sorted(len(v) for v in idx.values())
print(f'\nAMBIGUITY (Gart types per code): codes {len(idx)}, median {amb[len(amb)//2]}, mean {sum(amb)/len(amb):.2f}, max {amb[-1]}')
# worked example: a passage with the d-paradigm
txt = dehyphen(open(gart, encoding='utf-8').read())
ex = []
for L in txt.split('\n'):
    ws = [norm_de(w) for w in re.split(r'[\s·/]+', L)]; ws = [w for w in ws if w and re.search(r'[aeiouy]', w)]
    if sum(w in ('der', 'die', 'das', 'den', 'dem', 'vnd') for w in ws) >= 2 and len(ws) >= 5: ex.append(ws)
    if len(ex) >= 400: break
pick = [ex[i] for i in (101, 205, 333)]
lines = []
for ws in pick:
    code = E3.encrypt(ws, K)
    lines.append(dict(german=' '.join(ws), cipher=' '.join(code)))
    print('\n  DE  :', ' '.join(ws)); print('  G3  :', ' '.join(code))
json.dump(dict(rows=rows, ambiguity=dict(codes=len(idx), median=amb[len(amb)//2], mean=sum(amb)/len(amb)), examples=lines), open(f'{out}/G3_demo.json', 'w'), indent=1, default=str)
open(f'{out}/G3_enciphered_Gart_sample.txt', 'w').write(' '.join(cG[:3000]))
