"""Fresh look, step 1 (DESCRIPTIVE SCREEN, post hoc): rank-frequency profiles of the four concept roles in historical herbals
against the four P70 slots of Voynich vords. For each (role source, slot section) pair: sorted-share vectors, total-variation
distance, and a Monte Carlo p = P(TV of a size-n sample from the slot profile, re-sorted, >= observed TV).
Usage: python3 -I s20_rank_profiles.py OUTPKL"""
import sys, csv, json, re, pickle, collections
import numpy as np
OUT = sys.argv[1]; rng = np.random.default_rng(20261350)
sp = lambda s: [x.strip() for x in s.split('|') if x.strip()]
roles = {}
rows = list(csv.DictReader(open('src/Herbal_bundles.csv', encoding='utf-8-sig')))
for nm, sub in (('PsApul all', rows), ('PsApul audit', [r for r in rows if r['study'] == 'audit']), ('PsApul extension', [r for r in rows if r['study'] != 'audit'])):
    for c, col in (('topic', 'topics'), ('material', 'material'), ('prep', 'preparation'), ('admin', 'administration_104')):
        roles[(nm, c)] = collections.Counter(x for r in sub for x in sp(r[col]))
H = json.load(open('dl_gpt/slots/input/historical.json'))
PFX = {'part': 'material', 'prep': 'prep', 'admin': 'admin', 'med': 'topic'}
for nm, tx in H['texts'].items():
    for ent in tx.values():
        for w, g in ent:
            if g and g.split('/')[0] in PFX and g in H['p104']: roles.setdefault((nm, PFX[g.split('/')[0]]), collections.Counter())[g] += 1
R = pickle.load(open('ext/Voynichdecomp/enriched_records.pkl', 'rb')); lang = json.load(open('work/zl3b_folio_lang.json'))
fnum = lambda f: int(re.match(r'f(\d+)', f).group(1)); herb = lambda f: (1 <= fnum(f) <= 57 and f != 'f57v') or fnum(f) in (65, 66)
L = lambda f: lang.get(f, ['?'])[0]
secs = {'herbal A': [r for r in R if herb(r['folio']) and L(r['folio']) == 'A'], 'herbal B': [r for r in R if herb(r['folio']) and L(r['folio']) == 'B'],
        'pharma': [r for r in R if r['section'] == 'Pharmaceutical'], 'bathing': [r for r in R if r['section'] == 'Balneological'], 'stars': [r for r in R if r['section'] == 'Stars']}
slots = {(s, k): collections.Counter(r[k] for r in v if r[k] not in ('∅', '', None)) for s, v in secs.items() for k in ('prefix', 'gallows', 'core', 'suffix', 'sfx_fam')}
def srt(c):
    v = np.array(sorted(c.values(), reverse=True), float); return v / v.sum()
def tv(p, q):
    K = max(len(p), len(q)); a = np.zeros(K); b = np.zeros(K); a[:len(p)] = p; b[:len(q)] = q; return 0.5 * np.abs(a - b).sum()
def mc(n, q, obs, reps=4000):
    sims = rng.multinomial(n, q, size=reps); sims = -np.sort(-sims, axis=1) / n
    return float(np.mean(0.5 * np.abs(sims - q).sum(axis=1) >= obs))
res = {}
for (src, role), c in roles.items():
    n = sum(c.values())
    if n < 30: continue
    p = srt(c)
    for (sec, slot), s in slots.items():
        q = srt(s); d = tv(p, q); res[(src, role, sec, slot)] = dict(n=n, k_role=len(c), k_slot=len(s), tv=d, p=mc(n, q, d) if len(q) <= 60 else None, top3_role=p[:3].round(3).tolist(), top3_slot=q[:3].round(3).tolist())
pickle.dump(dict(res=res, roles={k: dict(v) for k, v in roles.items()}, slots={k: dict(v) for k, v in slots.items()}), open(OUT, 'wb'))
print('role profiles (sorted shares):')
for (src, role), c in sorted(roles.items(), key=lambda x: (x[0][1], x[0][0])):
    if sum(c.values()) >= 30 and role != 'topic': print(f'  {role:8s} {src:18s} n {sum(c.values()):5d} k {len(c):2d}  ' + ' '.join(f'{x:.3f}' for x in srt(c)[:8]) + '   ' + ', '.join(f'{a.split("/")[-1]} {b}' for a, b in c.most_common(5)))
print('slot profiles (sorted shares):')
for (sec, slot), s in slots.items():
    if slot != 'core': print(f'  {slot:8s} {sec:9s} n {sum(s.values()):5d} k {len(s):2d}  ' + ' '.join(f'{x:.3f}' for x in srt(s)[:8]) + '   ' + ', '.join(f'{a} {b}' for a, b in s.most_common(8)))
print('closest slot profile for each role source (herbal A and B only), by TV:')
for (src, role), c in sorted(roles.items(), key=lambda x: (x[0][1], x[0][0])):
    if sum(c.values()) < 30 or role == 'topic': continue
    cand = sorted(((v['tv'], sec, slot, v['p']) for (s2, r2, sec, slot), v in res.items() if (s2, r2) == (src, role) and sec in ('herbal A', 'herbal B') and slot != 'core'))
    print(f'  {role:8s} {src:18s} ' + ' | '.join(f'{slot}/{sec} TV {d:.3f} p {p:.3f}' for d, sec, slot, p in cand[:4]))
