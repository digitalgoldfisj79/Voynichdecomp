import sys, random, pickle, numpy as np, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/claude/fresh_20261223/scripts')
from t57_two_leaves import *
from t55_card import card
from t53_auc_real import chunks, auc
ROWS = ['join', 'line', 'types', 'one-offs', 'length', 'pairing']; FE = ['length', 'lenSD', 'pairing', 'types', 'once', 'H1', 'H2', 'maxchar']
lo = np.array([0.5, 0.5, 0.75, 0.75, 0.9, 0.5]); hi = np.array([1.5, 1.5, 1.25, 1.25, 1.1, 1.5])
pages = parse(); rng = random.Random(9292); plain = lambda L: [[l for _, l in ls] for _, ls in L]
A, B = halves_B(); by = lambda i, l: sorted([f for f, p in pages.items() if p['I'] == i and p['L'] == l], key=fkey)
S = {k: [(f, l) for f, l in layout(pages, v) if l] for k, v in dict(A=A, B=B, bath=by('B', 'B'), stars=by('S', 'B'), HA=by('H', 'A'), HB=sorted(A + B, key=fkey)).items()}
print({k: (len(v), sum(len(l) for _, ls in v for _, l in ls)) for k, v in S.items()})
jab = [said_pages(f'T41__build_jab_{i}.said.txt') for i in range(5)]; jba = [said_pages(f'T41__build_jba_{i}.said.txt') for i in range(5)]; t18 = said_pages('T18_build.said.txt'); pB, pA = props_of(jab + jba), props_of([t18]); R = {}
def run(name, frm, targets, props):
    l1, l2 = leaves(S[frm], props, 'P36'); res, texts = {}, []
    for on, cont in targets.items():
        ref = card(plain(S[on])); rows = []
        for d in range(5):
            P, sd = write(S[on], content_for(S[on], cont[d]), l1, l2, 'P36', 3, rng); a, b = readback(P, sd, l1); assert a == b; rows.append(card(P) / ref); texts.append((on, d, P))
        res[on] = (np.mean(rows, 0), np.std(rows, 0, ddof=1))
    ok = np.all([(m >= lo) & (m <= hi) for m, _ in res.values()], 0); R[name] = {k: (m.tolist(), s.tolist()) for k, (m, s) in res.items()}
    print(f"{name}: " + ' | '.join(f"on {k} {m.round(2).tolist()} SD {s.round(2).tolist()}" for k, (m, s) in res.items()) + f" | HELD {int(ok.sum())} {[r for r, x in zip(ROWS, ok) if x]}", flush=True); return texts
run('leaves from BATHING pages', 'bath', {'A': jba, 'B': jab}, pB); run('leaves from STAR pages', 'stars', {'A': jba, 'B': jab}, pB); run('leaves from language B HERBAL, on herbal A', 'HB', {'HA': [t18] * 5}, pA)
H = pickle.load(open('/home/claude/fresh_20261223/work/t57_held.pkl', 'rb'))
for sec, frm in (('LANGUAGE B', (('A', 'B', jab), ('B', 'A', jba))),):
    real = chunks([w for pg in plain(S['HB']) for l in pg for w in l]); Y = []
    for d in range(5):
        W = {}
        for f0, on, cont in frm:
            l1, l2 = leaves(S[f0], pB, 'P36'); P, _ = write(S[on], content_for(S[on], cont[d]), l1, l2, 'P36', 3, rng); W.update({f: pg for (f, _), pg in zip(S[on], P)})
        Y.append(chunks([w for f in sorted(W, key=fkey) for l in W[f] for w in l]))
    print('classifier, language B: means real', dict(zip(FE, real.mean(0).round(3).tolist())), '\n   build', dict(zip(FE, np.mean([y.mean(0) for y in Y], 0).round(3).tolist())))
    al = {FE[i]: float(np.mean([auc(real[:, [i]], y[:, [i]]) for y in Y])) for i in range(8)}; ou = {FE[i]: float(np.mean([auc(np.delete(real, i, 1), np.delete(y, i, 1)) for y in Y])) for i in range(8)}
    print('   alone', {k: round(v, 2) for k, v in al.items()}, '\n   left out', {k: round(v, 3) for k, v in ou.items()}); R['clf_B'] = dict(alone=al, left_out=ou, real=real.mean(0).tolist(), build=np.mean([y.mean(0) for y in Y], 0).tolist())
s = H['LANGUAGE B HERBAL']['sample']; print('sample:', [' '.join(l) for l in s[0][:4]])
l1, l2 = leaves(S['A'], pB, 'P36'); print('list, first 12:', list(l1.items())[:12]); print("row after -y:", [l2['y'][(1, k)] or '-' for k in range(1, 7)], [l2['y'][(3, k)] or '-' for k in range(1, 7)], [l2['y'][(6, k)] or '-' for k in range(1, 7)])
import csv; w = csv.writer(open('/home/claude/fresh_20261223/T57_leaf1_list.csv', 'w')); w.writerow(['property', 'sign']); w.writerows(l1.items())
w = csv.writer(open('/home/claude/fresh_20261223/T57_leaf2_fronts.csv', 'w')); w.writerow(['row', 'first die'] + [f'second die {k}' for k in range(1, 7)])
for r in l2: w.writerows([[{'para': 'paragraph start', 'line': 'line start', 'other': 'after anything else'}.get(r, 'after -' + r), a] + [l2[r][(a, b)] or '(none)' for b in range(1, 7)] for a in range(1, 7)])
pickle.dump(R, open('/home/claude/fresh_20261223/work/t57_bounds.pkl', 'wb'))
