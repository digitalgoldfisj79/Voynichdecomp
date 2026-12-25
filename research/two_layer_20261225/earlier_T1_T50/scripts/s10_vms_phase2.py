"""AGREE Phase 2 on the Voynich (variant 10, frozen). Usage:
  python3 -I s10_vms_phase2.py power OUTPKL      # planted-agreement calibration on the VMS (existing d-successor link destroyed first)
  python3 -I s10_vms_phase2.py real OUTPKL       # the registered real run + registered sensitivity checks
Requires AGREE_WINDOW=2 AGREE_LENS=0 in the environment (checked)."""
import sys, os, re, json, random, pickle
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
assert os.environ.get('AGREE_WINDOW') == '2' and os.environ.get('AGREE_LENS', '0') == '0'
import s7_agree as A, s9_agree_v9 as V9
SLIM = 'ext/Voynichdecomp/voynich_transcriptions_slim.json'; SECMAP = 'work/vms_folio_section.json'
QUIRES = [(1, 8), (9, 16), (17, 24), (25, 32), (33, 40), (41, 48), (49, 56), (57, 66), (67, 68), (69, 70), (71, 72), (73, 74),
          (75, 84), (85, 86), (87, 90), (91, 92), (93, 96), (97, 98), (99, 102), (103, 116)]
def fnum(f): return int(re.match(r'f(\d+)', f).group(1))
def quire(f):
    n = fnum(f)
    for i, (a, b) in enumerate(QUIRES):
        if a <= n <= b: return f'Q{i + 1}'
    return 'Q?'
def vms_lines(p_only=False, frame='ZLZB'):
    d = json.load(open(SLIM)); sm = json.load(open(SECMAP))
    by_num = {}
    for f, s in sm.items(): by_num.setdefault(fnum(f), s)
    L, S, C, U = [], [], [], []
    for fol, recs in d['pages'].items():
        sec = sm.get(fol) or by_num.get(fnum(fol), 'Unknown')
        for ln, rec in recs.items():
            t = rec.get('t', {}).get(frame)
            if not t: continue
            u = rec.get('u', '')
            if p_only and 'P' not in u: continue
            seg = []
            for tok in re.split(r'[ .]+', t):          # any non-[a-z] token (uncertain reading) breaks adjacency
                if tok and re.fullmatch(r'[a-z]+', tok): seg.append(tok)
                else:
                    if len(seg) >= 1: L.append(seg); S.append(sec); C.append(quire(fol)); U.append(u)
                    seg = []
            if seg: L.append(seg); S.append(sec); C.append(quire(fol)); U.append(u)
    return L, S, C, U
GERMAN_EQ = 0.0453     # ReF held-out P median excess (registered before any VMS run)
def main():
    mode, OUT = sys.argv[1:3]
    if mode == 'frames':
        out = {}
        for fr in ('ZLZI', 'TTLI', 'GLLI', 'VDRB'):
            L, S, C, U = vms_lines(frame=fr)
            r = V9.score(L, S, C, S=50, B=300, seed=20261236); out[fr] = r
            print(f'  frame {fr}: tokens {sum(map(len, L))}  n {r["n"]}  excess {r["excess"]:+.4f}  sd {r["sd_shuf"]:.4f}  Z {r["Z"]:6.2f}  CIlo {r["ci_lo"]:+.4f}', flush=True)
        pickle.dump(out, open(OUT, 'wb')); return
    L, S, C, U = vms_lines()
    print('VMS ZLZB segments', len(L), 'tokens', sum(map(len, L)), 'd-words', sum(bool(A.A_RE.match(w)) for l in L for w in l), flush=True)
    if mode == 'power':
        rng = random.Random(20261232); res = {}
        for pi in (0.0, 0.1, 0.2, 0.3, 0.4, 0.6):
            runs = []
            for r in range(20):
                P = A.plant(L, pi, rng)
                runs.append(V9.score(P, S, C, S=20, B=200, seed=rng.randrange(1 << 30)))
            ex = np.array([x['excess'] for x in runs]); det = np.mean([x['Z'] >= 5 and x['ci_lo'] > 0 for x in runs])
            res[pi] = dict(runs=runs, med_excess=float(np.median(ex)), det5=float(det), medZ=float(np.median([x['Z'] for x in runs])))
            print(f'  planted pi={pi:.2f}: median excess {np.median(ex):+.4f}  median Z {res[pi]["medZ"]:6.2f}  detection(Z>=5 & CI>0) {det:.2f}', flush=True)
        pickle.dump(res, open(OUT, 'wb'))
    else:
        out = {}
        out['primary'] = V9.score(L, S, C, S=200, B=1000, seed=20261233)
        print('PRIMARY', {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out['primary'].items()}, flush=True)
        out['seeds'] = [V9.score(L, S, C, S=20, B=200, seed=s) for s in range(1, 11)]
        print('SEED STABILITY Z:', [round(x['Z'], 2) for x in out['seeds']], flush=True)
        Lp, Sp, Cp, _ = vms_lines(p_only=True)
        out['p_only'] = V9.score(Lp, Sp, Cp, S=100, B=500, seed=20261234)
        print('SENS paragraph-only', {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out['p_only'].items()}, flush=True)
        out['by_section'] = {}
        for sec in sorted(set(S)):
            idx = [i for i, s in enumerate(S) if s == sec]
            Ls = [L[i] for i in idx]; Cs = [C[i] for i in idx]
            nA = sum(bool(A.A_RE.match(w)) for l in Ls for w in l[:-1])
            if nA < 100 or len(set(Cs)) < 2: continue
            out['by_section'][sec] = V9.score(Ls, [sec] * len(Ls), Cs, S=50, B=300, seed=20261235)
            r = out['by_section'][sec]; print(f'  section {sec:15s} n {r["n"]:5d}  excess {r["excess"]:+.4f}  Z {r["Z"]:6.2f}', flush=True)
        pickle.dump(out, open(OUT, 'wb'))
if __name__ == '__main__':
    main()
