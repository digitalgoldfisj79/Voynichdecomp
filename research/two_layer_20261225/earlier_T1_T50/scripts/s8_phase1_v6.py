"""AGREE Phase 1 variant 6 — whole-manuscript scale (37,478 tokens), section-stratified concordance excess + cluster bootstrap.
DEV = Gart (+ Enikel info). HELD-OUT = Nuremberg Letterbooks 2-5 (run with --heldout, once). VMS SEALED.
Usage: python3 -I s8_phase1_v6.py dev|heldout OUTPKL"""
import sys, os, re, random, pickle
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s7_agree as A, s8_agree_v6 as V6, s7_phase1 as P1
from german_norm import dehyphen, norm_de
VSIZE, NB, NSEC, NCL = 37478, 20, 9, 18
MAXLEV = int(os.environ.get('AGREE_MAXLEV', '-1')); MAXLEV = None if MAXLEV < 0 else MAXLEV
def nlb_lines():
    pages = pickle.load(open('work/nlb_pages.pkl', 'rb')); out = []
    for p in pages:
        txt = dehyphen('\n'.join(p['lines']).replace('ı', 'i'))
        for line in txt.split('\n'):
            ws = [norm_de(w) for w in re.split(r'[\s·/]+', line)]
            ws = [w for w in ws if w and re.search(r'[aeiouy]', w)]
            if ws: out.append(ws)
    return out
def ev(lines, rng):
    D = V6.build(lines, V6.chunk_labels(lines, NSEC), V6.chunk_labels(lines, NCL), max_lev=MAXLEV)
    return V6.score(D, B=300, rng=np.random.default_rng(rng.randrange(1 << 30)))
def summarise(name, rs):
    Z = np.array([r['Z'] for r in rs]); det = np.mean([r['detect'] for r in rs]); E = [r['effect'] for r in rs]
    res = dict(arm=name, medZ=float(np.median(Z)), minZ=float(Z.min()), maxZ=float(Z.max()), det=float(det), medEffect=float(np.median(E)), medN=float(np.median([r['n'] for r in rs])), runs=rs)
    print(f"  {name:42s} n_A~{res['medN']:6.0f}  median Z {res['medZ']:6.2f} [{res['minZ']:6.2f},{res['maxZ']:6.2f}]  detect {res['det']:.2f}  median effect {res['medEffect']:+.4f}", flush=True)
    return res
def evaluate(name, lines, rng, nb=NB):
    return summarise(name, [ev(b, rng) for b in P1.blocks(lines, VSIZE, nb, rng)])
def evaluate_gen(name, make, rng, reps=5, per=4):
    rs = []
    for _ in range(reps):
        L = make(); rs += [ev(b, rng) for b in P1.blocks(L, VSIZE, per, rng)]
    return summarise(name, rs)
def arms_for(P, rng):
    a = {}
    a['P'] = evaluate('P   enciphered', P, rng)
    a['P_pos'] = evaluate('P+  enciphered + VMS line rules', A.positional(P, rng), rng)
    a['N1'] = evaluate("N1' global shuffle, line lengths kept", A.global_shuffle(P, rng), rng)
    a['N2a'] = evaluate("N2a N1' + echo p=0.25", A.echo(A.global_shuffle(P, rng), 0.25, rng), rng)
    a['N2b'] = evaluate("N2b N1' + echo p=0.50", A.echo(A.global_shuffle(P, rng), 0.50, rng), rng)
    def mk():
        s = rng.randrange(0, max(1, len(P) - 300)); return A.positional(A.self_citation(P[s:s + 300], 40000, rng), rng)
    a['N3'] = evaluate_gen("N3' local self-citation x5 + line rules", mk, rng)
    a['N4'] = evaluate('N4  position-preserving shuffle', A.position_shuffle(A.positional(P, rng), rng), rng)
    return a
def main():
    mode, OUT = sys.argv[1:3]; rng = random.Random(20261226 if mode == 'dev' else 20261227); out = {}
    if mode == 'dev':
        print('DEV Gart 1487 (G3)'); P = P1.enc_lines(P1.de_lines('work/gart_ulm_1487_ocr.txt'), P1.K3G); out['Gart'] = arms_for(P, rng)
        E = P1.enc_lines(P1.de_lines('work/enikel_1397.txt'), P1.K3G)
        print('INFO Enikel 1397 (G3), whole text only'); out['Enikel'] = summarise('P   Enikel whole text (17k tokens)', [ev(E, rng)])
        print('DEV (burned held-out) Nuremberg 2-5 (G3)'); N = P1.enc_lines(nlb_lines(), P1.K3G)
        out['NLB'] = {k: f(N, rng) for k, f in (('P', lambda x, r: evaluate('P   Nuremberg 2-5', x, r)), ('N1', lambda x, r: evaluate("N1' Nuremberg global shuffle", A.global_shuffle(x, r), r)), ('N4', lambda x, r: evaluate('N4  Nuremberg position shuffle', A.position_shuffle(A.positional(x, r), r), r)))}
        print('N5 faithful Timm-Schinner streams (Rozanova-Temerev port, shipped seeds)')
        for s in (1, 2, 3):
            L = [l.split() for l in open(f'ext2/voynich-units/data/controls/selfcitation/selfcite_seed{s}.txt') if l.split()]
            out[f'N5_seed{s}'] = summarise(f'N5  Timm-Schinner seed {s} (whole stream)', [ev(L, rng)])
    else:
        L = nlb_lines(); print('HELD-OUT Nuremberg Letterbooks 2-5 (G3), tokens', sum(map(len, L)))
        P = P1.enc_lines(L, P1.K3G); out['NLB'] = arms_for(P, rng)
    pickle.dump(out, open(OUT, 'wb'))
if __name__ == '__main__':
    main()
