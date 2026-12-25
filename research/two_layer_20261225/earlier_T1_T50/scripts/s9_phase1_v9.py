"""AGREE Phase 1 variant 9. Usage: python3 -I s9_phase1_v9.py dev|heldout OUTPKL"""
import sys, os, re, random, pickle
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s7_agree as A, s9_agree_v9 as V9, s7_phase1 as P1, s8_phase1_v6 as P6, s8_agree_v6 as V6, k3_engine as E3
from german_norm import norm_de
from mnl_norm import mnl_lines
VSIZE, NSEC, NCL = 37478, 9, 18
def ev(lines, rng):
    return V9.score(lines, V6.chunk_labels(lines, NSEC), V6.chunk_labels(lines, NCL), S=20, B=300, seed=rng.randrange(1 << 30))
def summarise(name, rs):
    Z = np.array([r['Z'] for r in rs]); E = [r['excess'] for r in rs]
    res = dict(arm=name, medZ=float(np.median(Z)), minZ=float(Z.min()), maxZ=float(Z.max()), det=float(np.mean([r['detect'] for r in rs])), medExcess=float(np.median(E)), medN=float(np.median([r['n'] for r in rs])), runs=rs)
    print(f"  {name:44s} n_A~{res['medN']:6.0f}  median Z {res['medZ']:6.2f} [{res['minZ']:6.2f},{res['maxZ']:6.2f}]  detect {res['det']:.2f}  median excess {res['medExcess']:+.4f}", flush=True)
    return res
def evaluate(name, lines, rng, nb):
    return summarise(name, [ev(b, rng) for b in P1.blocks(lines, VSIZE, nb, rng)])
def evaluate_gen(name, make, rng, reps=5, per=2):
    rs = []
    for _ in range(reps):
        L = make(); rs += [ev(b, rng) for b in P1.blocks(L, VSIZE, per, rng)]
    return summarise(name, rs)
def arms(tag, P, rng, nb, full=True):
    a = {'P': evaluate(f'{tag} P   enciphered', P, rng, nb)}
    a['N1'] = evaluate(f"{tag} N1' global shuffle", A.global_shuffle(P, rng), rng, nb)
    a['N4'] = evaluate(f'{tag} N4  position-preserving shuffle', A.position_shuffle(A.positional(P, rng), rng), rng, nb)
    if full:
        a['P_pos'] = evaluate(f'{tag} P+  enciphered + VMS line rules', A.positional(P, rng), rng, nb)
        a['N2a'] = evaluate(f"{tag} N2a N1' + echo p=0.25", A.echo(A.global_shuffle(P, rng), 0.25, rng), rng, nb)
        a['N2b'] = evaluate(f"{tag} N2b N1' + echo p=0.50", A.echo(A.global_shuffle(P, rng), 0.50, rng), rng, nb)
        def mk():
            s = rng.randrange(0, max(1, len(P) - 300)); return A.positional(A.self_citation(P[s:s + 300], 40000, rng), rng)
        a['N3'] = evaluate_gen(f"{tag} N3' local self-citation x5 + line rules", mk, rng)
    return a
def rem_lines():
    docs = pickle.load(open('work/rem14_docs.pkl', 'rb')); out = []
    for d in docs:
        for l in d['lines']:
            ws = [norm_de(w.replace('\u035b', 'er')) for w in l]; ws = [w for w in ws if w and re.search(r'[aeiouy]', w)]
            if ws: out.append(ws)
    return out
def ref_lines():
    docs = pickle.load(open('work/ref1350_1500_docs.pkl', 'rb')); out = []
    for d in docs:
        for l in d['lines']:
            ws = [norm_de(w.replace('\u035b', 'er')) for w in l]; ws = [w for w in ws if w and re.search(r'[aeiouy]', w)]
            if ws: out.append(ws)
    return out
def main():
    mode, OUT = sys.argv[1:3]; out = {}
    if mode == 'devB':
        rng = random.Random(20261230)
        out['ReM'] = arms('ReM14', P1.enc_lines(rem_lines(), E3.load('key_g3rem')), rng, 20)
    elif mode == 'ref':
        rng = random.Random(20261231); L = ref_lines(); print('HELD-OUT ReF 1350-1500 manuscripts, tokens', sum(map(len, L)))
        out['ReF'] = arms('ReF', P1.enc_lines(L, E3.load('key_g3rem')), rng, 20)
    elif mode == 'dev':
        rng = random.Random(20261228)
        out['Gart'] = arms('Gart', P1.enc_lines(P1.de_lines('work/gart_ulm_1487_ocr.txt'), P1.K3G), rng, 20)
        out['NLB'] = arms('Nbg2-5', P1.enc_lines(P6.nlb_lines(), P1.K3G), rng, 10, full=False)
        out['Enikel'] = summarise('Enikel P whole text', [ev(P1.enc_lines(P1.de_lines('work/enikel_1397.txt'), P1.K3G), rng)])
        mnl = []
        for c in ('karelendeelegast_B', 'scolastica_B', 'dietschecatoen_A', 'martijn_Y'): mnl += mnl_lines(f'ctrl_mnl/{c}.txt')
        out['MNL'] = summarise('Middle Dutch P whole text', [ev(P1.enc_lines(mnl, E3.load('key_g3mnl')), rng)])
        for s in (1, 2, 3):
            L = [l.split() for l in open(f'ext2/voynich-units/data/controls/selfcitation/selfcite_seed{s}.txt') if l.split()]
            out[f'N5_{s}'] = summarise(f'N5  Timm-Schinner seed {s} (whole stream)', [ev(L, rng)])
    else:
        rng = random.Random(20261229); L = rem_lines(); print('HELD-OUT ReM 14th c., tokens', sum(map(len, L)))
        out['ReM'] = arms('ReM14', P1.enc_lines(L, E3.load('key_g3rem')), rng, 20)
    pickle.dump(out, open(OUT, 'wb'))
if __name__ == '__main__':
    main()
