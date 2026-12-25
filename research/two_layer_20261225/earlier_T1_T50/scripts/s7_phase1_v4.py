"""AGREE Phase 1 variant 4 — collapsed groups, position-stratified null, clean negatives. DEV = Gart + Enikel. VMS SEALED.
Usage: python3 -I s7_phase1_v4.py GART ENIKEL LATINPKL OUTPKL"""
import sys, os, random, pickle
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s7_agree as A
import s7_phase1 as P1
VSIZE, NB = 10382, 20
def evaluate(name, lines, rng, R=300, **kw):
    Z, E, N = [], [], []
    for b in P1.blocks(lines, VSIZE, NB, rng):
        r = A.run4(b, R=R, seed=rng.randrange(1 << 30), **kw); Z.append(r['Z']); E.append(r['effect']); N.append(r['n'])
    Z = np.array(Z)
    res = dict(arm=name, medZ=float(np.median(Z)), minZ=float(Z.min()), maxZ=float(Z.max()), det=float((Z >= 3).mean()), medEffect=float(np.median(E)), medN=float(np.median(N)), Z=Z.tolist(), E=E)
    print(f"  {name:36s} n_A~{res['medN']:6.0f}  median Z {res['medZ']:6.2f} [{res['minZ']:6.2f},{res['maxZ']:6.2f}]  detect(Z>=3) {res['det']:.2f}  median effect {res['medEffect']:.4f} bits", flush=True)
    return res
def arms_for(P, rng):
    a = {}
    a['P'] = evaluate('P   enciphered', P, rng)
    a['N1'] = evaluate("N1' global shuffle, line lengths kept", A.global_shuffle(P, rng), rng)
    a['N2a'] = evaluate("N2a N1' + echo p=0.25", A.echo(A.global_shuffle(P, rng), 0.25, rng), rng)
    a['N2b'] = evaluate("N2b N1' + echo p=0.50", A.echo(A.global_shuffle(P, rng), 0.50, rng), rng)
    a['N3'] = evaluate("N3' self-citation + VMS line rules", A.positional(A.self_citation(P[:300], 22000, rng), rng), rng)
    a['N4'] = evaluate('N4  position-preserving shuffle', A.position_shuffle(A.positional(P, rng), rng), rng)
    return a
def main():
    GART, EN, LAT, OUT = sys.argv[1:5]
    rng = random.Random(20261223); out = {}
    for tag, path in (('DEV Gart 1487', GART), ('DEV Enikel 1397', EN)):
        print(f'\n{tag}'); P = P1.enc_lines(P1.de_lines(path), P1.K3G); out[tag] = arms_for(P, rng)
        out[tag]['P_pos'] = evaluate('P+  enciphered + VMS line rules', A.positional(P, rng), rng)
    lat = pickle.load(open(LAT, 'rb')); LL = [lat[i:i + 8] for i in range(0, len(lat), 8)]
    print('\nINFO'); out['INFO Latin'] = evaluate('K3-enciphered Latin (info)', P1.enc_lines(LL, P1.K3L), rng)
    pickle.dump(out, open(OUT, 'wb'))
if __name__ == '__main__':
    main()
