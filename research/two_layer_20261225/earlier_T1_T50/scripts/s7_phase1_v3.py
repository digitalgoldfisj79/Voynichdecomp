"""AGREE Phase 1 variant 3 — collapsed final groups (N/Y/L/R/O). DEV ONLY (Gart + Enikel; Enikel burned as held-out). VMS SEALED.
Usage: python3 -I s7_phase1_v3.py GART ENIKEL LATINPKL OUTPKL"""
import sys, os, random, pickle
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s7_agree as A, k3_engine as E3
import s7_phase1 as P1  # reuse loaders (module guarded below)
def main():
    GART, EN, LAT, OUT = sys.argv[1:5]
    rng = random.Random(20261222); out = {}
    kw = dict(fin=A.g5)
    for tag, path in (('DEV Gart 1487', GART), ('DEV Enikel 1397', EN)):
        print(f'\n{tag}'); raw = P1.de_lines(path); P = P1.enc_lines(raw, P1.K3G); arms = {}
        arms['P'] = P1.evaluate('P  G3-enciphered', P, rng, **kw)
        arms['N1'] = P1.evaluate('N1 line-shuffled', A.line_shuffle(P, rng), rng, **kw)
        arms['N2a'] = P1.evaluate('N2a shuffled + echo p=0.25', A.echo(A.line_shuffle(P, rng), 0.25, rng), rng, **kw)
        arms['N2b'] = P1.evaluate('N2b shuffled + echo p=0.50', A.echo(A.line_shuffle(P, rng), 0.50, rng), rng, **kw)
        arms['N3'] = P1.evaluate('N3 self-citation', A.self_citation(P[:300], 22000, rng), rng, **kw)
        out[tag] = arms
    lat = pickle.load(open(LAT, 'rb')); LL = [lat[i:i + 8] for i in range(0, len(lat), 8)]
    print('\nINFO'); out['INFO Latin'] = P1.evaluate('K3-enciphered Latin (info)', P1.enc_lines(LL, P1.K3L), rng, **kw)
    pickle.dump(out, open(OUT, 'wb'))
if __name__ == '__main__':
    main()
