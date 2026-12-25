"""AGREE variant 5 HELD-OUT pair: Middle Dutch, G3-MNL. Run once. Usage: python3 -I s7_heldout_v5.py MNLDIR OUTPKL"""
import sys, os, random, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s7_phase1 as P1, s7_phase1_v5 as V5, k3_engine as E3
from mnl_norm import mnl_lines
MNLDIR, OUT = sys.argv[1:3]
K = E3.load('key_g3mnl')
lines = []
for c in ('karelendeelegast_B', 'scolastica_B', 'dietschecatoen_A', 'martijn_Y'): lines += mnl_lines(os.path.join(MNLDIR, c + '.txt'))
P = P1.enc_lines(lines, K)
print('HELD-OUT Middle Dutch (G3-MNL), tokens', sum(map(len, P)))
rng = random.Random(20261225)
out = V5.arms_for(P, rng)
pickle.dump(out, open(OUT, 'wb'))
