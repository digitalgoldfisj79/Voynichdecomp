"""Self-test of the T5 library on KNOWN-ANSWER texts only (no Voynich arrangement): reproduces the s40 numbers for register A,
checks that the dealer with W = 0 equals the piece null, and how many sweeps the dealer needs.  Usage: python3 -I s43_selftest.py"""
import sys, time, importlib.util
import numpy as np
spec = importlib.util.spec_from_file_location('H', 'scripts/s43_linehabit.py'); H = importlib.util.module_from_spec(spec); spec.loader.exec_module(H)
L, S = H.L, H.S
forms = L.chain_forms(12000, 20263501); reg = S.register_lines(); A = S.paginate(reg[:len(reg) // 2]); voc = S.ts_types('work/timm_herbal/herbal_selfcite_seed1.txt')
P = H.Prep(S.rank_pages(A, voc, forms)); rng = np.random.default_rng(1)
t0 = time.time(); N0 = P.null(rng, 300); print('register A graded: tokens', P.n, 'types', P.T, 'movable', round(P.movable, 3), 'null time', round(time.time() - t0, 1), 's')
print(' real', N0['real'], '\n null mean', np.round(N0['mean'], 1), '\n null sd', np.round(N0['sd'], 1), '\n z', np.round(N0['z'], 2), ' (s40: real 84979 64522 99459 75204; mean 81875 62197 98417 74289; z +8.07 +7.16 +2.90 +3.12)')
W0 = np.zeros((P.T, P.T), dtype=np.float32)
for sw in (5, 20, 40):
    t0 = time.time(); G = np.array([P.q(P.sample(W0, rng, sw)) for _ in range(150)]); print(f' dealer W=0, {sw} sweeps from a null draw: mean', np.round(G.mean(0), 1), 'sd', np.round(G.std(0, ddof=1), 1), 'z of mean', np.round((G.mean(0) - N0['mean']) / (N0['sd'] / np.sqrt(150)), 2), round(time.time() - t0, 1), 's')
# start from the REAL arrangement with W = 0: how many sweeps until the record signal is gone (mixing time of the dealer)
for sw in (1, 3, 10, 40):
    G = np.array([P.q(P.sample(W0, rng, sw, start=P.tok)) for _ in range(40)]); print(f' dealer W=0 started from the real text, {sw} sweeps: z of same-line Q', np.round((G.mean(0)[:2] - N0['mean'][:2]) / N0['sd'][:2], 2))
Ks = [P.K_copy(), P.K_len()]; print(' habit amounts real', P.kstat(P.tok, Ks))
for beta in ([1.0, 0.0], [0.0, 1.0]):
    W = P.W_of(Ks, beta)
    for sw in (10, 40, 160): Sm = np.array([P.kstat(P.sample(W, rng, sw), Ks) for _ in range(30)]); print(f' beta {beta} sweeps {sw}: habit amounts mean', np.round(Sm.mean(0), 1), 'sd', np.round(Sm.std(0, ddof=1), 1))
