/* T5 LINE HABIT: Metropolis dealer. Swaps two vords of the same shuffle stratum (page, place in line, first glyph unit, ending piece)
   that sit on different lines, with acceptance exp(change in sum over same-line pairs of W[a][b]).  With W = 0 this is the piece null.
   Build: gcc -O3 -march=native -shared -fPIC -o work/libgibbs.so scripts/linegibbs.c -lm */
#include <stdint.h>
#include <math.h>
static inline uint64_t xs(uint64_t *s) { uint64_t x = *s; x ^= x >> 12; x ^= x << 25; x ^= x >> 27; *s = x; return x * 2685821657736338717ULL; }
int64_t gibbs(int32_t *tok, const int32_t *lstart, const int32_t *llen, const int32_t *sorder, const int32_t *sstart, const int32_t *scount,
              const float *W, int32_t T, int32_t n, int64_t nprop, uint64_t seed)
{
    uint64_t s = seed ? seed : 88172645463325252ULL; int64_t acc = 0;
    for (int64_t it = 0; it < nprop; it++) {
        int32_t i = (int32_t)(xs(&s) % (uint64_t)n), c = scount[i];
        if (c < 2) continue;
        int32_t j = sorder[sstart[i] + (int32_t)(xs(&s) % (uint64_t)c)];
        if (j == i || lstart[i] == lstart[j]) continue;
        int32_t a = tok[i], b = tok[j];
        if (a == b) continue;
        const float *Wa = W + (int64_t)a * T, *Wb = W + (int64_t)b * T; double d = 0.0;
        for (int32_t k = lstart[i], e = k + llen[i]; k < e; k++) if (k != i) d += (double)Wb[tok[k]] - (double)Wa[tok[k]];
        for (int32_t k = lstart[j], e = k + llen[j]; k < e; k++) if (k != j) d += (double)Wa[tok[k]] - (double)Wb[tok[k]];
        if (d >= 0.0 || (double)(xs(&s) >> 11) * (1.0 / 9007199254740992.0) < exp(d)) { tok[i] = b; tok[j] = a; acc++; }
    }
    return acc;
}

/* Width dealer: as above, plus a line-width term.  lsum[first token of line] = sum of vord lengths now in the line, wtar[...] = the
   width the line had in the text under study; energy -bw * sum over lines (lsum - wtar)^2.  W may be NULL (no pair habit). */
int64_t gibbs2(int32_t *tok, const int32_t *lstart, const int32_t *llen, const int32_t *sorder, const int32_t *sstart, const int32_t *scount,
               const float *W, int32_t T, int32_t n, int64_t nprop, uint64_t seed, const float *tlen, double *lsum, const float *wtar, double bw)
{
    uint64_t s = seed ? seed : 88172645463325252ULL; int64_t acc = 0;
    for (int64_t it = 0; it < nprop; it++) {
        int32_t i = (int32_t)(xs(&s) % (uint64_t)n), c = scount[i];
        if (c < 2) continue;
        int32_t j = sorder[sstart[i] + (int32_t)(xs(&s) % (uint64_t)c)];
        int32_t li = lstart[i], lj = lstart[j];
        if (j == i || li == lj) continue;
        int32_t a = tok[i], b = tok[j];
        if (a == b) continue;
        double d = 0.0;
        if (W) {
            const float *Wa = W + (int64_t)a * T, *Wb = W + (int64_t)b * T;
            for (int32_t k = li, e = k + llen[i]; k < e; k++) if (k != i) d += (double)Wb[tok[k]] - (double)Wa[tok[k]];
            for (int32_t k = lj, e = k + llen[j]; k < e; k++) if (k != j) d += (double)Wa[tok[k]] - (double)Wb[tok[k]];
        }
        double dl = (double)tlen[b] - (double)tlen[a];
        if (bw != 0.0 && dl != 0.0) {
            double ei = lsum[li] - (double)wtar[li], ej = lsum[lj] - (double)wtar[lj];
            d -= bw * (((ei + dl) * (ei + dl) - ei * ei) + ((ej - dl) * (ej - dl) - ej * ej));
        }
        if (d >= 0.0 || (double)(xs(&s) >> 11) * (1.0 / 9007199254740992.0) < exp(d)) { tok[i] = b; tok[j] = a; lsum[li] += dl; lsum[lj] -= dl; acc++; }
    }
    return acc;
}
