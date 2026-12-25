/* T28: the frozen T26 interior-place count R1 (s147_row_test.py), in C.
   words with index 1..n-2 of lines of n >= nmin (and <= nmax); roles: 0 second, 1 early, 2 middle, 3 late, 4 penultimate.
   gcc -O3 -march=native -shared -fPIC -o work/libslope.so scripts/s154_slope.c -lm */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
static uint64_t S[2];
static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t nxt(void) { uint64_t a = S[0], b = S[1], r = a + b; b ^= a; S[0] = rotl(a, 24) ^ b ^ (b << 16); S[1] = rotl(b, 37); return r; }
static inline uint32_t below(uint32_t n) { return (uint32_t)(((nxt() >> 32) * (uint64_t)n) >> 32); }
void seed_rng(uint64_t s) { S[0] = s * 0x9E3779B97F4A7C15ULL + 1; S[1] = (s ^ 0xD1B54A32D192ED03ULL) * 0xBF58476D1CE4E5B9ULL + 7; for (int i = 0; i < 20; i++) nxt(); }
static inline int role5(int i, int n) { if (i == 1) return 0; if (i == n - 2) return 4; int m = n - 4, t = (int)(3 * (i - 2) / m); return 1 + (t > 2 ? 2 : t); }
static double mi(const int *j, int K, int R) {
  double n = 0, h = 0; double a[4096] = {0}, b[64] = {0};
  for (int k = 0; k < K; k++) for (int r = 0; r < R; r++) { int c = j[k * R + r]; if (c) { n += c; a[k] += c; b[r] += c; h += c * log2((double)c); } }
  if (n == 0) return 0; double ha = 0, hb = 0;
  for (int k = 0; k < K; k++) if (a[k] > 0) ha += a[k] * log2(a[k]);
  for (int r = 0; r < R; r++) if (b[r] > 0) hb += b[r] * log2(b[r]);
  return (h - ha - hb + n * log2(n)) / n; }
/* code: all words in order; len: words per line; returns observed count minus the shuffle mean, the shuffle SD, and the number of interior words */
static void r1(const int *code, const int *len, int nl, int K, int nmin, int nmax, int nsh, double *eff, double *sd, int *nw) {
  int tot = 0; for (int l = 0; l < nl; l++) if (len[l] >= nmin && len[l] <= nmax) tot += len[l] - 2;
  *nw = tot; *eff = 0; *sd = 0; if (tot < 50) return;
  int *buf = malloc(tot * sizeof(int)), *rol = malloc(tot * sizeof(int)), *st = malloc((nl + 1) * sizeof(int)), *j = malloc(K * 5 * sizeof(int)); int p = 0, q = 0, m = 0;
  for (int l = 0; l < nl; l++) { int n = len[l]; if (n >= nmin && n <= nmax) { st[m++] = q; for (int i = 1; i < n - 1; i++) { buf[q] = code[p + i]; rol[q++] = role5(i, n); } } p += n; }
  st[m] = q; memset(j, 0, K * 5 * sizeof(int)); for (int i = 0; i < q; i++) j[buf[i] * 5 + rol[i]]++;
  double obs = mi(j, K, 5), s1 = 0, s2 = 0;
  for (int t = 0; t < nsh; t++) {
    for (int l = 0; l < m; l++) for (int i = st[l + 1] - 1; i > st[l]; i--) { int k = st[l] + below(i - st[l] + 1), x = buf[i]; buf[i] = buf[k]; buf[k] = x; }
    memset(j, 0, K * 5 * sizeof(int)); for (int i = 0; i < q; i++) j[buf[i] * 5 + rol[i]]++;
    double v = mi(j, K, 5); s1 += v; s2 += v * v; }
  s1 /= nsh; *eff = obs - s1; *sd = sqrt(fmax(0, (s2 / nsh - s1 * s1) * nsh / (nsh - 1.0))); free(buf); free(rol); free(st); free(j); }
void slope(const int *code, const int *len, int nl, int K, int nmin, int nmax, int nsh, uint64_t seed, double *out) { double e, s; int n; seed_rng(seed); r1(code, len, nl, K, nmin, nmax, nsh, &e, &s, &n); out[0] = e; out[1] = s; out[2] = n; }
/* same words, same order, line lengths dealt again over the whole text, random starting offset (the words cut off are put at the end) */
void rewrap(const int *code, const int *len, int nl, int K, int nmin, int nmax, int nsh, int nrw, uint64_t seed, double *eff) {
  int N = 0; double e, s; int n; for (int l = 0; l < nl; l++) N += len[l]; int *c2 = malloc(N * sizeof(int)), *l2 = malloc(nl * sizeof(int)); memcpy(l2, len, nl * sizeof(int)); seed_rng(seed);
  for (int t = 0; t < nrw; t++) {
    for (int i = nl - 1; i > 0; i--) { int k = below(i + 1), x = l2[i]; l2[i] = l2[k]; l2[k] = x; }
    int off = below(N); memcpy(c2, code + off, (N - off) * sizeof(int)); memcpy(c2 + N - off, code, off * sizeof(int));
    r1(c2, l2, nl, K, nmin, nmax, nsh, &e, &s, &n); eff[t] = e; }
  free(c2); free(l2); }
