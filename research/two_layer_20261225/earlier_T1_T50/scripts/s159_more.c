/* T28b: edges, deep interior and the join across line breaks.
   gcc -O3 -march=native -shared -fPIC -o work/libmore.so scripts/s159_more.c -lm */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
static __thread uint64_t S[2];
static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t nxt(void) { uint64_t a = S[0], b = S[1], r = a + b; b ^= a; S[0] = rotl(a, 24) ^ b ^ (b << 16); S[1] = rotl(b, 37); return r; }
static inline uint32_t below(uint32_t n) { return (uint32_t)(((nxt() >> 32) * (uint64_t)n) >> 32); }
static void sd_(uint64_t s) { S[0] = s * 0x9E3779B97F4A7C15ULL + 1; S[1] = (s ^ 0xD1B54A32D192ED03ULL) * 0xBF58476D1CE4E5B9ULL + 7; for (int i = 0; i < 20; i++) nxt(); }
static double LG[1 << 20]; static int LGn = 0;
static inline double xlx(int c) { if (c < LGn) return LG[c]; return c * log2((double)c); }
void init_log(void) { LG[0] = 0; for (int i = 1; i < (1 << 20); i++) LG[i] = i * log2((double)i); LGn = 1 << 20; }
static double mi(const int *j, int K, int R) {
  long n = 0; double h = 0, ha = 0, hb = 0; int *b = calloc(R, sizeof(int));
  for (int k = 0; k < K; k++) { int a = 0; for (int r = 0; r < R; r++) { int c = j[k * R + r]; if (c) { a += c; b[r] += c; h += xlx(c); } } n += a; ha += xlx(a); }
  for (int r = 0; r < R; r++) hb += xlx(b[r]);
  free(b); if (!n) return 0; return (h - ha - hb + xlx((int)n)) / n; }
static inline int role(int mode, int i, int n) {
  if (mode == 0) { if (i == 1) return 0; if (i == n - 2) return 4; int m = n - 4, t = (int)(3 * (i - 2) / m); return 1 + (t > 2 ? 2 : t); }
  if (mode == 1) return (i < 6 ? i : 6) - 2;
  if (mode == 2) { int c = n - 1 - i; return (c < 6 ? c : 6) - 2; }
  if (mode == 3) return i == 0;
  return i == n - 1; }
/* mode 0 interior (T26 R1), 1 deep from the start (R1b), 2 deep from the end (R1c), 3 line start, 4 line end */
void place(const int *code, const int *len, int nl, int K, int mode, int nmin, int nmax, int nsh, uint64_t seed, double *out) {
  int lo = mode == 0 ? 1 : mode <= 2 ? 2 : 0, tot = 0; sd_(seed); if ((mode == 1 || mode == 2) && nmin < 7) nmin = 7;
  for (int l = 0; l < nl; l++) if (len[l] >= nmin && len[l] <= nmax) tot += len[l] - 2 * lo;
  out[0] = out[1] = 0; out[2] = tot; if (tot < 50) return; int R = mode <= 2 ? 5 : 2;
  int *buf = malloc(tot * 4), *rol = malloc(tot * 4), *st = malloc((nl + 1) * 4), *j = malloc(K * R * 4), p = 0, q = 0, m = 0;
  for (int l = 0; l < nl; l++) { int n = len[l]; if (n >= nmin && n <= nmax) { st[m++] = q; for (int i = lo; i < n - lo; i++) { buf[q] = code[p + i]; rol[q++] = role(mode, i, n); } } p += n; }
  st[m] = q; memset(j, 0, K * R * 4); for (int i = 0; i < q; i++) j[buf[i] * R + rol[i]]++;
  double obs = mi(j, K, R), s1 = 0, s2 = 0;
  for (int t = 0; t < nsh; t++) {
    for (int l = 0; l < m; l++) for (int i = st[l + 1] - 1; i > st[l]; i--) { int k = st[l] + below(i - st[l] + 1), x = buf[i]; buf[i] = buf[k]; buf[k] = x; }
    memset(j, 0, K * R * 4); for (int i = 0; i < q; i++) j[buf[i] * R + rol[i]]++;
    double v = mi(j, K, R); s1 += v; s2 += v * v; }
  s1 /= nsh; out[0] = obs - s1; out[1] = sqrt(fmax(0, (s2 / nsh - s1 * s1) * nsh / (nsh - 1.0))); free(buf); free(rol); free(st); free(j); }
/* join above fixed-marginal shuffles */
static double join1(const int *A, const int *B, int n, int Ka, int Kb, int nsh, int *j, int *b2) {
  if (n < 50) return 0; memset(j, 0, Ka * Kb * 4); for (int i = 0; i < n; i++) j[A[i] * Kb + B[i]]++;
  double obs = mi(j, Ka, Kb), s = 0; memcpy(b2, B, n * 4);
  for (int t = 0; t < nsh; t++) { for (int i = n - 1; i > 0; i--) { int k = below(i + 1), x = b2[i]; b2[i] = b2[k]; b2[k] = x; } memset(j, 0, Ka * Kb * 4); for (int i = 0; i < n; i++) j[A[i] * Kb + b2[i]]++; s += mi(j, Ka, Kb); }
  return obs - s / nsh; }
static void joins(const int *a, const int *b, const int *blk, const int *len, int nl, int N, int Ka, int Kb, int nsh, double *in, double *cr, int *nin, int *ncr, int *w) {
  int *IA = w, *IB = w + N, *CA = w + 2 * N, *CB = w + 3 * N, *b2 = w + 4 * N, *j = w + 5 * N, ni = 0, nc = 0, p = 0;
  for (int l = 0; l < nl; l++) { for (int i = 0; i < len[l]; i++) { int t = p + i; if (t + 1 >= N || blk[t] != blk[t + 1]) continue; if (i < len[l] - 1) { IA[ni] = a[t]; IB[ni++] = b[t + 1]; } else { CA[nc] = a[t]; CB[nc++] = b[t + 1]; } } p += len[l]; }
  *nin = ni; *ncr = nc; *in = join1(IA, IB, ni, Ka, Kb, nsh, j, b2); *cr = join1(CA, CB, nc, Ka, Kb, nsh * 4, j, b2); }
/* out: inside, across, n inside, n across, then per rewrap inside and across */
void cut(const int *a, const int *b, const int *blk, const int *len, int nl, int N, int Ka, int Kb, int nsh, int nrw, uint64_t seed, double *out) {
  sd_(seed); int *w = malloc((5L * N + Ka * Kb) * 4), *a2 = malloc(N * 4), *b2 = malloc(N * 4), *k2 = malloc(N * 4), *l2 = malloc(nl * 4), ni, nc; double in, cr;
  joins(a, b, blk, len, nl, N, Ka, Kb, nsh, &in, &cr, &ni, &nc, w); out[0] = in; out[1] = cr; out[2] = ni; out[3] = nc; memcpy(l2, len, nl * 4);
  for (int t = 0; t < nrw; t++) {
    for (int i = nl - 1; i > 0; i--) { int k = below(i + 1), x = l2[i]; l2[i] = l2[k]; l2[k] = x; }
    int o = below(N); for (int i = 0; i < N; i++) { int s = (i + o) % N; a2[i] = a[s]; b2[i] = b[s]; k2[i] = blk[s]; }
    joins(a2, b2, k2, l2, nl, N, Ka, Kb, nsh, &in, &cr, &ni, &nc, w); out[4 + 2 * t] = in; out[5 + 2 * t] = cr; }
  free(w); free(a2); free(b2); free(k2); free(l2); }
/* keep a share of the line breaks where they are; re-deal line lengths inside each stretch between kept breaks; returns the mode-0 slope */
void keepshare(const int *code, const int *len, int nl, int K, double share, int ndraw, int nsh, uint64_t seed, double *eff) {
  int *l2 = malloc(nl * 4); double o[3];
  for (int d = 0; d < ndraw; d++) { sd_(seed * 1000 + d); memcpy(l2, len, nl * 4); int s = 0;
    for (int i = 1; i <= nl; i++) { int kept = i == nl || (nxt() >> 11) * (1.0 / 9007199254740992.0) < share; if (kept) { for (int k = i - 1; k > s; k--) { int r = s + below(k - s + 1), x = l2[k]; l2[k] = l2[r]; l2[r] = x; } s = i; } }
    place(code, l2, nl, K, 0, 5, 1 << 30, nsh, seed * 7919 + d, o); eff[d] = o[0]; }
  free(l2); }
