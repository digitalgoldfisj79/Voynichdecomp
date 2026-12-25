/* T35: ink level along a line.  States on a grid.  Into each window: (1) drift: x' ~ N(x - d, t); (2) wobble, up or down alike: x' ~ N(x, w); (3) dip, up only: x' ~ N(mF, sF) cut to x' > x.
   kind of step: 1 inside a vord, 2 over a space, 3 first window of a line.  gcc -O3 -march=native -ffast-math -shared -fPIC -o s242_level.so s242_level.c -lm -fopenmp */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#define G 97
#define LO -1.6
#define HI 1.3
typedef struct { double N[G][G], W[G][G], D[G][G]; double pd[3], pw[3]; double pi[G]; } M;
static double gx(int i) { return LO + (HI - LO) * i / (G - 1); }
static void build(const double *p, M *m) {
  double d = p[0], t = exp(p[1]), w = exp(p[2]), mF = p[7], sF = exp(p[8]), m0 = p[10], s0 = exp(p[11]);
  m->pw[1] = 1 / (1 + exp(-p[3])); m->pw[2] = 1 / (1 + exp(-p[4])); m->pd[1] = 1 / (1 + exp(-p[5])); m->pd[2] = 1 / (1 + exp(-p[6]));
  double z = 0; for (int i = 0; i < G; i++) { double a = (gx(i) - m0) / s0; m->pi[i] = exp(-.5 * a * a) + 1e-9; z += m->pi[i]; } for (int i = 0; i < G; i++) m->pi[i] /= z;
  for (int i = 0; i < G; i++) { double x = gx(i), a = 0, b = 0, c = 0;
    for (int j = 0; j < G; j++) { double y = gx(j), u = (y - x + d) / t, v = (y - x) / w, f = (y - mF) / sF; m->N[i][j] = exp(-.5 * u * u) + 1e-12; m->W[i][j] = exp(-.5 * v * v) + 1e-12; m->D[i][j] = j > i ? exp(-.5 * f * f) + 1e-12 : 0; a += m->N[i][j]; b += m->W[i][j]; c += m->D[i][j]; }
    for (int j = 0; j < G; j++) { m->N[i][j] /= a; m->W[i][j] /= b; if (c > 0) m->D[i][j] /= c; else m->D[i][j] = i == j; } }
}
static void emit(double y, double s, double *e) { if (isnan(y)) { for (int i = 0; i < G; i++) e[i] = 1; return; } for (int i = 0; i < G; i++) { double z = (y - gx(i)) / s; e[i] = pow(1 + z * z / 5., -3.) / s; } }
/* y, kind: all windows of all lines in a row; start[l]..start[l+1].  post (n) chance of a dip into the window; postm: same, the windows on both sides unused; lev: mean level.  Pass NULL to get only the likelihood */
double level(const double *p, int nl, const int *start, const double *y, const int *kind, double *post, double *postm, double *lev) {
  M *m = malloc(sizeof(M)); build(p, m); double s = exp(p[9]), ll = 0; double (*T)[G][G] = malloc(3 * sizeof(double[G][G]));
  for (int k = 1; k <= 2; k++) for (int i = 0; i < G; i++) for (int j = 0; j < G; j++) T[k][i][j] = (1 - m->pw[k] - m->pd[k]) * m->N[i][j] + m->pw[k] * m->W[i][j] + m->pd[k] * m->D[i][j];
  #pragma omp parallel for reduction(+:ll) schedule(dynamic, 16)
  for (int l = 0; l < nl; l++) { int a = start[l], n = start[l + 1] - a; if (n <= 0) continue; double (*A)[G] = malloc(n * sizeof(double[G])), (*E)[G] = malloc(n * sizeof(double[G]));
    for (int t = 0; t < n; t++) { emit(y[a + t], s, E[t]); double b[G]; if (t == 0) memcpy(b, m->pi, sizeof b); else { memset(b, 0, sizeof b); const double (*Q)[G] = (const double (*)[G])T[kind[a + t]]; for (int i = 0; i < G; i++) { double q = A[t - 1][i]; if (q < 1e-9) continue; for (int j = 0; j < G; j++) b[j] += q * Q[i][j]; } } double c = 0; for (int j = 0; j < G; j++) { b[j] *= E[t][j]; c += b[j]; } for (int j = 0; j < G; j++) A[t][j] = b[j] / c; ll += log(c); }
    if (post) { double (*B)[G] = malloc(n * sizeof(double[G])); for (int j = 0; j < G; j++) B[n - 1][j] = 1;
      for (int t = n - 1; t > 0; t--) { const double (*Q)[G] = (const double (*)[G])T[kind[a + t]]; double e[G], c = 0; for (int j = 0; j < G; j++) e[j] = E[t][j] * B[t][j]; for (int i = 0; i < G; i++) { double q = 0; for (int j = 0; j < G; j++) q += Q[i][j] * e[j]; B[t - 1][i] = q; c += q; } for (int i = 0; i < G; i++) B[t - 1][i] *= G / c; }
      for (int t = 0; t < n; t++) { double c = 0, u = 0; for (int j = 0; j < G; j++) { double q = A[t][j] * B[t][j]; c += q; u += q * gx(j); } lev[a + t] = u / c; post[a + t] = postm[a + t] = 0; if (!t) continue; int k = kind[a + t];
        for (int mk = 0; mk < 2; mk++) { double f[G], e[G], al = 0, di = 0; if (!mk) memcpy(f, A[t - 1], sizeof f); else if (t < 2) for (int i = 0; i < G; i++) f[i] = m->pi[i]; else { memset(f, 0, sizeof f); const double (*Q)[G] = (const double (*)[G])T[kind[a + t - 1]]; for (int i = 0; i < G; i++) { double q = A[t - 2][i]; if (q < 1e-9) continue; for (int j = 0; j < G; j++) f[j] += q * Q[i][j]; } }
          for (int j = 0; j < G; j++) e[j] = (mk ? 1 : E[t][j]) * B[t][j];
          for (int i = 0; i < G; i++) { if (f[i] < 1e-9) continue; double q = 0, r = 0; for (int j = 0; j < G; j++) { q += T[k][i][j] * e[j]; r += m->D[i][j] * e[j]; } al += f[i] * q; di += f[i] * r * m->pd[k]; } (mk ? postm : post)[a + t] = di / al; } }
      free(B); }
    free(A); free(E); }
  free(m); free(T); return ll; }
