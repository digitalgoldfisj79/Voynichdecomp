// T32: log-likelihood and gradient of the choice model.  X: rows x T parameter indices; st: first row of each junction (nj+1); hit: row of the real partner
#include <math.h>
#include <string.h>
double ll(const int *X, int T, const int *st, const int *hit, int nj, const double *th, double *g, int np) {
  double L = 0; static double sc[4096]; memset(g, 0, np * sizeof(double));
  for (int j = 0; j < nj; j++) { int a = st[j], b = st[j + 1]; double mx = -1e300, z = 0;
    for (int r = a; r < b; r++) { double s = 0; const int *x = X + (long)r * T; for (int t = 0; t < T; t++) s += th[x[t]]; sc[r - a] = s; if (s > mx) mx = s; }
    for (int r = a; r < b; r++) { sc[r - a] = exp(sc[r - a] - mx); z += sc[r - a]; }
    const int *h = X + (long)hit[j] * T; double s = 0; for (int t = 0; t < T; t++) { s += th[h[t]]; g[h[t]] += 1; } L += s - mx - log(z);
    for (int r = a; r < b; r++) { double p = sc[r - a] / z; const int *x = X + (long)r * T; for (int t = 0; t < T; t++) g[x[t]] -= p; } }
  return L; }
void gain(const int *X, int T, const int *st, const int *hit, int nj, const double *th, double *out) {   // log2 gain of the real partner over a random candidate
  static double sc[4096];
  for (int j = 0; j < nj; j++) { int a = st[j], b = st[j + 1]; double mx = -1e300, z = 0;
    for (int r = a; r < b; r++) { double s = 0; const int *x = X + (long)r * T; for (int t = 0; t < T; t++) s += th[x[t]]; sc[r - a] = s; if (s > mx) mx = s; }
    double h = sc[hit[j] - a]; for (int r = a; r < b; r++) z += exp(sc[r - a] - mx); out[j] = (h - mx - log(z / (b - a))) / log(2.0); } }
