/* T29: for every word, is the same word or one a single unit away in the two lines above on the same page?
   gcc -O3 -march=native -shared -fPIC -o work/libnear.so scripts/s170_near.c */
#include <stdint.h>
static int near1(const int *a, int la, const int *b, int lb) {
  int d = la - lb, i = 0, j; if (d > 1 || d < -1) return 0;
  if (la == lb) { int k = 0; for (i = 0; i < la; i++) if (a[i] != b[i] && ++k > 1) return 0; return k == 0 || la >= 3; }
  if (la < 3 || lb < 3) return 0; if (la > lb) { const int *t = a; a = b; b = t; int u = la; la = lb; lb = u; }
  while (i < la && a[i] == b[i]) i++; for (j = i; j < la; j++) if (a[j] != b[j + 1]) return 0; return 1; }
/* u: units of all words end to end; w0: start of each word (nw + 1); l0: first word of each line (nl + 1); pg: page of each line */
void near_above(const int *u, const int *w0, const int *l0, const int *pg, int nl, int back, unsigned char *out) {
  for (int l = 0; l < nl; l++) for (int w = l0[l]; w < l0[l + 1]; w++) { out[w] = 0;
    for (int k = l - 1; k >= 0 && k >= l - back && pg[k] == pg[l] && !out[w]; k--) for (int v = l0[k]; v < l0[k + 1]; v++) if (near1(u + w0[w], w0[w + 1] - w0[w], u + w0[v], w0[v + 1] - w0[v])) { out[w] = 1; break; } } }
