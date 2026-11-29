// Bug hunt probe (native/findings/brain_v4_bugs.md, suspect "mathX=2 gradient"; raise1's kernel, built against its tree).
// mathX 2 is said to be: the core uses the part's results and learns its links from them, but does NOT teach the part's reads and
// gates (they learn from b4m_teach alone, mathT). The forward prediction adds the part's prediction links (oMp) only under mathX 0;
// the way back still runs pe * oMp into mdR and on through b4m_back into the reads (oMa, oMb), gates (oMg, oMh) and the core (dh),
// and gives oMp a gradient. With mathT=0 and mathR=0 (no teaching, no pull toward -1/0/1), under mathX 2 the reads and gates should
// not move at all; this counts how far they move (and how far oMp moves) with mathP 1 against mathP 0, and mathX 0/1 for scale.
// usage: b4_mathx2 [steps]
#include "brain4.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
static float obsv(int t, int c) { uint32_t x = (uint32_t)(t * 7919 + c * 104729 + 1); x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return (float)(x % 2001) / 1000.f - 1.f; }
int main(int argc, char **argv) {
  const int n = argc > 1 ? atoi(argv[1]) : 600; const char *arms[] = {"mathX=2,mathP=1", "mathX=2,mathP=0", "mathX=1,mathP=1", "mathX=0,mathP=1"};
  for (int a = 0; a < 4; a++) { char st[512]; snprintf(st, sizeof st, "math=6,mathT=0,mathR=0,%s", arms[a]);
    B4 *b = b4_create(8, 4, st, 7); if (!b) { printf("MATHX2 %s create failed\n", st); continue; } b4_host(b); const B4K *k = &b->k;
    if (k->mM <= 0) { printf("MATHX2 %s no math part (mM %d)\n", st, k->mM); b4_free(b); continue; }
    float *w0 = malloc(sizeof(float) * (size_t)k->P); memcpy(w0, k->th, sizeof(float) * (size_t)k->P); const int ni = b4_obs_dim(b); float o[64];
    for (int t = 0; t < n; t++) { for (int c = 0; c < ni; c++) o[c] = (c == 0 ? (float)(t % 5) * 0.25f : obsv(t, c)); (void)b4_step(b, o, obsv(t, 999) > 0.6f ? 1.f : 0.f, 0); }
    b4_host(b); k = &b->k; double dR = 0, dG = 0, dP = 0, dE = 0, dC = 0;
    for (int i = k->oMa; i < k->oMg; i++) dR += fabs(k->th[i] - w0[i]); for (int i = k->oMg; i < k->oMe; i++) dG += fabs(k->th[i] - w0[i]);
    for (int i = k->oMe; i < k->oMp; i++) dE += fabs(k->th[i] - w0[i]); for (int i = k->oMp; i < k->oMp + ni * k->mM; i++) dP += fabs(k->th[i] - w0[i]);
    for (int i = 0; i < k->oMa; i++) dC += fabs(k->th[i] - w0[i]);
    printf("MATHX2 %-16s moved: reads %.6g gates %.6g links-to-core(oMe) %.6g pred-links(oMp) %.6g rest-before %.6g\n", arms[a], dR, dG, dE, dP, dC);
    free(w0); b4_free(b); }
  printf("MATHX2 bug if mathX=2,mathP=1 moves reads or gates while mathX=2,mathP=0 does not\n"); return 0; }
