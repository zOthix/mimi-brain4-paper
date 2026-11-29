// The memory of what was shown (src/brain4_shown.h; native/findings/brain_v4_image.md s.6g): its unit checks, no mind and no task's data.
// usage: b4_shown        prints a line a check and PASS or FAIL; exit 0 only if all pass
//  1 bound after one showing: C situations (points of ni senses), each shown once with its act; asked again exactly: all right.
//  2 read by likeness: asked with small noise on every sense: all right; a far point with shc set: no answer.
//  3 why it failed: only S of the ni senses tell the classes apart, the others are loud noise. A stream of problems (new classes each,
//    entries cleared, weights kept), each class shown several times. Right at the 2nd showing in the first 20 problems against the last 20,
//    and against lr 0 (both must be well over it: the weights settle inside the first 20 problems): the weights must have moved to the telling senses (their share of the weight over 0.5 from S/ni) and the reading risen.
//  4 the same situation shown with another act: the old entry is doubted, not deleted; the new act is what is recalled.
//  5 through the library: b4s_shown and b4s_pick (the pick is the act shown), saved and loaded (the same answers), b4s_forget keeps the weights.
//  6 a demonstrator through b4s_saw (shd=1): on each of 6 cues it is seen once to do the paying act; then I pick it on every cue.
#include "brain4_skill.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
static int fails = 0; static void check(const char *nm, int ok, double a, double b) { printf("%-58s %8.3f %8.3f  %s\n", nm, a, b, ok ? "PASS" : "FAIL"); if (!ok) fails++; }
static double stream(float lr, int ni, int S, int probs, double *first, double *share) { Rng r = {12345u}; B4W *m = b4w_new(ni, 64, 1, lr, 0); const int C = 5, shows = 6; float *cen = malloc(sizeof(float) * (size_t)(C * ni)), *x = malloc(sizeof(float) * (size_t)ni); double ok[2] = {0}, n[2] = {0};
  for (int p = 0; p < probs; p++) { b4w_clear(m); for (int j = 0; j < C * ni; j++) cen[j] = (float)rng_gauss(&r);
    int seen[5] = {0}; for (int t = 0; t < C * shows; t++) { const int c = rng_int(&r, C); for (int d = 0; d < ni; d++) x[d] = d < S ? cen[c * ni + d] + 0.3f * (float)rng_gauss(&r) : 2.f * (float)rng_gauss(&r); // the first S senses are the class; the rest are noise, louder than the classes are apart
      const int a = b4w_recall(m, x, NULL); if (seen[c] == 1) { const int w = p < 20 ? 0 : p >= probs - 20 ? 1 : -1; if (w >= 0) { ok[w] += a == c; n[w] += 1; } } seen[c]++; b4w_shown(m, NULL, c, 1.f); } }
  double ws = 0, wa = 0; for (int d = 0; d < ni; d++) { wa += m->w[d]; if (d < S) ws += m->w[d]; } *share = ws / wa; *first = ok[0] / n[0]; const double last = ok[1] / n[1]; b4w_free(m); free(cen); free(x); return last; }
int main(void) { const int ni = 40, C = 8; Rng r = {7u}; float X[8][40], q[40], conf;
  B4W *m = b4w_new(ni, 32, 1, 0.5f, 0); for (int c = 0; c < C; c++) { for (int d = 0; d < ni; d++) X[c][d] = (float)rng_gauss(&r); b4w_shown(m, X[c], c + 3, 1.f); }
  int ok = 0; for (int c = 0; c < C; c++) ok += b4w_recall(m, X[c], NULL) == c + 3; check("1 bound after one showing (right of 8)", ok == C && m->nWrite == C, ok, C);
  ok = 0; for (int c = 0; c < C; c++) { for (int d = 0; d < ni; d++) q[d] = X[c][d] + 0.3f * (float)rng_gauss(&r); ok += b4w_recall(m, q, &conf) == c + 3; } check("2 read by likeness, noise 0.3 on every sense (right of 8)", ok == C, ok, C);
  m->conf = 0.5f; for (int d = 0; d < ni; d++) q[d] = 0.5f * (X[0][d] + X[1][d]); const int a2 = b4w_recall(m, q, &conf); check("2 half way between two entries, shc 0.5: no answer", a2 == -1 && conf < 0.5f, a2, conf); m->conf = 0;
  b4w_shown(m, X[2], 9, 1.f); const int a4 = b4w_recall(m, X[2], NULL); check("4 same situation, another act: doubted, new act recalled", a4 == 9 && m->nDoubt == 1 && m->n == C + 1, a4, (double)m->nDoubt); b4w_free(m);
  double f0, f1, s0, s1; const double l0 = stream(0.f, 60, 6, 200, &f0, &s0), l1 = stream(4.f, 60, 6, 200, &f1, &s1);
  check("3 no sharpening: 2nd showing right, first and last 20", l0 < f0 + 0.1, f0, l0); check("3 sharpening: 2nd showing right, first and last 20", l1 > l0 + 0.15 && f1 > f0 + 0.15, f1, l1); check("3 share of weight on the 6 telling senses of 60 (lr 0, 4)", s1 > 0.5 && fabs(s0 - 0.1) < 1e-6, s0, s1);
  { B4S *k = b4s_create(ni, "mem=0,shw=32", 5u); for (int c = 0; c < C; c++) { b4s_pick(k, X[c], 0); b4s_took(k, 0); b4s_shown(k, NULL, c, 1.f); } ok = 0; for (int c = 0; c < C; c++) { ok += b4s_pick(k, X[c], 0) == c; b4s_took(k, c); }
    const int sv = b4s_save(k, "/dev/shm/b4_shown_test.b4s"); B4S *k2 = sv ? b4s_load("/dev/shm/b4_shown_test.b4s") : NULL; int ok2 = 0; if (k2) for (int c = 0; c < C; c++) { ok2 += b4s_pick(k2, X[c], 0) == c; b4s_took(k2, c); } remove("/dev/shm/b4_shown_test.b4s");
    check("5 library: pick is the act shown (right of 8; loaded)", ok == C && ok2 == C && b4s_count(k, 40) >= C, ok, ok2); k->shw->w[3] = 2.f; b4s_forget(k); check("5 b4s_forget: entries gone, weights kept", k->shw->n == 0 && k->shw->w[3] == 2.f && b4s_pick(k, X[0], 0) == -1, k->shw->n, k->shw->w[3]); b4s_free(k); if (k2) b4s_free(k2);
    B4S *off = b4s_create(ni, "mem=0", 5u); b4s_shown(off, X[0], 1, 1.f); check("5 shw=0: nothing kept, b4s_shown does nothing", off->shw == NULL, 0, 0); b4s_free(off); }
  { const int cues = 6, n = 7; float obs[7] = {1}; B4S *k = b4s_create(1 + cues, "mem=0,kinds=1,shw=32,shd=1", 9u); int pay[6]; for (int c = 0; c < cues; c++) pay[c] = (c * 3 + 2) % n; float dr = 0;
    for (int c = 0; c <= cues; c++) { for (int j = 0; j < cues; j++) obs[1 + j] = j == c ? 1.f : 0.f; if (c < cues) b4s_saw(k, obs, pay[c], dr); else b4s_saw(k, obs, -1, dr); dr = 1.f; } // seen once on each cue; what it was paid comes at the next sight of it
    ok = 0; for (int c = 0; c < cues; c++) { for (int j = 0; j < cues; j++) obs[1 + j] = j == c ? 1.f : 0.f; const int a = b4s_pick(k, obs, 0); ok += a == pay[c]; b4s_took(k, a < 0 ? 0 : a); } check("6 demonstrator seen once a cue (b4s_saw, shd=1): right of 6", ok == cues, ok, cues); b4s_free(k); }
  printf(fails ? "FAILED %d\n" : "ALL PASS\n", fails); return fails != 0; }
