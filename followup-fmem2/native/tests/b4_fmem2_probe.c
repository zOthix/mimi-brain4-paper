// Probe of the failure memory v2 switches (brain4_fmem.h sa, pc, ad; native/findings/brain_v4_failmem.md s.FM2). No mind: hand-made worlds that check
// each switch does what it claims, against the store as before. Build: cc -O2 -I native/src native/tests/b4_fmem2_probe.c -lm -o /tmp/p && /tmp/p
#include "brain4_fmem.h"
#include <stdio.h>
static uint32_t rs = 12345u; static float ur(void) { rs = rs * 1664525u + 1013904223u; return (float)(rs >> 8) / 16777216.f; }
static int fails = 0; static void chk(int ok, const char *what) { printf("%s %s\n", ok ? "PASS" : "FAIL", what); if (!ok) fails++; }
static float ang(int c) { return -3.14159265f + (c + 0.5f) * 2 * 3.14159265f / B4F_SEC; }
// P1 the senses never change (a bandit's one-thought choices): sa gives "nothing changed" (almost) no weight; as before every act is a failure
static void p1(void) { for (int v = 0; v < 2; v++) { B4FSet s = b4f_set_life(); s.sa = v; B4F *f = b4f_new(2, 3, s); float x[2] = {1, 0.5f}, u[3], a[3];
    for (int t = 0; t < 2000; t++) { const int c = (int)(ur() * B4F_SEC); u[0] = cosf(ang(c)); u[1] = sinf(ang(c)); u[2] = 0; b4f_map(f, x, 0, u, a); }
    const double w = f->nStill ? f->wStill / (double)f->nStill : 0; printf("  P1 sa=%d still %ld weight a still act %.3f\n", v, f->nStill, v ? w : 1.0);
    if (v) chk(f->nStill > 1900 && w < 0.05, "P1 sa: senses that never change give 'nothing changed' (almost) no weight"); b4f_free(f); } }
// P2 a body in an open 6 x 6 field with walls around; acts east/west/north/south move one cell unless a wall is in the way (the gym's wall, the demo's field).
// sa must keep the failure where only some acts are still: mean weight of a still act > 0.6, and at the east edge the east sector's score is the worst
static void p2(void) { B4FSet s = b4f_set_life(); s.sa = 1; B4F *f = b4f_new(2, 3, s); int px = 0, py = 0; float x[2], u[3], a[3]; const int dir[4] = {4, 0, 6, 2}; // sectors: east (0 rad) is 4, west 0, north (+y) 6, south 2
  for (int t = 0; t < 6000; t++) { x[0] = (float)px / 5.f; x[1] = (float)py / 5.f; const int k = (int)(ur() * 4); u[0] = cosf(ang(dir[k])); u[1] = sinf(ang(dir[k])); u[2] = 0; b4f_map(f, x, 0, u, a);
    if (fabsf(a[0]) >= fabsf(a[1])) { if (a[0] > 0 && px < 5) px++; else if (a[0] < 0 && px > 0) px--; } else { if (a[1] > 0 && py < 5) py++; else if (a[1] < 0 && py > 0) py--; } } // (the act sent, leaned or not, moves along its larger axis)
  x[0] = 1; x[1] = 0.4f; const int i = b4f_slot(f, b4f_key(f, x), 0); const float *sc = f->sc + (size_t)i * B4F_SEC; const double w = f->wStill / (double)f->nStill;
  printf("  P2 still %ld weight a still act %.3f  east-edge cell scores E %.1f W %.1f N %.1f S %.1f\n", f->nStill, w, sc[4], sc[0], sc[6], sc[2]);
  chk(w > 0.6 && sc[4] < sc[0] && sc[4] < sc[6] && sc[4] < sc[2], "P2 sa: a wall keeps its failure (weight > 0.6, the act into the east wall scored the worst there)"); b4f_free(f); }
// P3 a cue drawn anew every thought, whatever is done (cuemap): stillness does not depend on the act: sa weight small
static void p3(void) { B4FSet s = b4f_set_life(); s.sa = 1; B4F *f = b4f_new(2, 3, s); float x[2], u[3], a[3];
  for (int t = 0; t < 6000; t++) { x[0] = (float)(int)(ur() * 5) / 5.f; x[1] = 0; const int c = (int)(ur() * B4F_SEC); u[0] = cosf(ang(c)); u[1] = sinf(ang(c)); u[2] = 0; b4f_map(f, x, 0, u, a); }
  long n0 = f->nStill; const double w = f->wStill / (double)f->nStill; printf("  P3 still %ld weight a still act %.3f\n", n0, w);
  chk(w < 0.25, "P3 sa: a cue that changes on its own: stillness not tied to the act, small weight"); b4f_free(f); }
// P4 (the trail off, lam=0: only the act's own outcome, to see pc alone) one place, 3 arms as sectors 1, 4, 6: arm 4 pays 0.8 (+1, else -1), the others 0.2. The score of the best arm: below 0 with failures only (pos=0, as before), above 0 and the best with pc
static void p4(void) { for (int v = 0; v < 2; v++) { B4FSet s = b4f_set_life(); s.pc = v; s.k = 0; s.lam = 0; B4F *f = b4f_new(2, 3, s); float x[2] = {1, 0}, u[3], a[3]; const int arm[3] = {1, 4, 6}; float rew = 0;
    for (int t = 0; t < 3000; t++) { x[1] = (float)(t & 1); const int k = (int)(ur() * 3); u[0] = cosf(ang(arm[k])); u[1] = sinf(ang(arm[k])); u[2] = 0; b4f_map(f, x, rew, u, a); rew = ur() < (k == 1 ? 0.8f : 0.2f) ? 1.f : -1.f; } // (x[1] flips: never "nothing changed")
    float sc[3] = {0, 0, 0}; for (int h = 0; h < 2; h++) { x[1] = (float)h; const int i = b4f_slot(f, b4f_key(f, x), 0); for (int k = 0; k < 3; k++) sc[k] += f->sc[(size_t)i * B4F_SEC + arm[k]]; }
    printf("  P4 pc=%d arm scores %.1f %.1f(best) %.1f\n", v, sc[0], sc[1], sc[2]);
    if (v) chk(sc[1] > 0 && sc[1] > sc[0] && sc[1] > sc[2], "P4 pc: the 0.8 arm's pays outweigh its losses (score > 0, the best)"); else chk(sc[1] < 0, "P4 pc=0 (as before): the 0.8 arm is scored as failed"); b4f_free(f); } }
// P5 the third output decides: a loss whenever act[2] > 0 (an argmax-like read), the first two random. ad must lean act[2] down; with ad=0 act[2] is never touched.
// and P5b: an output the world never reads (outcome random) gets (almost) no lean
static void p5(void) { for (int v = 0; v < 2; v++) for (int read = 1; read >= 0; read--) { B4FSet s = b4f_set_life(); s.ad = v; B4F *f = b4f_new(2, 3, s); float x[2] = {1, 0}, u[3], a[3], rew = 0;
    for (int t = 0; t < 3000; t++) { x[1] = (float)(t & 1); u[0] = ur() * 2 - 1; u[1] = ur() * 2 - 1; u[2] = ur() * 2 - 1; b4f_map(f, x, rew, u, a); rew = read ? (a[2] > 0 ? -1.f : 1.f) : (ur() < 0.5f ? -1.f : 1.f); }
    x[1] = 0; u[0] = 0.3f; u[1] = 0.2f; u[2] = 0.5f; f->have = 0; b4f_map(f, x, 0, u, a); printf("  P5 ad=%d read=%d act[2] 0.50 -> %.3f\n", v, read, a[2]);
    if (!v) chk(a[2] == 0.5f, read ? "P5 ad=0 (as before): act[2] untouched" : "P5b ad=0: act[2] untouched");
    else if (read) chk(a[2] < 0.4f, "P5 ad: the output whose high side fails is leaned down (by less than the full lean: the trail of lam 0.7 also blames the acts before)"); else chk(fabsf(a[2] - 0.5f) < 0.1f, "P5b ad: an output the world does not read is (almost) not leaned"); b4f_free(f); } }
// P6 (pc) a rule that holds and then switches (cuemap's new problem): the act east pays for 100 tries, then fails for 100, and so on. Not chance: its spread must stay near 0
// (an overall paid/failed share would call it a coin: 1); a coin of 0.5 on the act west in the same place: spread near 1
static void p6(void) { B4FSet s = b4f_set_life(); s.pc = 1; s.k = 0; s.lam = 0; B4F *f = b4f_new(2, 3, s); float x[2] = {1, 0}, u[3], a[3], rew = 0;
  for (int t = 0; t < 4000; t++) { x[1] = (float)(t & 1); const int w = (int)(ur() * 2); u[0] = w ? -1.f : 1.f; u[1] = 0; u[2] = 0; b4f_map(f, x, rew, u, a);
    rew = w ? (ur() < 0.5f ? 1.f : -1.f) : (((t / 200) & 1) ? -1.f : 1.f); }
  x[1] = 0; const int i = b4f_slot(f, b4f_key(f, x), 0); const float ve = b4f_spread(f, i, b4f_sector(1, 0)), vw = b4f_spread(f, i, b4f_sector(-1, 0));
  printf("  P6 spread: switching rule %.3f, coin %.3f\n", ve, vw); chk(ve < 0.1f && vw > 0.8f, "P6 pc: a rule that switches is not chance (spread < 0.1), a coin is (> 0.8)"); b4f_free(f); }
int main(void) { p1(); p2(); p3(); p4(); p5(); p6(); printf("%s fmem2-probe (%d failed)\n", fails ? "FAIL" : "PASS", fails); return fails != 0; }
