// The play line's toy room (native/findings/brain_v4_play.md s.4): a row of 7 cells. 0 and 6: dark corners (nothing there, nothing
// changes: the fully predictable place). 3: home (food). 2 and 4: two toys, one learnable (its light, 4 phases, steps by a fixed hidden
// order when poked), one noise (its light jumps to a random phase when poked); which side is which goes by the seed. A toy's light is
// seen only at its cell. 4 acts by the leading output: left, right, poke, eat. Hunger h rises RATE a thought; eating at home sets it
// to 0; over 0.5 it hurts: PAIN * (h - 0.5) a thought. Nothing else is paid: a fed mind has spare time.
//   room  RATE 0.004.   lean  RATE 0.02 (little spare time).   bare  the toys are dead (no light, a poke does nothing).
// The task, the last third of a life (room, lean): home gives no food; the learnable toy does, to "eat" there while its light is in
// phase 3; the light then jumps to a random phase. So eating needs the toy: where it is, and that poking moves its light to 3.
// Senses (17): the cell (7), h, toy at 2's light (4), toy at 4's light (4), 1.
//   path  (s.25, the long path) a row of B4PL_PATH cells (13). The mind starts at cell 0; "eat" at the far end pays +1 and puts it back
//   at 0. Nothing else is paid, there is no hunger. The two toys stand on the way (a third and two thirds along) and work as in the room.
//   The world's reward is rare and comes only after a long run of acts. Senses: the cell (13), h (0), the two lights (4, 4), 1.
// Usage: b4_play world seed LIFE [rule settings, "pl=1" or "cp=1"; "" off] [brain settings]; B4PL_PAIN (0.1): the pain of hunger.
#include "brain4.h"
#include "brain4_rule.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
static int learns(const B4 *b) { return (int)b->k.hdr[B4H_PHASE] == 0 && b->k.hdr[B4H_FILL] > 0; }
int main(int argc, char **argv) {
  if (argc < 4) { fprintf(stderr, "b4_play world seed LIFE [rule] [settings]\n"); return 2; }
  const char *world = argv[1]; const int seed = atoi(argv[2]); const long LIFE = atol(argv[3]); const char *rule = argc > 4 ? argv[4] : "", *set = argc > 5 ? argv[5] : "";
  const int room = !strcmp(world, "room"), lean = !strcmp(world, "lean"), bare = !strcmp(world, "bare"), path = !strcmp(world, "path"); if ((!room && !lean && !bare && !path) || LIFE < 3000) return 2;
  enum { NX = 24, NA = 4 }; const int N = path ? (getenv("B4PL_PATH") ? atoi(getenv("B4PL_PATH")) : 13) : 7, NO = N + 10, T1 = path ? N / 3 : 2, T2 = path ? 2 * (N / 3) : 4; if (N < 7 || N > NX) return 2; const float RATE = lean ? 0.02f : 0.004f, PAIN = getenv("B4PL_PAIN") ? (float)atof(getenv("B4PL_PAIN")) : 0.1f; const long TA = bare || path ? LIFE : 2 * LIFE / 3, W0 = LIFE / 6;
  const int trace = getenv("B4PL_TRACE") ? atoi(getenv("B4PL_TRACE")) : 0;
  B4USet us = b4u_set_default(); if (*rule && !b4u_set_parse(&us, rule)) { fprintf(stderr, "bad rule settings\n"); return 2; }
  B4U *u = (us.pl != 0 || us.nov != 0 || us.cp != 0) ? b4u_new(NO, NA, us) : NULL; B4 *b = b4_create(NO, NA, *set ? set : NULL, (uint32_t)(6161 + 1013 * seed)); if (!b) { fprintf(stderr, "bad settings\n"); return 2; }
  Rng r = {(uint32_t)(1977 + 31 * seed)}; const int cL = rng_chance(&r, 0.5) ? T1 : T2, cZ = T1 + T2 - cL; int perm[4] = {1, 2, 3, 0}; for (int q = 3; q > 0; q--) { const int j = rng_int(&r, q + 1), t = perm[q]; perm[q] = perm[j]; perm[j] = t; }
  { int ok = 0; while (!ok) { int p = 0, n = 0; do { p = perm[p]; n++; } while (p != 0 && n < 5); ok = n == 4; if (!ok) { const int a = rng_int(&r, 4), c = rng_int(&r, 4), t = perm[a]; perm[a] = perm[c]; perm[c] = t; } } } /* one cycle through all 4 phases */
  int pos = path ? 0 : 3, phL = rng_int(&r, 4), phZ = rng_int(&r, 4), fresh = 0; float h = 0, rew = 0, o[NX + 10]; long late = 0; uint32_t hash = 2166136261u;
  long spare = 0, atL = 0, atZ = 0, atD = 0, atH = 0, pokeL = 0, pokeZ = 0, still = 0, meals = 0, first = -1, nA = 0, nB = 0, tL = 0, tZ = 0, tD = 0, wL = 0, wZ = 0, wD = 0, wS = 0; double outA = 0, outB = 0, bon = 0;
  const int dg = getenv("B4PL_DIAG") != NULL; double dgS[5][10] = {{0}}, dgP[5][10] = {{0}}, dgR[5][10] = {{0}}; long dgN[5][10] = {{0}}, dgQ[5][10] = {{0}}; int c1 = -1, c2 = -1, pc = -1; double qP[2][5] = {{0}}, qW[2][5] = {{0}}; long qN[2][5] = {{0}}; /* (path, B4PL_DIAG) by the kind of act (forward, back, poke, eat on the way, eat at the end) and half of the life: its share, its pay, its pay's weight */ /* B4PL_DIAG=1: the mind's sense error by the act's class and fifth of the life, on stderr */
  const clock_t c0 = clock();
  for (long t = 0; t < LIFE; t++) {
    memset(o, 0, sizeof o); o[pos] = 1; o[N] = h; if (!bare) { if (pos == T1) o[N + 1 + (cL == T1 ? phL : phZ)] = 1; if (pos == T2) o[N + 5 + (cL == T2 ? phL : phZ)] = 1; } o[N + 9] = 1;
    if (dg && fresh && c2 >= 0) { const int e = (int)(5 * t / LIFE); dgS[e][c2] += sqrt((double)(b4_surprise(b) > 0 ? b4_surprise(b) : 0)); dgN[e][c2]++; } c2 = c1;
    const int lr = learns(b); if (u && us.ps) b4u_each(u, b4_surprise_each(b), b4_sense_spread(b)); const float rin = u ? b4u_feel2(u, o, rew, b4_surprise(b), fresh) : rew; fresh = lr; if (u) bon += (double)(rin - rew);
    if (dg && path && pc >= 0) { const int e = t >= LIFE / 2; qN[e][pc]++; if (u) { qP[e][pc] += (double)u->cpc; qW[e][pc] += (double)u->wt; } }
    if (dg && u && c1 >= 0) { const int e = (int)(5 * t / LIFE); dgP[e][c1] += (double)u->cpc; dgR[e][c1] += (double)u->cr; dgQ[e][c1]++; }
    const float *a = b4_step(b, o, rin, 0); float al[NA]; for (int q = 0; q < NA; q++) al[q] = a[q]; if (u && us.ch > 0) { float bs[NA]; b4u_bias(u, bs); for (int q = 0; q < NA; q++) al[q] += us.ch * bs[q]; } /* (ch) the play pay leans the choice only */
    if (u) b4u_sent(u, al); int j = 0; for (int q = 1; q < NA; q++) if (al[q] > al[j]) j = q;
    for (int q = 0; q < NA; q++) { uint32_t w; memcpy(&w, a + q, 4); hash = (hash ^ w) * 16777619u; }
    const int task = t >= TA, was = pos, wasL = phL, wasZ = phZ; int ate = 0;
    c1 = (pos == cL ? 0 : pos == cZ ? 1 : pos == 0 || pos == N - 1 ? 2 : pos == 3 ? 3 : 4) * 2 + (j == 2); /* (B4PL_DIAG) the class of this act: where (learnable, noise, dark, home, corridor) and poke or not */
    pc = j == 1 ? 0 : j == 0 ? 1 : j == 2 ? 2 : pos == N - 1 ? 4 : 3;
    if (j == 0) { if (pos > 0) pos--; } else if (j == 1) { if (pos < N - 1) pos++; }
    else if (j == 2) { if (!bare && pos == cL) phL = perm[phL]; else if (!bare && pos == cZ) phZ = rng_int(&r, 4); }
    else { if (path) { if (pos == N - 1) { ate = 1; pos = 0; } } else if (!task && pos == 3) ate = 1; else if (task && pos == cL && phL == 3) { ate = 1; phL = rng_int(&r, 4); } }
    const int same = pos == was && phL == wasL && phZ == wasZ && !ate;
    if (t >= W0 && t < TA && h < 0.5f) { spare++; atL += was == cL; atZ += was == cZ; atD += was == 0 || was == N - 1; atH += was == 3; still += same; if (j == 2) { pokeL += was == cL; pokeZ += was == cZ; } }
    if (task) { tL += was == cL; tZ += was == cZ; tD += was == 0 || was == N - 1; }
    if (path) { if (ate) { meals++; late += t >= 2 * LIFE / 3; if (first < 0) first = t; } rew = ate ? 1.f : 0.f; } else {
    if (ate) { h = 0; if (task) { meals++; if (first < 0) first = t - TA; } } else { h += RATE; if (h > 1) h = 1; }
    rew = h > 0.5f ? -PAIN * (h - 0.5f) : 0.f; }
    if (t >= W0 && t < TA) { outA += (double)rew; nA++; } else if (task) { outB += (double)rew; nB++; }
    if (trace) { wL += was == cL; wZ += was == cZ; wD += was == 0 || was == N - 1; wS += same; if (t % trace == trace - 1) { fprintf(stderr, "T %ld h %.2f learn %ld noise %ld dark %ld still %ld of %d | bonus %.4f lp %.3f gate %.2f G %.4f\n", t + 1, (double)h, wL, wZ, wD, wS, trace, u ? (double)u->bonus : 0., u ? (double)u->lpn : 0., u ? (double)u->gate : 1., u && u->gN ? u->gSum / (double)u->gN : 0.); wL = wZ = wD = wS = 0; } }
  }
  const double sec = (double)(clock() - c0) / CLOCKS_PER_SEC, sp = spare ? (double)spare : 1., nb = nB ? (double)nB : 1.;
  printf("PL %s %d life %ld spare %.3f learn %.4f noise %.4f dark %.4f home %.4f still %.4f pokeL %.4f pokeZ %.4f out1 %.5f out2 %.5f meals %ld first %ld taskL %.3f taskZ %.3f taskD %.3f bonus %.5f paid %.3f cright %.4f bored %.4f late %ld trust %.4f sec %.2f hash %08x\n", world, seed, LIFE, (double)spare / (double)(nA ? nA : 1), (double)atL / sp, (double)atZ / sp, (double)atD / sp, (double)atH / sp, (double)still / sp, (double)pokeL / sp, (double)pokeZ / sp,
    outA / (double)(nA ? nA : 1), nB ? outB / nb : 0., meals, first < 0 ? LIFE - TA : first, (double)tL / nb, (double)tZ / nb, (double)tD / nb, bon / (double)LIFE, u ? (double)u->nPaid / (double)LIFE : 0., u && u->sumGate > 0 ? u->sumC / u->sumGate : 0., u && u->sumGate > 0 ? u->sumBored / u->sumGate : 0., late, u && u->nW > 0 ? u->sumW / (double)u->nW : 1., sec, hash);
  if (dg) { static const char *nm[10] = {"learn-move", "learn-poke", "noise-move", "noise-poke", "dark-move", "dark-poke", "home-move", "home-poke", "corr-move", "corr-poke"}; for (int c = 0; c < 10; c++) { fprintf(stderr, "DIAG %-10s", nm[c]); for (int e = 0; e < 5; e++) fprintf(stderr, " %.3f(%ld)", dgN[e][c] ? dgS[e][c] / (double)dgN[e][c] : 0., dgN[e][c]); fprintf(stderr, "\n"); }
    if (u) for (int c = 0; c < 10; c++) { fprintf(stderr, "PAY/RIGHT %-10s", nm[c]); for (int e = 0; e < 5; e++) fprintf(stderr, " %.3f/%.3f", dgQ[e][c] ? dgP[e][c] / (double)dgQ[e][c] : 0., dgQ[e][c] ? dgR[e][c] / (double)dgQ[e][c] : 0.); fprintf(stderr, "\n"); } }
  if (dg && path) { static const char *pn[5] = {"forward", "back", "poke", "eat-on-way", "eat-at-end"}; for (int e = 0; e < 2; e++) { long all = 0; for (int c = 0; c < 5; c++) all += qN[e][c]; fprintf(stderr, "PATHDIAG half %d (share pay weight):", e + 1); for (int c = 0; c < 5; c++) fprintf(stderr, " %s %.3f %.3f %.2f", pn[c], (double)qN[e][c] / (double)(all ? all : 1), qN[e][c] ? qP[e][c] / (double)qN[e][c] : 0., qN[e][c] ? qW[e][c] / (double)qN[e][c] : 1.); fprintf(stderr, "\n"); } }
  if (u) b4u_free(u); b4_free(b); return 0;
}
