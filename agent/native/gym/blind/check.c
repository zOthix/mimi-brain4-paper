// check.c: runs 32 lives of 12000 thoughts per family with a random policy and an oracle; prints mean efficiency.
// Build: cc -O2 -std=c11 check.c families.c -lm
#include "blind_family.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { BFRng r; int p[8]; int t[8]; float x[8]; } S; // must match families.c

static int sgn(float v) { return v > 0 ? 1 : -1; }
static void argm(float *a, int k) { for (int i = 0; i < 3; i++) a[i] = (i == k) ? 1.0f : -1.0f; }
static void toward(float *a, const S *s, int gx, int gy) {
  a[0] = a[1] = a[2] = 0;
  if (s->t[0] != gx) a[0] = (gx > s->t[0]) ? 1.0f : -1.0f; else a[1] = (gy > s->t[1]) ? 1.0f : -1.0f;
}

// the oracle reads the true problem from the state
static void oracle(int f, const S *s, const float *o, float *a) {
  a[0] = a[1] = a[2] = 0;
  switch (f) {
  case 0: argm(a, s->p[0]); break;
  case 1: a[0] = s->p[s->t[0]] ? 1.0f : -1.0f; break;
  case 2: { float v = o[1 + s->p[0]]; a[0] = s->p[1] ? -v : v; } break;
  case 3: if (s->t[0] == s->p[3] + 1) argm(a, s->p[s->t[1]]); break;
  case 4: toward(a, s, s->p[0], s->p[1]); break;
  case 5: { int c = s->p[s->t[3]]; toward(a, s, 6 * (c & 1), 6 * (c >> 1)); } break;
  case 6: argm(a, s->p[s->t[0]]); break;
  case 7: { float d = 0; for (int i = 0; i < 4; i++) d += s->x[i] * o[1 + i]; a[0] = (float)sgn(d); } break;
  }
}

static double run(int f, int use_oracle, double *probs) {
  const BFamily *F = &BLIND_FAMILIES[f];
  double sum = 0; long np = 0, solved = 0; long lives_probs = 0;
  for (int life = 0; life < 32; life++) {
    void *st = calloc(1, F->state_size);
    float obs[BF_NOBS], act[BF_NACT];
    BFRng pr = {0xABCDEFull + 1000003ull * (uint64_t)life + 77ull * (uint64_t)f};
    F->init(st, 1000 + (uint64_t)life, obs);
    obs[0] = 1; obs[6] = obs[7] = 0;
    int ring[64] = {0}, n = 0, hist = 0, learned = 0, after = 0;
    for (int th = 0; th < BF_LIFE; th++) {
      if (use_oracle) oracle(f, (const S *)st, obs, act);
      else for (int i = 0; i < 3; i++) act[i] = 2.0f * bf_unif(&pr) - 1.0f;
      BFStep b = F->step(st, act, obs);
      obs[0] = 1; obs[6] = b.reward > 0 ? b.reward : 0; obs[7] = b.reward < 0 ? -b.reward : 0;
      if (!b.trial_end) continue;
      ring[n % 64] = b.trial_ok; n++;
      if (learned) after++;
      if (!learned && n >= F->W) {
        int c = 0; for (int i = 0; i < F->W; i++) c += ring[(n - 1 - i) % 64];
        if (c >= F->C) { learned = 1; sum += 1.0 - (double)n / F->cap; np++; solved++; }
      }
      if (!learned && n >= F->cap) { np++; learned = 2; } // never learned: efficiency 0
      if ((learned == 1 && after >= F->extra) || learned == 2) {
        F->next_problem(st); n = 0; learned = 0; after = 0; memset(ring, 0, sizeof ring); hist++;
      }
    }
    lives_probs += hist; free(st);
  }
  probs[0] = (double)lives_probs / 32; probs[1] = np ? (double)solved / np : 0;
  return np ? sum / np : 0;
}

int main(void) {
  printf("%-16s %4s %4s %4s %8s %8s %12s %10s\n", "family", "W", "C", "cap", "random", "oracle", "oracle_solved", "probs/life");
  for (int f = 0; f < BLIND_N; f++) {
    double pr[2], po[2];
    double er = run(f, 0, pr), eo = run(f, 1, po);
    printf("%-16s %4d %4d %4d %8.3f %8.3f %12.3f %10.1f\n", BLIND_FAMILIES[f].name, BLIND_FAMILIES[f].W, BLIND_FAMILIES[f].C,
           BLIND_FAMILIES[f].cap, er, eo, po[1], po[0]);
  }
  return 0;
}
