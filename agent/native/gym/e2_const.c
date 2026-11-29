// E2 learn-why (paper worker #10, 2026-11-28): no-learner constant policies on the 8 sealed blind families, scored exactly as
// b4_gym_lib scores a life (gym_init(rng_mix(seed0 + i, 0)), gym_step, gym_result eff; per life, then the mean over lives).
// No mind, no learning. Prints, per family and policy, the mean over 32 lives x the blocks given, and writes every life's eff
// (one line per family/policy/block) so baseline per-life lists can be matched to a constant policy.
// build: cc -O2 -std=c11 -Inative/gym -Inative/src native/gym/e2_const.c native/gym/gym.c native/gym/gym_blind.c native/gym/blind/families.c -lm -o e2_const
// usage: e2_const OUT.txt 8710000 8720000 8730000     (E2_RAW=1: life i seeded B + i, as the baselines' ho_run.py / gymenv.c ge_new do)
#include "gym.h"
#include "rng.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define NP 6
static const char *PN[NP] = {"zero", "plus", "minus", "arm0", "arm1", "arm2"};
static const float PA[NP][3] = {{0, 0, 0}, {1, 1, 1}, {-1, -1, -1}, {1, -1, -1}, {-1, 1, -1}, {-1, -1, 1}};
int main(int argc, char **argv) {
  if (argc < 3) { fprintf(stderr, "usage: %s OUT.txt SEED0 [SEED0 ...]\n", argv[0]); return 2; }
  FILE *o = fopen(argv[1], "w"); if (!o) return 3; const int NT = 32, LIFE = 12000, RAW = getenv("E2_RAW") != NULL;
  for (int f = GF_BANDIT3; f < GF_N; f++) for (int p = 0; p < NP; p++) { double s = 0; int n = 0;
    for (int b = 2; b < argc; b++) { const uint32_t s0 = (uint32_t)strtoul(argv[b], NULL, 10); fprintf(o, "LIVES %s %s %u", GYM_FAMS[f].name, PN[p], s0);
      for (int i = 0; i < NT; i++) { Gym g; gym_init(&g, f, RAW ? s0 + (uint32_t)i : rng_mix(s0 + (uint32_t)i, 0u)); for (int t = 0; t < LIFE; t++) gym_step(&g, PA[p]);
        GymRes r; gym_result(&g, &r); gym_free(&g); s += r.eff; n++; fprintf(o, " %.6f", (double)r.eff); }
      fprintf(o, "\n"); }
    printf("CONST %s %s %.4f\n", GYM_FAMS[f].name, PN[p], s / n); fflush(stdout); }
  fclose(o); return 0; }
