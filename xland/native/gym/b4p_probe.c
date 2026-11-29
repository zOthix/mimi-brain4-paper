// A look inside one planner life (brain4_plan.h) on one Brain Gym family: every --every thoughts, the share of its last trials that
// were right, the model's losses, and whether the model itself knows which act pays (at each answer frame of a cued family: does it
// expect more from the act that was right than from its opposite?).
//   b4p_probe --fam reversal --seed 0 --life 12000 --pset "..." [--every 1000]
#include "gym.h"
#include "brain4_plan.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static const char *arg(int argc, char **argv, const char *k, const char *d) { for (int i = 1; i < argc - 1; i++) if (!strcmp(argv[i], k)) return argv[i + 1]; return d; }
int main(int argc, char **argv) {
  const int fam = gym_fam(arg(argc, argv, "--fam", "reversal")), LIFE = atoi(arg(argc, argv, "--life", "12000")), EV = atoi(arg(argc, argv, "--every", "1000")); const uint32_t seed = (uint32_t)atoi(arg(argc, argv, "--seed", "0"));
  if (fam < 0) return 2; B4PSet set = b4p_set_for(GYM_NOBS, GYM_NACT); if (!b4p_set_parse(&set, arg(argc, argv, "--pset", ""))) return 2;
  Gym g; gym_init(&g, fam, rng_mix(seed, 0u)); B4P *p = b4p_new(set, rng_mix(seed, 77u)); float rew = 0; int lastTr = 0, know = 0, nk = 0; double rs = 0, gap = 0, a0 = 0, a0n = 0;
  printf("thought trials right model_loss kl reward_err ret_spread value model_knows gap mean|a0| reward_sum problem\n");
  for (int t = 0; t < LIFE; t++) { const float *a = b4p_step(p, g.obs, rew, 0); float act[GYM_NACT]; memcpy(act, a, sizeof act);
    const int go = g.obs[GO_GO] > 0.5f, n0 = g.nTr; float eS = 0, eO = 0;
    if (go) { float o[GYM_NACT]; memcpy(o, act, sizeof o); o[0] = act[0] > 0 ? 1.f : -1.f; eS = b4p_expect(p, o); o[0] = -o[0]; eO = b4p_expect(p, o); a0 += act[0] < 0 ? -act[0] : act[0]; a0n++; }
    rew = gym_step(&g, act); rs += rew;
    if (go && g.nTr > n0 && !GYM_FAMS[fam].cont && fam != GF_MAZE) { const int ok = g.ok[g.nTr - 1]; know += ok ? eS > eO : eO > eS; nk++; gap += ok ? eS - eO : eO - eS; }
    if (t % EV == EV - 1) { int s = 0; for (int i = lastTr; i < g.nTr; i++) s += g.ok[i];
      printf("%d %d %.2f %.3f %.2f %.4f %.2f %.2f %.2f %.3f %.2f %.1f %d\n", t + 1, g.nTr, g.nTr > lastTr ? (double)s / (g.nTr - lastTr) : 0., b4p_stat(p, 0), b4p_stat(p, 1), b4p_stat(p, 5), b4p_stat(p, 2), b4p_stat(p, 3), nk ? (double)know / nk : 0., nk ? gap / nk : 0., a0n ? a0 / a0n : 0., rs, g.problem);
      lastTr = g.nTr; know = 0; nk = 0; gap = 0; rs = 0; a0 = 0; a0n = 0; fflush(stdout); } }
  return 0; }
