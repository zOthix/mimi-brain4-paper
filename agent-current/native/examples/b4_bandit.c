// Brain v4 with no game: a two-cue task as an environment (brain4.h B4Env). Each step one of two cues is shown; choosing the first of
// its two outputs on cue A and the second on cue B is right. All the brain is given is the cue and, a step later, 1 for right or 0.
// It starts at chance (0.5) and should end near 1. Built on libbrain4 alone.
// usage: b4_bandit [steps] [settings, as "H=32,lr=0.001"]
#include "brain4.h"
#include <stdio.h>
#include <stdlib.h>
typedef struct { Rng rng; int cue; long right, n; } Cues;
static void cues_show(Cues *c, float *obs) { c->cue = rng_next(&c->rng) < 0.5; obs[0] = 1; obs[1] = c->cue ? 1.f : 0.f; obs[2] = c->cue ? 0.f : 1.f; }
static void cues_reset(void *ctx, float *obs) { cues_show(ctx, obs); }
static void cues_step(void *ctx, const float *act, float *obs, float *reward, int *done) { Cues *c = ctx; const int pick = act[1] > act[0], ok = pick == c->cue; c->right += ok; c->n++; *reward = ok ? 1.f : 0.f; *done = 0; cues_show(c, obs); }
int main(int argc, char **argv) {
  const long steps = argc > 1 ? atol(argv[1]) : 4000; Cues c = {{7}, 0, 0, 0}; B4Env env = {3, 2, cues_reset, cues_step, &c};
  B4 *b = b4_create(env.obs_dim, env.act_dim, argc > 2 ? argv[2] : "H=16,T=16", 1);
  for (int part = 0; part < 4; part++) { c.right = c.n = 0; b4_env_run(b, &env, steps / 4); printf("steps %ld to %ld: right on %.3f\n", part * steps / 4, (part + 1) * steps / 4, (double)c.right / (double)(c.n ? c.n : 1)); }
  const double last = (double)c.right / (double)(c.n ? c.n : 1);
  if (!b4_save_path(b, "b4_bandit.b4")) printf("could not save\n"); else { B4 *again = b4_load_path("b4_bandit.b4"); printf("saved and loaded: %s\n", again ? "ok" : "FAILED"); b4_free(again); remove("b4_bandit.b4"); }
  b4_free(b); printf("%s\n", last > 0.9 ? "learned" : "NOT learned"); return last > 0.9 ? 0 : 1;
}
