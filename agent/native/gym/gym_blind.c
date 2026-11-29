// Adapter: the 8 sealed blind families (gym/blind/, spec SPEC.md) as Brain Gym families (heldout 2: in neither score, only when named).
// Semantics are the spec's: slot 0 = 1, slots 6 and 7 = the good and bad part of the reward felt this thought (written here, the family writes 0),
// the 3 acts clamped to [-1, 1], a new problem (BFamily.next_problem) once C of the last W trials were right and `extra` trials more passed, or at
// `cap` trials. The step order is check.c's: step, then write slots 0, 6, 7, then the trial's bookkeeping and next_problem.
// The bookkeeping fills the Gym's own per-problem record (ttc, pn, problem, nTr, ok), so that gym_result's efficiency is read from it:
// per problem 1 - trials_to_criterion / cap, 0 if never met; per life the mean over its problems; a problem still open at the life's end is left out
// when the life has an earlier one (check.c leaves it out too), else counts 0. See gym/blind/INTEGRATION.md.
#include "gym.h"
#include "blind/blind_family.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void gym_blind_init(Gym *g, int fam, uint32_t seed) {
  const BFamily *B = &BLIND_FAMILIES[fam - GF_BANDIT3]; const GymFam *F = &GYM_FAMS[fam];
  if (BLIND_N != GF_N - GF_BANDIT3 || (strcmp(F->name, B->name) && strcmp(F->name + 2, B->name)) || F->W != B->W || F->C != B->C || F->cap != B->cap || B->W > 32 || GYM_NOBS != BF_NOBS || GYM_NACT != BF_NACT) {
    fprintf(stderr, "gym_blind: gym table entry %s does not match the sealed family %s\n", F->name, B->name); abort(); }
  g->bst = calloc(1, B->state_size); if (!g->bst) abort();
  g->extra = B->extra; B->init(g->bst, ((uint64_t)seed << 8) | (uint64_t)(fam - GF_BANDIT3), g->obs);
  g->obs[GO_BIAS] = 1; g->obs[GO_RP] = g->obs[GO_RN] = 0;
}
float gym_blind_step(Gym *g, const float *a) {
  const BFamily *B = &BLIND_FAMILIES[g->fam - GF_BANDIT3]; float act[BF_NACT];
  g->t++; for (int i = 0; i < BF_NACT; i++) act[i] = a[i] != a[i] ? 0.f : a[i] > 1.f ? 1.f : a[i] < -1.f ? -1.f : a[i]; // NaN acts as 0
  const BFStep b = B->step(g->bst, act, g->obs); float r = b.reward != b.reward ? 0.f : b.reward > 1.f ? 1.f : b.reward < -1.f ? -1.f : b.reward;
  g->obs[GO_BIAS] = 1; g->obs[GO_RP] = r > 0 ? r : 0; g->obs[GO_RN] = r < 0 ? -r : 0;
  if (!b.trial_end) return r;
  const int ok = b.trial_ok ? 1 : 0;
  if (g->nTr < GYM_MAXTR) { g->ok[g->nTr] = (uint8_t)ok; g->aux[g->nTr] = 0; g->at[g->nTr] = g->t; g->nTr++; }
  g->ring[g->pTr % 32] = (uint8_t)ok; g->pTr++;
  if (!g->hit && g->pTr >= B->W) { int s = 0; for (int i = 0; i < B->W; i++) s += g->ring[(g->pTr - 1 - i) % 32]; if (s >= B->C) { g->hit = g->pTr; if (g->problem == 0) g->firstAt = g->t; } }
  if (g->problem < GYM_MAXP) { g->ttc[g->problem] = (uint16_t)g->hit; g->pn[g->problem] = (uint16_t)(g->pTr > 65535 ? 65535 : g->pTr); }
  if ((g->hit && g->pTr >= g->hit + g->extra) || g->pTr >= B->cap) { g->problem++; g->pTr = 0; g->hit = 0; B->next_problem(g->bst); }
  return r;
}
