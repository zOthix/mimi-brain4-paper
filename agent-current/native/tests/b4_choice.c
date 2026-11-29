// The wide choice (native/findings/brain_choice.md): the plainest task there is, a choice among n options of which one always pays 1
// and the rest 0, with nothing to sense but a constant. A fresh brain; how often it is right, by eighths of its life.
// usage: b4_choice n [thoughts] [settings] [seeds] [explore] [mind.b4]   (with a mind: its own outputs are the options, n of them from the first; it lives as a pretrained mind does)
// B4C_CUES=k: one of k cues is shown each thought (k more senses, one of them 1) and which option pays depends on the cue.
// B4C_SPLIT=k: the n options as two choices, one of k and one of n / k (which and how: a move and a button); it pays when both are right.
// B4C_REV=1: at half its life another option becomes the one that pays (a reversal); the eighths after show how fast the old habit goes.
#include "brain4.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(int argc, char **argv) {
  const int n = argc > 1 ? atoi(argv[1]) : 16; const long T = argc > 2 ? atol(argv[2]) : 40000; const char *set = argc > 3 && argv[3][0] != '-' ? argv[3] : NULL; const int seeds = argc > 4 ? atoi(argv[4]) : 5;
  const float explore = argc > 5 ? (float)atof(argv[5]) : -1.f; const char *mind = argc > 6 ? argv[6] : NULL; double meanLast = 0, meanAll = 0; double first85 = 0, first75 = 0, revSum = 0; int n85 = 0, n75 = 0, nRev = 0;
  const int cues = getenv("B4C_CUES") && !mind ? atoi(getenv("B4C_CUES")) : 0;
  const int split = getenv("B4C_SPLIT") && !mind ? atoi(getenv("B4C_SPLIT")) : 0;
  const int seed0 = getenv("B4C_SEED0") ? atoi(getenv("B4C_SEED0")) : 0; /* the first seed less one */
  for (int s = seed0 + 1; s <= seed0 + seeds; s++) { B4 *b; int ni = 1;
    if (mind) { b = b4_load_pretrained(mind); if (!b) { printf("no mind %s\n", mind); return 2; } if (set) b4_retune(b, set); ni = b4_obs_dim(b); b->rng.s ^= (uint32_t)s * 2654435761u; }
    else { ni = 1 + cues; const int two[2] = {split > 1 ? split : n, split > 1 ? n / split : 2}; const B4Spec sp = {ni, 0, split > 1 ? 2 : 1, two}; b = b4_create_spec(&sp, set, (uint32_t)s); }
    if (!b) { printf("no brain\n"); return 2; }
    if (explore >= 0) b4_set_explore(b, explore);
    float *obs = calloc((size_t)ni, sizeof(float)); obs[0] = 1; int target = (s * 7 + 3) % n; const int rev = getenv("B4C_REV") != NULL; long revAt = -1, postRight = 0; float r = 0; Rng cr = {(uint32_t)s * 7919u + 13u}; long right = 0, all = 0, at85 = -1, at75 = -1; int ring[200] = {0}, rs = 0; printf("n %d seed %d:", n, s);
    for (long t = 0; t < T; t++) { if (rev && t == T / 2) { target = (target + 1 + n / 2) % n; rs = 0; memset(ring, 0, sizeof ring); } int cue = 0; if (cues > 0) { cue = (int)(rng_next(&cr) * cues) % cues; for (int q = 0; q < cues; q++) obs[1 + q] = q == cue ? 1.f : 0.f; }
      if (mind && ni >= 8) { obs[1] = 1; obs[6] = r; } // (a gym mind: the gym's senses, gym.h: answer now, and what was just felt)
      b4_step(b, obs, r, 0); const int c = mind ? b4_choice(b, 0, n) : split > 1 ? b4_act_choice(b, 0) + split * b4_act_choice(b, 1) : b4_act_choice(b, 0); const int ok = c == (target + cue * 5) % n; r = ok ? 1.f : 0.f; right += ok; all += ok;
      rs += ok - ring[t % 200]; ring[t % 200] = ok; if (at85 < 0 && t >= 199 && rs >= 170) at85 = t + 1; if (at75 < 0 && t >= 199 && rs >= 150) at75 = t + 1; if (rev && t >= T / 2) { postRight += ok; if (revAt < 0 && t >= T / 2 + 199 && rs >= 170) revAt = t + 1 - T / 2; }
      if ((t + 1) % (T / 8) == 0) { printf(" %.2f", (double)right / (double)(T / 8)); if (t + 1 < T) right = 0; } }
    printf("  | first 0.75 over 200 at %ld, 0.85 at %ld", at75, at85); if (at75 >= 0) { first75 += (double)at75; n75++; } if (rev) { printf(", after the reversal at %ld", revAt); if (revAt >= 0) { revSum += (double)revAt; nRev++; } } printf("\n"); meanLast += (double)right / (double)(T / 8); meanAll += (double)all / (double)T; if (at85 >= 0) { first85 += (double)at85; n85++; } b4_free(b); free(obs); }
  printf("RESULT n %d set %s explore %g: last eighth %.3f, whole life %.3f, reached 0.75 in %d of %d (mean at %.0f), 0.85 in %d of %d (mean at %.0f)", n, set ? set : "-", (double)explore, meanLast / seeds, meanAll / seeds, n75, seeds, n75 ? first75 / n75 : -1., n85, seeds, n85 ? first85 / n85 : -1.);
  if (getenv("B4C_REV")) printf("; after the reversal in %d of %d (mean at %.0f)", nRev, seeds, nRev ? revSum / nRev : -1.); printf("\n");
  return 0;
}
