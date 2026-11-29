// Bug hunt probe (native/findings/brain_v4_bugs.md, suspect "b4_retune keeps the sizes but not sit"): a loaded mind given sit=S by
// b4_retune, with no room laid out for situations (b4_room makes that room; the modes arm and b4_choose call it, the gym's v4 arm,
// b4_mix, b4_omni, b4_choice and fice.py do not). Run it under the address sanitizer: a write past the mind's blocks is the bug.
// usage: b4_retune_sit MIND.b4 [settings, default sit=4] [steps, default 300]
#include "brain4.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
static float obsv(int t, int c) { uint32_t x = (uint32_t)(t * 7919 + c * 104729 + 1); x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return (float)(x % 2001) / 1000.f - 1.f; }
int main(int argc, char **argv) {
  if (argc < 2) return 2; const char *st = argc > 2 ? argv[2] : "sit=4"; const int n = argc > 3 ? atoi(argv[3]) : 300;
  B4 *b = b4_load_path(argv[1]); if (!b) { printf("RETUNESIT load failed\n"); return 3; }
  printf("RETUNESIT loaded ex %d rec %d sit %d\n", b->set.ex, b->set.rec, b->set.sit);
  const int ok = b4_retune(b, st); printf("RETUNESIT retune '%s' ok %d -> set.sit %d k.s.sit %d\n", st, ok, b->set.sit, b->k.s.sit); fflush(stdout);
  const int ni = b4_obs_dim(b); float *o = malloc(sizeof(float) * (size_t)ni); double s = 0;
  for (int t = 0; t < n; t++) { for (int c = 0; c < ni; c++) o[c] = obsv(t, c); const float *a = b4_step(b, o, obsv(t, 999) > 0.6f ? 1.f : 0.f, 0); s += a[0]; }
  printf("RETUNESIT lived %d thoughts sum %.6f\n", n, s); free(o); b4_free(b); return 0; }
