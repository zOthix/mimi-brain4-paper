// Brain v4's cost (brain4.h; native/findings/brain_v4_evo.md): N bodies' thoughts together with every sense live, as in the game, on one
// CPU core and on the GPU, and whether the two gave the same bits.
// usage: b4_bench <bodies> [steps] [settings, as GOD_B4]   (B4_BENCH_CPU=0: the GPU alone; GOD_B4_THREADS: the GPU's threads a brain)
#include "brain4.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static double now_ms(void) { struct timespec a; clock_gettime(CLOCK_MONOTONIC, &a); return (double)a.tv_sec * 1e3 + (double)a.tv_nsec / 1e6; }
int main(int argc, char **argv) {
  const int N = argc > 1 ? atoi(argv[1]) : 50, STEPS = argc > 2 ? atoi(argv[2]) : 20; enum { OBS = 99, ACT = 29 }; /* the game's sizes, for a cost to set beside its */ B4Set s = b4_set_for(OBS, ACT); if (argc > 3) b4_set_parse(&s, argv[3]);
  const int cpu = !(getenv("B4_BENCH_CPU") && !strcmp(getenv("B4_BENCH_CPU"), "0")), gpu = b4_gpu_load(NULL); float x[OBS];
  B4 **c = malloc(sizeof(B4 *) * (size_t)N), **g = malloc(sizeof(B4 *) * (size_t)N); Rng r = {3}, rc = {9}, rg = {9};
  for (int i = 0; i < N; i++) { Rng q = r; c[i] = b4_new(s, NULL, &r); g[i] = b4_new(s, NULL, &q); }
  double msC = 0, msG = 0, best = 1e30; int same = 1;
  for (int t = 0; t < s.T + 4 + STEPS; t++) {
    for (int i = 0; i < N; i++) { for (int q = 0; q < OBS; q++) x[q] = (float)sin(0.37 * q + 0.11 * t + i); const double rew = sin(t * 0.3 + i);
      if (cpu) b4_feed(c[i], x, rew, 0, 0, 0.25, &rc, 0, NULL); if (gpu) b4_feed(g[i], x, rew, 0, 0, 0.25, &rg, 0, NULL); }
    if (cpu) { const double a = now_ms(); for (int i = 0; i < N; i++) b4_run(c[i]); if (t >= s.T + 4) msC += now_ms() - a; }
    if (gpu) { const double a = now_ms(); b4_gpu_run(g, N); const double d = now_ms() - a; if (t >= s.T + 4) { msG += d; if (d < best) best = d; } }
    if (cpu && gpu) for (int i = 0; i < N; i++) same &= !memcmp(b4_out(c[i]), b4_out(g[i]), sizeof(float) * (size_t)B4O_FLOATS(ACT));
  }
  if (cpu && gpu) for (int i = 0; i < N; i++) { b4_host(g[i]); same &= !memcmp(c[i]->blk, g[i]->blk, sizeof(float) * (size_t)c[i]->k.nKeep); }
  printf("%d bodies, H %d, T %d, %d weights, %.2f MB a mind\n", N, s.H, s.T, c[0]->k.P, (double)c[0]->nF * 4 / 1048576);
  if (cpu) printf("  CPU (one core): %.3f ms a thought (%.1f ms for all)\n", msC / STEPS / N, msC / STEPS);
  if (gpu) printf("  GPU: %.4f ms a thought (%.2f ms for all; the best step %.2f ms)\n", msG / STEPS / N, msG / STEPS, best); else printf("  GPU: none\n");
  if (cpu && gpu) printf("  the GPU's bits are %s\n", same ? "the CPU's" : "NOT the CPU's");
  return cpu && gpu && !same;
}
