// Bug hunt probe (native/findings/brain_v4_bugs.md): does a mind survive a save and a load mid-life, bit for bit?
// usage: b4_roundtrip MIND.b4 [steps] [settings]   (settings: b4_retune text applied after loading, the same in both paths)
// Path A lives 2n thoughts straight. Path B lives n, saves, loads, lives n more. Every output of every thought is compared.
// Also: load then save gives the file's own bytes back (RESAVE), and b4_copy into a fresh mind of the same settings lives the same (COPY).
#include "brain4.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
static float obsv(int t, int c) { uint32_t x = (uint32_t)(t * 7919 + c * 104729 + 1); x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return (float)(x % 2001) / 1000.f - 1.f; }
static int live(B4 *b, int t0, int t1, float *rec) { const int ni = b4_obs_dim(b), na = b4_act_dim(b); float *o = malloc(sizeof(float) * (size_t)ni);
  for (int t = t0; t < t1; t++) { for (int c = 0; c < ni; c++) o[c] = obsv(t, c); const float r = obsv(t, 999) > 0.6f ? 1.f : 0.f; const float *a = b4_step(b, o, r, 0);
    memcpy(rec + (size_t)t * (size_t)(na + 2), a, sizeof(float) * (size_t)na); rec[(size_t)t * (size_t)(na + 2) + na] = b4_value(b); rec[(size_t)t * (size_t)(na + 2) + na + 1] = b4_surprise(b); }
  free(o); return na + 2; }
static int first_diff(const float *a, const float *b, int t0, int t1, int w) { for (int t = t0; t < t1; t++) if (memcmp(a + (size_t)t * (size_t)w, b + (size_t)t * (size_t)w, sizeof(float) * (size_t)w)) return t; return -1; }
int main(int argc, char **argv) {
  if (argc < 2) return 2; const int n = argc > 2 ? atoi(argv[2]) : 200; const char *st = argc > 3 ? argv[3] : NULL; char tmp[4096]; snprintf(tmp, sizeof tmp, "%s.rt.tmp", argv[1]);
  B4 *a = b4_load_path(argv[1]); if (!a) { printf("ROUNDTRIP %s LOAD FAILED\n", argv[1]); return 3; } if (st) b4_retune(a, st);
  { B4 *r = b4_load_path(argv[1]); b4_save_path(r, tmp); FILE *f1 = fopen(argv[1], "rb"), *f2 = fopen(tmp, "rb"); long same = 1, len = 0; int c1, c2; do { c1 = fgetc(f1); c2 = fgetc(f2); len++; if (c1 != c2) { same = 0; break; } } while (c1 != EOF); fclose(f1); fclose(f2);
    printf("RESAVE %s bytes_equal %s (at byte %ld)\n", argv[1], same ? "yes" : "NO", same ? -1 : len - 1); b4_free(r); }
  const int w = b4_act_dim(a) + 2; float *ra = calloc((size_t)(2 * n) * (size_t)w, sizeof(float)), *rb = calloc((size_t)(2 * n) * (size_t)w, sizeof(float)), *rc = calloc((size_t)(2 * n) * (size_t)w, sizeof(float));
  live(a, 0, 2 * n, ra);
  B4 *b = b4_load_path(argv[1]); if (st) b4_retune(b, st); live(b, 0, n, rb); b4_save_path(b, tmp); b4_free(b); b = b4_load_path(tmp); live(b, n, 2 * n, rb);
  const int d0 = first_diff(ra, rb, 0, n, w), d1 = first_diff(ra, rb, n, 2 * n, w);
  printf("ROUNDTRIP %s settings %s thoughts %d before_save %s after_load %s (first differing thought %d)\n", argv[1], st ? st : "-", n, d0 < 0 ? "same" : "DIFF", d1 < 0 ? "same" : "DIFF", d1 >= 0 ? d1 : d0);
  { B4 *c = b4_load_path(argv[1]); if (st) b4_retune(c, st); B4 *d = b4_load_path(argv[1]); if (st) b4_retune(d, st); live(c, 0, n, rc); live(d, 0, n, rb); b4_copy(d, c); /* d: c's mind, its own rng and settings, which load gave the same */ d->rng = c->rng; d->explore = c->explore; d->pendR = c->pendR;
    live(c, n, 2 * n, rc); live(d, n, 2 * n, rb); const int dc = first_diff(rc, rb, n, 2 * n, w); printf("COPY %s after b4_copy %s (first differing thought %d)\n", argv[1], dc < 0 ? "same" : "DIFF", dc); b4_free(c); b4_free(d); }
  remove(tmp); b4_free(a); free(ra); free(rb); free(rc); return 0;
}
