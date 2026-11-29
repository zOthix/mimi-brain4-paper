// Paper E3 unit test driver: replays a recorded stream through native/src/brain4_fmem.h and writes the acts it sends.
// usage: fmem_drv SETTINGS IN OUT   (SETTINGS: b4f_set_parse text on top of b4f_set_default() with skip 6,7, as b4_gym.c fmem_new; "-" = none)
// IN: records of int32 newlife, float32 obs[24], float32 rew, float32 u[3]; OUT: float32 a[3] per record, then per life a line of counters on stdout.
#include <stdio.h>
#include "brain4_fmem.h"
int main(int argc, char **argv) {
  if (argc < 4) return 2; B4FSet s = b4f_set_default(); s.skip = 1u << 6 | 1u << 7; if (argv[1][0] != '-' && !b4f_set_parse(&s, argv[1])) { fprintf(stderr, "bad settings\n"); return 2; }
  FILE *in = fopen(argv[2], "rb"), *out = fopen(argv[3], "wb"); if (!in || !out) return 3; B4F *f = b4f_new(24, 3, s); int nl; float x[24], r, u[3], a[3]; long n = 0, lives = 0;
  while (fread(&nl, 4, 1, in) == 1 && fread(x, 4, 24, in) == 24 && fread(&r, 4, 1, in) == 1 && fread(u, 4, 3, in) == 3) {
    if (nl) { if (lives) printf("LIFE %ld still %ld paid %ld failed %ld biased %ld evicted %ld\n", lives, f->nStill, f->nPaid, f->nFail, f->nBias, f->nEvict); b4f_reset(f); lives++; }
    b4f_map(f, x, r, u, a); fwrite(a, 4, 3, out); n++; }
  printf("LIFE %ld still %ld paid %ld failed %ld biased %ld evicted %ld\n", lives, f->nStill, f->nPaid, f->nFail, f->nBias, f->nEvict); fprintf(stderr, "records %ld\n", n); b4f_free(f); fclose(out); return 0; }
