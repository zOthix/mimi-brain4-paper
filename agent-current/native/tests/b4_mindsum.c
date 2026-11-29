// b4_mindsum FILE...: what a mind file holds, as this build reads it: its settings (set and base, by name) and one hash of everything
// else it keeps (the mind's floats, its last outcome, its action spec, its draws, its exploration). Two files that print the same lines
// hold the same mind, whatever their file version (the 2026-11-25 cleanup's same-bits check: native/findings/brain_v4_clean.md).
#include "../src/brain4.h"
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
static uint64_t fnv(uint64_t h, const void *p, size_t n) { const unsigned char *c = p; for (size_t i = 0; i < n; i++) { h ^= c[i]; h *= 1099511628211ull; } return h; }
int main(int argc, char **argv) {
  int bad = 0;
  for (int a = 1; a < argc; a++) {
    B4 *b = b4_load_path(argv[a]); if (!b) { printf("%s: NOT LOADED\n", argv[a]); bad = 1; continue; }
    int n = b4_set_text(&b->set, NULL, 0) + 1; char *t = malloc((size_t)n); b4_set_text(&b->set, t, n); printf("%s set %s\n", argv[a], t);
    b4_set_text(&b->base, t, n); printf("%s base %s\n", argv[a], t); free(t);
    uint64_t h = 1469598103934665603ull; h = fnv(h, b->blk, sizeof(float) * (size_t)b->k.nKeep); h = fnv(h, &b->pendR, sizeof b->pendR);
    h = fnv(h, &b->nCont, sizeof(int) * (2 + B4_DISC_MAX)); h = fnv(h, &b->rng.s, sizeof b->rng.s); h = fnv(h, &b->explore, sizeof b->explore);
    printf("%s mind %016llx keep %d\n", argv[a], (unsigned long long)h, b->k.nKeep); b4_free(b);
  }
  return bad;
}
