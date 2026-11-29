// Bug hunt probe (native/findings/brain_v4_bugs.md B3): how many of the failure memory's (brain4_fmem.h) and the rule memory's
// (brain4_rule.h) slots can a key reach? Keys are made odd (h | 1, so that 0 means an empty slot) and the slot is key % slots: with
// an even number of slots (4096, 32768, 65536: every setting used) only the odd slots are ever reached.
#include "brain4_fmem.h"
#include "brain4_rule.h"
#include <stdio.h>
int main(void) {
  const int ni = 24, slotsF[3] = {4096, 32768, 65536}; uint32_t r = 12345u; float x[24]; int bad = 0;
  for (int v = 0; v < 3; v++) { B4FSet s = b4f_set_default(); s.slots = slotsF[v]; B4F *f = b4f_new(ni, 3, s); B4USet us = b4u_set_default(); us.slots = slotsF[v]; B4U *u = b4u_new(ni, 3, us);
    char *hitF = calloc((size_t)s.slots, 1), *hitU = calloc((size_t)us.slots, 1); long nF = 0, nU = 0, evenF = 0, evenU = 0;
    for (int n = 0; n < 400000; n++) { for (int i = 0; i < ni; i++) { r = r * 1664525u + 1013904223u; x[i] = (float)(r >> 8) / 16777216.f * 2.f - 1.f; }
      const uint32_t kf = b4f_key(f, x), ku = b4u_key(u, x); const int iF = b4f_slot(f, kf, 1), iU = b4u_slot(u, ku, 1); /* the slot the memory itself picks */
      if (!hitF[iF]) { hitF[iF] = 1; nF++; evenF += (iF & 1) == 0; } if (!hitU[iU]) { hitU[iU] = 1; nU++; evenU += (iU & 1) == 0; } }
    printf("SLOTS %d fmem reached %ld (even %ld) rule reached %ld (even %ld) of %d\n", slotsF[v], nF, evenF, nU, evenU, slotsF[v]);
    bad += nF <= slotsF[v] / 2 || nU <= slotsF[v] / 2; free(hitF); free(hitU); b4f_free(f); b4u_free(u); }
  printf("VERDICT %s half of the slots unreachable\n", bad ? "BUG" : "no-bug"); return 0; }
