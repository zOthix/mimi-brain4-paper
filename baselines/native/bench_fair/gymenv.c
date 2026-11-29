// thin C layer so Python can drive native/gym (the Brain Gym) as a gymnasium env
#include <stdlib.h>
#include "gym.h"
void *ge_new(const char *fam, unsigned seed) { Gym *g = calloc(1, sizeof(Gym)); int f = gym_fam(fam); if (f < 0) return 0; gym_init(g, f, seed); return g; }
const float *ge_obs(void *g) { return ((Gym *)g)->obs; }
float ge_step(void *g, const float *a) { return gym_step((Gym *)g, a); }
// out: trials, first, firstAt, laterN, later, accLast, eff
void ge_result(void *g, float *out) { GymRes r; gym_result((Gym *)g, &r); out[0] = r.trials; out[1] = r.first; out[2] = r.firstAt; out[3] = r.laterN; out[4] = r.later; out[5] = r.accLast; out[6] = r.eff; }
void ge_free(void *g) { gym_free((Gym *)g); free(g); }
// per-trial record: number of trials so far, whether trial i was right, the problem (block between arm swaps) now in
int ge_ntr(void *g) { return ((Gym *)g)->nTr; }
int ge_ok(void *g, int i) { return ((Gym *)g)->ok[i]; }
int ge_prob(void *g) { return ((Gym *)g)->problem; }
