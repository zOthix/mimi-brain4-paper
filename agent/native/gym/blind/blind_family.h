// blind_family.h: the interface a blind task family implements (E2 of the libbrain4 paper; spec in SPEC.md).
// A family is a procedurally generated task. Each LIFE draws its own problem from the seed, so that only learning within the life
// (or having learned how to learn) can solve it. The learner sees BF_NOBS numbers each thought and sends back BF_NACT numbers.
#ifndef BLIND_FAMILY_H
#define BLIND_FAMILY_H
#include <stdint.h>
#include <stddef.h>
#define BF_NOBS 24   // senses per thought. Slots 0, 6 and 7 belong to the harness (see SPEC.md); a family writes 0 there.
#define BF_NACT 3    // acts per thought, each in [-1, 1] (the harness clamps them).
#define BF_LIFE 12000 // thoughts in one life

typedef struct BFRng { uint64_t s; } BFRng; // the only randomness a family may use (splitmix64)
static inline uint64_t bf_next(BFRng *r) { uint64_t z = (r->s += 0x9E3779B97F4A7C15ull); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31); }
static inline float bf_unif(BFRng *r) { return (float)((bf_next(r) >> 40) * (1.0 / 16777216.0)); } // [0, 1)
static inline int bf_int(BFRng *r, int n) { return (int)(bf_unif(r) * (float)n) % n; }                // 0 .. n-1

typedef struct BFStep {
  float reward;     // what is felt this thought, in [-1, 1]
  int trial_end;    // 1 if a trial ended at this thought
  int trial_ok;     // with trial_end: 1 right, 0 wrong
} BFStep;

typedef struct BFamily {
  const char *name;   // short lower-case name, unique
  const char *what;   // one sentence: what must be learned within the life
  int W, C;           // criterion: C right of the last W trials (the problem counts as learned at the trial where this first holds)
  int cap;            // trials a problem may take; at the cap it counts as never learned
  int extra;          // trials kept on a learned problem before the harness asks for a new one (0 = at once)
  size_t state_size;  // bytes of state the harness allocates for one life (zeroed before init)
  void (*init)(void *st, uint64_t seed, float *obs);  // a new life: draw its first problem from seed; write the first senses into obs
  BFStep (*step)(void *st, const float *act, float *obs); // the learner's act answers the last obs; write the next senses into obs
  void (*next_problem)(void *st); // the harness asks for a new problem of the same family (a change within the life); keep the life going
} BFamily;

extern const BFamily BLIND_FAMILIES[];  // the families written for E2, in a fixed order
extern const int BLIND_N;               // how many
#endif
