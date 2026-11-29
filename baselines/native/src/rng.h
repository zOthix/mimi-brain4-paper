// The same generator as src/sim/rng.js, bit for bit.
#ifndef GOD_RNG_H
#define GOD_RNG_H
#include <math.h>
#include <stdint.h>
typedef struct { uint32_t s; } Rng;
static inline double rng_next(Rng *r) {
  uint32_t t = (r->s += 0x6d2b79f5u);
  t = (t ^ (t >> 15)) * (t | 1u);
  t ^= t + (t ^ (t >> 7)) * (t | 61u);
  return (double)(t ^ (t >> 14)) / 4294967296.0;
}
static inline double rng_range(Rng *r, double a, double b) { return a + (b - a) * rng_next(r); }
static inline int rng_int(Rng *r, int n) { return (int)floor(rng_next(r) * n); }
static inline int rng_chance(Rng *r, double p) { return rng_next(r) < p; }
static inline double rng_gauss(Rng *r) {
  double u = rng_next(r); if (u < 1e-9) u = 1e-9;
  double v = rng_next(r);
  return sqrt(-2 * log(u)) * cos(6.283185 * v);
}
// A body's or region's own stream, derived from the world seed and a stable number.
static inline uint32_t rng_mix(uint32_t a, uint32_t b) {
  uint32_t h = a * 0x9E3779B1u ^ (b + 0x7F4A7C15u); h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 12; h *= 0x297A2D39u; h ^= h >> 15; return h;
}
#endif
