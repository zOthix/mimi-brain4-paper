// brain4_pmath.h: float tanh and atan2 that give the same bits on every machine (bug B22, native/findings/brain_v4_bugs.md).
// glibc changed tanhf, atan2f and tanh between 2.36 (lab-server, AWS and Google Debian 12) and 2.41+ (correctly rounded CORE-MATH
// versions; the laptop has 2.44), so the same read gave other lives on the laptop. These are glibc 2.36's own generic routines
// (sysdeps/ieee754/flt-32 s_tanhf.c, s_expm1f.c, e_atan2f.c, s_atanf.c; x86_64 used them, no multiarch variant), in plain C:
// built with -ffp-contract=off they give glibc 2.36's bits wherever they run, so results made on the Debian machines keep their bits.
//
// ====================================================
// Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
//
// Developed at SunPro, a Sun Microsystems, Inc. business.
// Permission to use, copy, modify, and distribute this
// software is freely granted, provided that this notice
// is preserved.
// ====================================================
// (float versions by Ian Lance Taylor, Cygnus Support, ian@cygnus.com)
#ifndef BRAIN4_PMATH_H
#define BRAIN4_PMATH_H
#include <stdint.h>
#include <string.h>
static inline int32_t b4pm_w(float x) { int32_t i; memcpy(&i, &x, 4); return i; }
static inline float b4pm_f(int32_t i) { float x; memcpy(&x, &i, 4); return x; }
static inline float b4pm_abs(float x) { return b4pm_f(b4pm_w(x) & 0x7fffffff); }
static inline float b4pm_expm1f(float x) {
  const float huge = 1.0e+30f, tiny = 1.0e-30f, one = 1.0f, o_threshold = 8.8721679688e+01f, ln2_hi = 6.9313812256e-01f, ln2_lo = 9.0580006145e-06f,
    invln2 = 1.4426950216e+00f, Q1 = -3.3333335072e-02f, Q2 = 1.5873016091e-03f, Q3 = -7.9365076090e-05f, Q4 = 4.0082177293e-06f, Q5 = -2.0109921195e-07f;
  float y, hi, lo, c = 0, t, e, hxs, hfx, r1; int32_t k; uint32_t hx = (uint32_t)b4pm_w(x); const uint32_t xsb = hx & 0x80000000u;
  y = xsb == 0 ? x : -x; (void)y; hx &= 0x7fffffffu;
  if (hx >= 0x4195b844u) {
    if (hx >= 0x42b17218u) { if (hx > 0x7f800000u) return x + x; if (hx == 0x7f800000u) return xsb == 0 ? x : -1.0f; if (x > o_threshold) return huge * huge; }
    if (xsb != 0) { volatile float v = x + tiny; (void)v; return tiny - one; } }
  if (hx > 0x3eb17218u) {
    if (hx < 0x3F851592u) { if (xsb == 0) { hi = x - ln2_hi; lo = ln2_lo; k = 1; } else { hi = x + ln2_hi; lo = -ln2_lo; k = -1; } }
    else { k = (int32_t)(invln2 * x + (xsb == 0 ? 0.5f : -0.5f)); t = (float)k; hi = x - t * ln2_hi; lo = t * ln2_lo; }
    x = hi - lo; c = (hi - x) - lo; }
  else if (hx < 0x33000000u) { volatile float tv = huge + x; t = tv; return x - (t - (huge + x)); }
  else k = 0;
  hfx = 0.5f * x; hxs = x * hfx; r1 = one + hxs * (Q1 + hxs * (Q2 + hxs * (Q3 + hxs * (Q4 + hxs * Q5)))); t = 3.0f - r1 * hfx; e = hxs * ((r1 - t) / (6.0f - x * t));
  if (k == 0) return x - (x * e - hxs);
  e = (x * (e - c) - c); e -= hxs;
  if (k == -1) return 0.5f * (x - e) - 0.5f;
  if (k == 1) { if (x < -0.25f) return -2.0f * (e - (x + 0.5f)); else return one + 2.0f * (x - e); }
  if (k <= -2 || k > 56) { y = one - (e - x); y = b4pm_f((int32_t)((uint32_t)b4pm_w(y) + ((uint32_t)k << 23))); return y - one; }
  if (k < 23) { t = b4pm_f(0x3f800000 - (0x1000000 >> k)); y = t - (e - x); y = b4pm_f((int32_t)((uint32_t)b4pm_w(y) + ((uint32_t)k << 23))); }
  else { t = b4pm_f((0x7f - k) << 23); y = x - (e + t); y += one; y = b4pm_f((int32_t)((uint32_t)b4pm_w(y) + ((uint32_t)k << 23))); }
  return y; }
static inline float b4pm_tanhf(float x) {
  const float one = 1.0f, two = 2.0f, tiny = 1.0e-30f; float t, z; const int32_t jx = b4pm_w(x), ix = jx & 0x7fffffff;
  if (ix >= 0x7f800000) { if (jx >= 0) return one / x + one; else return one / x - one; }
  if (ix < 0x41b00000) {
    if (ix == 0) return x;
    if (ix < 0x24000000) return x * (one + x);
    if (ix >= 0x3f800000) { t = b4pm_expm1f(two * b4pm_abs(x)); z = one - two / (t + two); }
    else { t = b4pm_expm1f(-two * b4pm_abs(x)); z = -t / (t + two); } }
  else z = one - tiny;
  return jx >= 0 ? z : -z; }
static inline float b4pm_atanf(float x) {
  static const float atanhi[] = {4.6364760399e-01f, 7.8539812565e-01f, 9.8279368877e-01f, 1.5707962513e+00f};
  static const float atanlo[] = {5.0121582440e-09f, 3.7748947079e-08f, 3.4473217170e-08f, 7.5497894159e-08f};
  static const float aT[] = {3.3333334327e-01f, -2.0000000298e-01f, 1.4285714924e-01f, -1.1111110449e-01f, 9.0908870101e-02f, -7.6918758452e-02f,
    6.6610731184e-02f, -5.8335702866e-02f, 4.9768779427e-02f, -3.6531571299e-02f, 1.6285819933e-02f};
  const float one = 1.0f, huge = 1.0e30f; float w, s1, s2, z; int32_t id; const int32_t hx = b4pm_w(x), ix = hx & 0x7fffffff;
  if (ix >= 0x4c000000) { if (ix > 0x7f800000) return x + x; if (hx > 0) return atanhi[3] + atanlo[3]; else return -atanhi[3] - atanlo[3]; }
  if (ix < 0x3ee00000) { if (ix < 0x31000000) { if (huge + x > one) return x; } id = -1; }
  else { x = b4pm_abs(x);
    if (ix < 0x3f980000) { if (ix < 0x3f300000) { id = 0; x = (2.0f * x - one) / (2.0f + x); } else { id = 1; x = (x - one) / (x + one); } }
    else { if (ix < 0x401c0000) { id = 2; x = (x - 1.5f) / (one + 1.5f * x); } else { id = 3; x = -1.0f / x; } } }
  z = x * x; w = z * z;
  s1 = z * (aT[0] + w * (aT[2] + w * (aT[4] + w * (aT[6] + w * (aT[8] + w * aT[10])))));
  s2 = w * (aT[1] + w * (aT[3] + w * (aT[5] + w * (aT[7] + w * aT[9]))));
  if (id < 0) return x - x * (s1 + s2);
  z = atanhi[id] - ((x * (s1 + s2) - atanlo[id]) - x); return hx < 0 ? -z : z; }
static inline float b4pm_atan2f(float y, float x) {
  const float tiny = 1.0e-30f, zero = 0.0f, pi_o_4 = 7.8539818525e-01f, pi_o_2 = 1.5707963705e+00f, pi = 3.1415927410e+00f, pi_lo = -8.7422776573e-08f;
  float z; int32_t k, m; const int32_t hx = b4pm_w(x), ix = hx & 0x7fffffff, hy = b4pm_w(y), iy = hy & 0x7fffffff;
  if (ix > 0x7f800000 || iy > 0x7f800000) return x + y;
  if (hx == 0x3f800000) return b4pm_atanf(y);
  m = ((hy >> 31) & 1) | ((hx >> 30) & 2);
  if (iy == 0) { switch (m) { case 0: case 1: return y; case 2: return pi + tiny; default: return -pi - tiny; } }
  if (ix == 0) return hy < 0 ? -pi_o_2 - tiny : pi_o_2 + tiny;
  if (ix == 0x7f800000) {
    if (iy == 0x7f800000) { switch (m) { case 0: return pi_o_4 + tiny; case 1: return -pi_o_4 - tiny; case 2: return 3.0f * pi_o_4 + tiny; default: return -3.0f * pi_o_4 - tiny; } }
    else { switch (m) { case 0: return zero; case 1: return -zero; case 2: return pi + tiny; default: return -pi - tiny; } } }
  if (iy == 0x7f800000) return hy < 0 ? -pi_o_2 - tiny : pi_o_2 + tiny;
  k = (iy - ix) >> 23;
  if (k > 60) z = pi_o_2 + 0.5f * pi_lo; else if (hx < 0 && k < -60) z = 0.0f; else z = b4pm_atanf(b4pm_abs(y / x));
  switch (m) { case 0: return z; case 1: return b4pm_f(b4pm_w(z) ^ (int32_t)0x80000000); case 2: return pi - (z - pi_lo); default: return (z - pi_lo) - pi; } }
#endif
