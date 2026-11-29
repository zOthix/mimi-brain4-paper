// families.c: 8 blind task families for E2 (see SPEC.md, README.md).
#include "blind_family.h"
#include <string.h>

typedef struct { BFRng r; int p[8]; int t[8]; float x[8]; } S; // p: problem, t: trial state, x: float problem/trial values

#define ST S *s = (S *)st
static int amax(const float *a) { int k = 0; if (a[1] > a[k]) k = 1; if (a[2] > a[k]) k = 2; return k; }
static void clr(float *o) { memset(o, 0, sizeof(float) * BF_NOBS); }
static float rs(S *s) { return bf_unif(&s->r) * 2.0f - 1.0f; }
static int sig(float v) { return v > 0 ? 1 : (v < 0 ? -1 : 0); }
static void shuf3(S *s, int *p) {
  p[0] = 0; p[1] = 1; p[2] = 2;
  for (int i = 2; i > 0; i--) { int j = bf_int(&s->r, i + 1), q = p[i]; p[i] = p[j]; p[j] = q; }
}

// ---- 0 bandit3: which of 3 arms pays (0.8 vs 0.2)
static void f0_init(void *st, uint64_t seed, float *o) { ST; s->r.s = seed; s->p[0] = bf_int(&s->r, 3); clr(o); o[1] = 0.5f; }
static BFStep f0_step(void *st, const float *a, float *o) {
  ST; BFStep b = {0, 1, 0};
  int k = amax(a), best = s->p[0];
  int pay = bf_unif(&s->r) < (k == best ? 0.8f : 0.2f);
  b.reward = pay ? 1.0f : -0.3f; b.trial_ok = (k == best);
  clr(o); o[1] = 0.5f; return b;
}
static void f0_next(void *st) { ST; s->p[0] = (s->p[0] + 1 + bf_int(&s->r, 2)) % 3; }

// ---- 1 cuemap: 5 cues, each maps to left/right (act[0] sign), hidden table
static void f1_cue(S *s, float *o) { clr(o); s->t[0] = bf_int(&s->r, 5); o[1 + s->t[0]] = 1.0f; }
static void f1_init(void *st, uint64_t seed, float *o) { ST; s->r.s = seed; for (int i = 0; i < 5; i++) s->p[i] = bf_int(&s->r, 2); f1_cue(s, o); }
static BFStep f1_step(void *st, const float *a, float *o) {
  ST; BFStep b = {0, 1, 0};
  b.trial_ok = ((a[0] > 0) == (s->p[s->t[0]] == 1));
  b.reward = b.trial_ok ? 1.0f : -1.0f;
  f1_cue(s, o); return b;
}
static void f1_next(void *st) {
  ST; int q[5], d;
  do { d = 0; for (int i = 0; i < 5; i++) { int m = bf_int(&s->r, 2); q[i] = s->p[i] ^ m; d += m; } } while (d < 3);
  memcpy(s->p, q, sizeof q);
}

// ---- 2 relevantfeature: two visible features, one decides, with hidden polarity; 4 noise senses
static void f2_draw(S *s, float *o) {
  clr(o);
  for (int i = 0; i < 2; i++) { float v = (bf_int(&s->r, 2) ? 1.0f : -1.0f) * (0.3f + 0.7f * bf_unif(&s->r)); s->x[i] = v; o[1 + i] = v; }
  for (int i = 0; i < 4; i++) o[8 + i] = rs(s);
}
static void f2_init(void *st, uint64_t seed, float *o) { ST; s->r.s = seed; s->p[0] = bf_int(&s->r, 2); s->p[1] = bf_int(&s->r, 2); f2_draw(s, o); }
static BFStep f2_step(void *st, const float *a, float *o) {
  ST; BFStep b = {0, 1, 0};
  float v = s->x[s->p[0]]; if (s->p[1]) v = -v;
  b.trial_ok = ((a[0] > 0) == (v > 0));
  b.reward = b.trial_ok ? 1.0f : -1.0f;
  f2_draw(s, o); return b;
}
static void f2_next(void *st) { ST; int q = (s->p[0] * 2 + s->p[1] + 1 + bf_int(&s->r, 3)) % 4; s->p[0] = q >> 1; s->p[1] = q & 1; }

// ---- 3 delaymatch: cue shown once, blank delay (1-3 thoughts), then a respond prompt; right option = hidden perm[cue]
static void f3_cue(S *s, float *o) { clr(o); s->t[0] = 0; s->t[1] = bf_int(&s->r, 3); o[1 + s->t[1]] = 1.0f; }
static void f3_init(void *st, uint64_t seed, float *o) { ST; s->r.s = seed; shuf3(s, s->p); s->p[3] = 1 + bf_int(&s->r, 3); f3_cue(s, o); }
static BFStep f3_step(void *st, const float *a, float *o) {
  ST; BFStep b = {0, 0, 0};
  int D = s->p[3];
  if (s->t[0] == D + 1) {
    b.trial_end = 1; b.trial_ok = (amax(a) == s->p[s->t[1]]);
    b.reward = b.trial_ok ? 1.0f : -1.0f;
    f3_cue(s, o);
  } else {
    s->t[0]++; clr(o);
    if (s->t[0] == D + 1) o[4] = 1.0f; else o[5] = 1.0f;
  }
  return b;
}
static void f3_next(void *st) {
  ST; int q[3], same;
  do { shuf3(s, q); same = (q[0] == s->p[0] && q[1] == s->p[1] && q[2] == s->p[2]); } while (same);
  memcpy(s->p, q, sizeof q); s->p[3] = 1 + bf_int(&s->r, 3);
}

// ---- grid helpers (7x7 field, position in t[0], t[1], steps in t[2])
static void g_move(S *s, const float *a) {
  float m0 = a[0] < 0 ? -a[0] : a[0], m1 = a[1] < 0 ? -a[1] : a[1];
  if (m0 < 0.3f && m1 < 0.3f) return;
  if (m0 >= m1) { s->t[0] += a[0] > 0 ? 1 : -1; if (s->t[0] < 0) s->t[0] = 0; if (s->t[0] > 6) s->t[0] = 6; }
  else { s->t[1] += a[1] > 0 ? 1 : -1; if (s->t[1] < 0) s->t[1] = 0; if (s->t[1] > 6) s->t[1] = 6; }
}
static void g_obs(S *s, float *o) { clr(o); o[1] = s->t[0] / 3.0f - 1.0f; o[2] = s->t[1] / 3.0f - 1.0f; }

// ---- 4 hiddengoal: reach a hidden cell of a 7x7 field, starting somewhere random, 16 moves
static void f4_trial(S *s) {
  do { s->t[0] = bf_int(&s->r, 7); s->t[1] = bf_int(&s->r, 7); } while (s->t[0] == s->p[0] && s->t[1] == s->p[1]);
  s->t[2] = 0;
}
static void f4_init(void *st, uint64_t seed, float *o) { ST; s->r.s = seed; s->p[0] = bf_int(&s->r, 7); s->p[1] = bf_int(&s->r, 7); f4_trial(s); g_obs(s, o); }
static BFStep f4_step(void *st, const float *a, float *o) {
  ST; BFStep b = {0, 0, 0};
  g_move(s, a); s->t[2]++;
  if (s->t[0] == s->p[0] && s->t[1] == s->p[1]) { b.reward = 1.0f; b.trial_end = 1; b.trial_ok = 1; }
  else if (s->t[2] >= 16) { b.reward = -0.2f; b.trial_end = 1; }
  if (b.trial_end) f4_trial(s);
  g_obs(s, o); return b;
}
static void f4_next(void *st) {
  ST; int x, y;
  do { x = bf_int(&s->r, 7); y = bf_int(&s->r, 7); } while (x == s->p[0] && y == s->p[1]);
  s->p[0] = x; s->p[1] = y;
}

// ---- 5 cuecorner: from the centre, a cue (3 kinds) tells which corner pays, by a hidden table; 12 moves
static void f5_trial(S *s, float *o) { s->t[0] = 3; s->t[1] = 3; s->t[2] = 0; s->t[3] = bf_int(&s->r, 3); g_obs(s, o); o[3 + s->t[3]] = 1.0f; }
static void f5_map(S *s, int *p) {
  int c[4] = {0, 1, 2, 3};
  for (int i = 3; i > 0; i--) { int j = bf_int(&s->r, i + 1), q = c[i]; c[i] = c[j]; c[j] = q; }
  p[0] = c[0]; p[1] = c[1]; p[2] = c[2];
}
static void f5_init(void *st, uint64_t seed, float *o) { ST; s->r.s = seed; f5_map(s, s->p); f5_trial(s, o); }
static BFStep f5_step(void *st, const float *a, float *o) {
  ST; BFStep b = {0, 0, 0};
  g_move(s, a); s->t[2]++;
  int x = s->t[0], y = s->t[1];
  if ((x == 0 || x == 6) && (y == 0 || y == 6)) {
    int c = (x == 6) + 2 * (y == 6);
    b.trial_end = 1;
    if (c == s->p[s->t[3]]) { b.reward = 1.0f; b.trial_ok = 1; } else b.reward = -0.5f;
  } else if (s->t[2] >= 12) { b.trial_end = 1; b.reward = -0.1f; }
  if (b.trial_end) f5_trial(s, o); else { int c = s->t[3]; g_obs(s, o); o[3 + c] = 1.0f; }
  return b;
}
static void f5_next(void *st) {
  ST; int q[3], d;
  do { f5_map(s, q); d = (q[0] != s->p[0]) + (q[1] != s->p[1]) + (q[2] != s->p[2]); } while (d < 2);
  memcpy(s->p, q, sizeof q);
}

// ---- 6 sequence: press a hidden sequence of 4 (3 buttons) in order; the trial ends at the first error; no step counter is sensed
static void f6_obs(S *s, float *o) { clr(o); if (s->t[1] < 3) o[1 + s->t[1]] = 1.0f; if (s->t[0] == 0) o[4] = 1.0f; }
static void f6_init(void *st, uint64_t seed, float *o) { ST; s->r.s = seed; for (int i = 0; i < 4; i++) s->p[i] = bf_int(&s->r, 3); s->t[0] = 0; s->t[1] = 3; f6_obs(s, o); }
static BFStep f6_step(void *st, const float *a, float *o) {
  ST; BFStep b = {0, 0, 0};
  int k = amax(a);
  if (k != s->p[s->t[0]]) { b.reward = -0.3f; b.trial_end = 1; s->t[0] = 0; s->t[1] = 3; }
  else {
    s->t[0]++; s->t[1] = k;
    if (s->t[0] == 4) { b.reward = 1.0f; b.trial_end = 1; b.trial_ok = 1; s->t[0] = 0; s->t[1] = 3; }
  }
  f6_obs(s, o); return b;
}
static void f6_next(void *st) {
  ST; int q[4], d;
  do { d = 0; for (int i = 0; i < 4; i++) { q[i] = bf_int(&s->r, 3); d += q[i] != s->p[i]; } } while (d < 2);
  memcpy(s->p, q, sizeof q);
}

// ---- 7 linearrule: label = sign(w.x) over 4 senses, one of them irrelevant; new inputs every trial (generalise to new cues)
static void f7_draw(S *s, float *o) {
  float d;
  clr(o);
  do { d = 0; for (int i = 0; i < 4; i++) { s->x[4 + i] = rs(s); d += s->x[i] * s->x[4 + i]; } } while (d < 0.4f && d > -0.4f);
  for (int i = 0; i < 4; i++) o[1 + i] = s->x[4 + i];
  o[8] = rs(s); o[9] = rs(s);
}
static void f7_w(S *s, float *w) {
  int z = bf_int(&s->r, 4);
  for (int i = 0; i < 4; i++) w[i] = (i == z) ? 0.0f : (bf_int(&s->r, 2) ? 1.0f : -1.0f) * (0.5f + 0.5f * bf_unif(&s->r));
}
static void f7_init(void *st, uint64_t seed, float *o) { ST; s->r.s = seed; f7_w(s, s->x); f7_draw(s, o); }
static BFStep f7_step(void *st, const float *a, float *o) {
  ST; BFStep b = {0, 1, 0};
  float d = 0; for (int i = 0; i < 4; i++) d += s->x[i] * s->x[4 + i];
  b.trial_ok = ((a[0] > 0) == (d > 0));
  b.reward = b.trial_ok ? 1.0f : -1.0f;
  f7_draw(s, o); return b;
}
static void f7_next(void *st) {
  ST; float w[4]; int same;
  do { f7_w(s, w); same = 1; for (int i = 0; i < 4; i++) if (sig(w[i]) != sig(s->x[i])) same = 0; } while (same);
  memcpy(s->x, w, sizeof w);
}

#define FAM(nm, wh, W, C, cap, ex, ini, stp, nxt) { nm, wh, W, C, cap, ex, sizeof(S), ini, stp, nxt }
const BFamily BLIND_FAMILIES[] = {
  FAM("bandit3", "which of 3 arms pays more often (0.8 vs 0.2)", 20, 17, 120, 10, f0_init, f0_step, f0_next),
  FAM("cuemap5", "a hidden left/right answer for each of 5 cues", 24, 22, 200, 10, f1_init, f1_step, f1_next),
  FAM("relevantfeature", "which of 2 visible features decides, and with which polarity, among noise senses", 20, 19, 150, 10, f2_init, f2_step, f2_next),
  FAM("delaymatch", "after a blank delay, press the option tied to a cue shown earlier (hidden table)", 15, 14, 120, 10, f3_init, f3_step, f3_next),
  FAM("hiddengoal", "walk a 7x7 field to a hidden goal cell from random starts", 12, 11, 100, 5, f4_init, f4_step, f4_next),
  FAM("cuecorner", "walk from the centre to the corner that the cue colour names (hidden table)", 10, 9, 100, 5, f5_init, f5_step, f5_next),
  FAM("sequence4", "press a hidden sequence of 4 buttons in order, with no step counter sensed", 10, 9, 150, 10, f6_init, f6_step, f6_next),
  FAM("linearrule", "a hidden weighted sum of 4 senses decides, new inputs each trial, one sense irrelevant", 30, 27, 250, 10, f7_init, f7_step, f7_next),
};
const int BLIND_N = 8;
