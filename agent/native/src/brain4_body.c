// libbrain4's body map (brain4_body.h).
#include "brain4_body.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stddef.h>
struct B4Y { int nS, nA, have, k, chg; B4YSet s; float *J, *P, *v, *r, *prev, *last, *W, *tmp; int *n, *mv, *idx; };
B4YSet b4y_set_default(void) { B4YSet s = {1.f, 0.8f, 0.01f, 3.f, 50, 0.01f, 0.4f}; return s; }
int b4y_set_parse(B4YSet *s, const char *t) {
  static const struct { const char *k; int isInt; size_t off; } K[] = {{"lam", 0, offsetof(B4YSet, lam)}, {"ev", 0, offsetof(B4YSet, ev)}, {"rate", 0, offsetof(B4YSet, rate)}, {"jump", 0, offsetof(B4YSet, jump)}, {"warm", 1, offsetof(B4YSet, warm)}, {"ridge", 0, offsetof(B4YSet, ridge)}, {"out", 0, offsetof(B4YSet, out)}};
  while (t && *t) { const char *eq = strchr(t, '='); if (!eq) return 0; int hit = 0;
    for (size_t i = 0; i < sizeof K / sizeof *K; i++) if (strlen(K[i].k) == (size_t)(eq - t) && !strncmp(K[i].k, t, (size_t)(eq - t))) { if (K[i].isInt) *(int *)((char *)s + K[i].off) = atoi(eq + 1); else *(float *)((char *)s + K[i].off) = (float)atof(eq + 1); hit = 1; }
    if (!hit) return 0; t = strchr(eq, ','); if (t) t++; }
  return 1; }
void b4y_reset(B4Y *y) { const int nS = y->nS, nA = y->nA; memset(y->J, 0, sizeof(float) * (size_t)(nS * nA)); memset(y->P, 0, sizeof(float) * (size_t)(nA * nA)); for (int o = 0; o < nA; o++) y->P[o * nA + o] = 100.f;
  memset(y->v, 0, sizeof(float) * (size_t)nS); memset(y->r, 0, sizeof(float) * (size_t)nS); memset(y->n, 0, sizeof(int) * (size_t)nS); memset(y->mv, 0, sizeof(int) * (size_t)nS); memset(y->W, 0, sizeof(float) * (size_t)(nA * nA)); for (int o = 0; o < nA; o++) y->W[o * nA + o] = 1.f; y->have = 0; y->k = 0; y->chg = 0; }
B4Y *b4y_new(int nS, int nA, B4YSet set) { if (nS < 1 || nA < 1 || nA > 16) return NULL; B4Y *y = calloc(1, sizeof(B4Y)); if (!y) return NULL; y->nS = nS; y->nA = nA; y->s = set;
  y->J = malloc(sizeof(float) * (size_t)(nS * nA)); y->P = malloc(sizeof(float) * (size_t)(nA * nA)); y->v = malloc(sizeof(float) * (size_t)nS); y->r = malloc(sizeof(float) * (size_t)nS); y->prev = malloc(sizeof(float) * (size_t)nS); y->last = malloc(sizeof(float) * (size_t)nA); y->W = malloc(sizeof(float) * (size_t)(nA * nA)); y->tmp = malloc(sizeof(float) * (size_t)(6 * nA * nA + 4 * nA)); y->n = malloc(sizeof(int) * (size_t)nS); y->mv = malloc(sizeof(int) * (size_t)nS); y->idx = malloc(sizeof(int) * (size_t)nA);
  if (!y->J || !y->P || !y->v || !y->r || !y->prev || !y->last || !y->W || !y->tmp || !y->n || !y->mv || !y->idx) { b4y_free(y); return NULL; } b4y_reset(y); return y; }
void b4y_free(B4Y *y) { if (!y) return; free(y->J); free(y->P); free(y->v); free(y->r); free(y->prev); free(y->last); free(y->W); free(y->tmp); free(y->n); free(y->mv); free(y->idx); free(y); }
int b4y_moved(const B4Y *y, int *idx, int max) { for (int q = 0; q < y->k && q < max; q++) idx[q] = y->idx[q]; return y->k; }
float b4y_explained(const B4Y *y, int i) { return i >= 0 && i < y->nS && y->v[i] > 1e-12f ? 1.f - y->r[i] / y->v[i] : 0.f; }
int b4y_changes(const B4Y *y) { return y->chg; }
const float *b4y_w(const B4Y *y) { return y->W; }
const float *b4y_j(const B4Y *y) { return y->J; }
// The model's step: the last act against the change of every sense since.
static void y_learn(B4Y *y, const float *obs) {
  const int nS = y->nS, nA = y->nA; const float *a = y->last; float *Pa = y->tmp, *K = y->tmp + nA; float aa = 0, den = y->s.lam;
  for (int o = 0; o < nA; o++) aa += a[o] * a[o];
  if (aa < 1e-8f) return; // nothing was done: nothing to learn how acts move from
  for (int o = 0; o < nA; o++) { float s = 0; for (int p = 0; p < nA; p++) s += y->P[o * nA + p] * a[p]; Pa[o] = s; den += a[o] * s; }
  for (int o = 0; o < nA; o++) K[o] = Pa[o] / den;
  for (int i = 0; i < nS; i++) { const float d = obs[i] - y->prev[i]; float *J = y->J + i * nA; float e = d; for (int o = 0; o < nA; o++) e -= J[o] * a[o];
    if (d == 0) continue; // a sense that did not change says nothing of how the acts move it (it is not there, or the body is held: a wall)
    const float rt = y->n[i] < (int)(1.f / y->s.rate) ? 1.f / (float)(y->n[i] + 1) : y->s.rate; // a plain mean at first, then a running one
    if (y->n[i] >= 4) { const float lim = y->s.jump * sqrtf(y->v[i]); if (d > lim || d < -lim) continue; /* a jump */ if (e > lim) e = lim; if (e < -lim) e = -lim; }
    for (int o = 0; o < nA; o++) J[o] += K[o] * e;
    y->v[i] += rt * (d * d - y->v[i]); y->r[i] += rt * (e * e - y->r[i]); y->n[i]++; }
  float tr = 0; for (int o = 0; o < nA; o++) for (int p = 0; p < nA; p++) y->P[o * nA + p] = (y->P[o * nA + p] - K[o] * Pa[p]) / y->s.lam;
  for (int o = 0; o < nA; o++) tr += y->P[o * nA + o]; if (tr > 100.f * (float)nA) for (int o = 0; o < nA * nA; o++) y->P[o] *= 100.f * (float)nA / tr; // (lam under 1) acts that do not vary: the model's doubt never grows beyond what it was born with
}
// W from the model: which senses are moved, and the turn that makes output q move the q-th of them.
static void y_turn(B4Y *y) {
  const int nS = y->nS, nA = y->nA; int k = 0;
  for (int i = 0; i < nS; i++) { const float ev = y->v[i] > 1e-12f ? 1.f - y->r[i] / y->v[i] : 0.f; if (y->mv[i]) { if (ev < y->s.out) { y->mv[i] = 0; y->chg++; } } else if (y->n[i] >= y->s.warm && ev > y->s.ev) { y->mv[i] = 1; y->chg++; } if (y->mv[i] && k < nA) y->idx[k++] = i; }
  y->k = k; float *W = y->W; memset(W, 0, sizeof(float) * (size_t)(nA * nA)); for (int o = 0; o < nA; o++) W[o * nA + o] = 1.f;
  if (k == 0) return;
  float *Jh = y->tmp + 2 * nA, *G = Jh + nA * nA, *Gi = G + nA * nA, *Pi = Gi + nA * nA; float sc = 0; // Jh: k x nA; G, Gi: k x k; Pi: nA x k
  for (int q = 0; q < k; q++) for (int o = 0; o < nA; o++) { const float j = y->J[y->idx[q] * nA + o]; Jh[q * nA + o] = j; sc += j * j; }
  sc = sqrtf(sc / (float)k); if (!(sc > 1e-9f)) return; for (int i = 0; i < k * nA; i++) Jh[i] /= sc; // the body's speed is left as it is
  for (int p = 0; p < k; p++) for (int q = 0; q < k; q++) { float s = p == q ? y->s.ridge : 0.f; for (int o = 0; o < nA; o++) s += Jh[p * nA + o] * Jh[q * nA + o]; G[p * k + q] = s; Gi[p * k + q] = p == q ? 1.f : 0.f; }
  for (int c = 0; c < k; c++) { int pv = c; for (int p = c + 1; p < k; p++) if (fabsf(G[p * k + c]) > fabsf(G[pv * k + c])) pv = p; if (fabsf(G[pv * k + c]) < 1e-9f) return; // Gauss-Jordan
    if (pv != c) for (int q = 0; q < k; q++) { float t = G[c * k + q]; G[c * k + q] = G[pv * k + q]; G[pv * k + q] = t; t = Gi[c * k + q]; Gi[c * k + q] = Gi[pv * k + q]; Gi[pv * k + q] = t; }
    const float d = 1.f / G[c * k + c]; for (int q = 0; q < k; q++) { G[c * k + q] *= d; Gi[c * k + q] *= d; }
    for (int p = 0; p < k; p++) if (p != c) { const float f = G[p * k + c]; if (f != 0) for (int q = 0; q < k; q++) { G[p * k + q] -= f * G[c * k + q]; Gi[p * k + q] -= f * Gi[c * k + q]; } } }
  for (int o = 0; o < nA; o++) for (int q = 0; q < k; q++) { float s = 0; for (int p = 0; p < k; p++) s += Jh[p * nA + o] * Gi[p * k + q]; Pi[o * k + q] = s; } // pinv = Jh' (Jh Jh')^-1
  for (int o = 0; o < nA; o++) for (int p = 0; p < nA; p++) { float s = o == p ? 1.f : 0.f; for (int q = 0; q < k; q++) s -= Pi[o * k + q] * Jh[q * nA + p]; if (p < k) s += Pi[o * k + p]; W[o * nA + p] = s; }
}
void b4y_map(B4Y *y, const float *obs, const float *u, float *a) { b4y_map_gated(y, obs, u, 1.f, a); }
void b4y_sent(B4Y *y, const float *a) { for (int o = 0; o < y->nA; o++) y->last[o] = a[o]; }
void b4y_map_gated(B4Y *y, const float *obs, const float *u, float g, float *a) {
  const int nS = y->nS, nA = y->nA; if (y->have) { y_learn(y, obs); y_turn(y); }
  float *out = y->tmp; // (y_learn's and y_turn's use of tmp is over)
  if (y->k == 0) for (int o = 0; o < nA; o++) out[o] = u[o]; // nothing is moved: the acts pass as they are, to the last bit
  else for (int o = 0; o < nA; o++) { float s = 0; for (int p = 0; p < nA; p++) s += y->W[o * nA + p] * u[p]; out[o] = s > 1.f ? 1.f : s < -1.f ? -1.f : s; }
  if (g < 1.f && y->k > 0) { if (g < 0) g = 0; for (int o = 0; o < nA; o++) out[o] = u[o] + g * (out[o] - u[o]); } // the gate: a part of the map's turn only; the model learns from what was sent
  for (int o = 0; o < nA; o++) { a[o] = out[o]; y->last[o] = out[o]; } memcpy(y->prev, obs, sizeof(float) * (size_t)nS); y->have = 1;
}
