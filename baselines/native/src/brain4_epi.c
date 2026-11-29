// libbrain4's episodic memory (brain4_epi.h). One thread a store; every sum has one fixed order, so the same seed and inputs give the same bits.
#include "brain4_epi.h"
#include "rng.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
struct B4E { B4ESet s; int ni, no, D, n, head, np, p0; long t; Rng r;
  float *key, *act, *ret, *rv, *cnt, *loc;           // the store: M moments (D numbers each), what was done, what it brought
  float *pk, *pa, *pr; int *pok;    // waiting: the last L moments (a ring from p0, np of them), what each has been brought so far, whether its act is known
  float *ctx, *mean, *var, *now, *w, *gpow; float gmean, gvar, conf, V, info[5]; int nSlot, slot[8], fired[8]; double nDrv, nMerge, nStore; };
B4ESet b4e_set_default(void) { B4ESet s = {4096, 64, 1.f, 0.5f, 0.95f, 0.f, 0.05f, 0.1f, 0.2f, 0.5f, 1.f, 0, 0.1f}; return s; }
int b4e_set_parse(B4ESet *s, const char *text) {
  if (!text) return 1;
  for (const char *p = text; *p;) { char k[16]; int n = 0; while (*p && *p != '=' && *p != ',' && n < 15) k[n++] = *p++; k[n] = 0; if (*p != '=') return 0; const double v = strtod(p + 1, (char **)&p); if (*p == ',') p++;
    if (!strcmp(k, "M")) s->M = (int)v; else if (!strcmp(k, "L")) s->L = (int)v; else if (!strcmp(k, "K")) s->K = (float)v; else if (!strcmp(k, "h")) s->h = (float)v; else if (!strcmp(k, "gamma")) s->gamma = (float)v;
    else if (!strcmp(k, "C")) s->C = (float)v; else if (!strcmp(k, "eps")) s->eps = (float)v; else if (!strcmp(k, "noise")) s->noise = (float)v; else if (!strcmp(k, "alpha")) s->alpha = (float)v; else if (!strcmp(k, "merge")) s->merge = (float)v; else if (!strcmp(k, "z")) s->z = (float)v; else if (!strcmp(k, "beta")) s->beta = (float)v; else if (!strcmp(k, "inform")) s->inform = (int)v; else return 0; }
  if (s->M < 1) s->M = 1; if (s->L < 1) s->L = 1; if (s->L > 4096) s->L = 4096; if (s->h < 1e-3f) s->h = 1e-3f; return 1;
}
B4E *b4e_new(int ni, int no, B4ESet s, uint32_t seed) {
  if (ni < 1 || no < 1 || no > 32) return NULL; B4E *e = calloc(1, sizeof *e); if (!e) return NULL; e->s = s; e->ni = ni; e->no = no; e->D = s.C > 0 ? 2 * ni : ni; e->r.s = rng_mix(seed, 0xE91u);
  const size_t M = (size_t)s.M, L = (size_t)s.L, D = (size_t)e->D, NO = (size_t)no;
  e->key = calloc(M * D, sizeof(float)); e->act = calloc(M * NO, sizeof(float)); e->ret = calloc(M, sizeof(float)); e->rv = calloc(M, sizeof(float)); e->cnt = calloc(M, sizeof(float)); e->loc = calloc(M, sizeof(float)); e->w = calloc(M, sizeof(float));
  e->pk = calloc(L * D, sizeof(float)); e->pa = calloc(L * NO, sizeof(float)); e->pr = calloc(L, sizeof(float)); e->pok = calloc(L, sizeof(int)); e->gpow = calloc(L + 1, sizeof(float));
  e->ctx = calloc((size_t)ni, sizeof(float)); e->mean = calloc(D, sizeof(float)); e->var = calloc(D, sizeof(float)); e->now = calloc(D, sizeof(float));
  e->gpow[0] = 1.f; for (size_t k = 1; k <= L; k++) e->gpow[k] = e->gpow[k - 1] * s.gamma; return e;
}
void b4e_free(B4E *e) { if (!e) return; free(e->key); free(e->act); free(e->ret); free(e->rv); free(e->cnt); free(e->loc); free(e->w); free(e->pk); free(e->pa); free(e->pr); free(e->pok); free(e->gpow); free(e->ctx); free(e->mean); free(e->var); free(e->now); free(e); }
// How like the stored moments are to x (w, one a moment; under a thousandth is 0).
static void likeness(B4E *e, const float *x) { const int D = e->D; const float lim = 14.f * e->s.h * e->s.h, k = -0.5f / (e->s.h * e->s.h);
  for (int i = 0; i < e->n; i++) { const float *q = e->key + (size_t)i * (size_t)D; float d = 0; for (int s = 0; s < D; s++) { const float u = x[s] - q[s]; d += u * u / (e->var[s] + 0.01f); } e->w[i] = d < lim ? expf(k * d) : 0.f; } }
// A moment that has waited its time goes into the store with what it was brought (R).
static void store(B4E *e, const float *x, const float *a, float R) { const int D = e->D, NO = e->no; { const float d = R - e->gmean; e->gmean += 0.02f * d; e->gvar += 0.02f * (d * (R - e->gmean) - e->gvar); }
  likeness(e, x); int best = -1; float bw = 0.8f, lw = 1.f, ls = e->gmean;
  for (int i = 0; i < e->n; i++) if (e->w[i] > 0) { lw += e->w[i]; ls += e->w[i] * e->loc[i]; e->loc[i] += e->s.beta * e->w[i] * (R - e->loc[i]); } // what moments like this one have lately brought, whatever was done in them
  for (int i = 0; i < e->n; i++) if (e->w[i] > bw) { const float *q = e->act + (size_t)i * (size_t)NO; int like = 1; for (int o = 0; o < NO; o++) if (fabsf(q[o] - a[o]) > e->s.merge) like = 0; if (like) { bw = e->w[i]; best = i; } }
  if (best >= 0) { const float d = R - e->ret[best]; e->cnt[best] += 1.f; e->ret[best] += e->s.alpha * d; { const float c = 1.f / e->cnt[best]; e->rv[best] += (c > 0.05f ? c : 0.05f) * (d * (R - e->ret[best]) - e->rv[best]); } /* its spread is learned slowly (a mean over its meetings, the last 20 or so), so that a few like outcomes in a row are not taken for sureness */ e->nMerge += 1; return; } // met again: what it brings, and how surely
  const int i = e->n < e->s.M ? e->n++ : e->head; if (e->n == e->s.M) e->head = (i + 1) % e->s.M;
  memcpy(e->key + (size_t)i * (size_t)D, x, sizeof(float) * (size_t)D); memcpy(e->act + (size_t)i * (size_t)NO, a, sizeof(float) * (size_t)NO); e->ret[i] = R; e->rv[i] = 0; e->cnt[i] = 1.f; e->loc[i] = ls / lw + e->s.beta * (R - ls / lw); e->nStore += 1; }
static void pop(B4E *e, float boot) { const int j = e->p0; if (e->pok[j]) store(e, e->pk + (size_t)j * (size_t)e->D, e->pa + (size_t)j * (size_t)e->no, e->pr[j] + boot); e->p0 = (j + 1) % e->s.L; e->np--; }
uint32_t b4e_recall(B4E *e, const float *obs, float reward, int done, double *val) {
  const int NI = e->ni, NO = e->no, D = e->D, L = e->s.L; const B4ESet *s = &e->s; uint32_t mask = 0;
  for (int k = 0; k < e->np; k++) { const int j = (e->p0 + e->np - 1 - k) % L; e->pr[j] += e->gpow[k] * reward; } // what the last act brought, booked to the moments waiting (the newest whole, the older ones fading)
  for (int q = 0; q < NI; q++) e->now[q] = obs[q];
  if (s->C > 0) for (int q = 0; q < NI; q++) { e->ctx[q] = s->C * e->ctx[q] + (1.f - s->C) * obs[q]; e->now[NI + q] = e->ctx[q]; }
  e->t++; { const float rate = e->t < 500 ? 1.f / (float)e->t : 0.002f; for (int q = 0; q < D; q++) { const float d = e->now[q] - e->mean[q]; e->mean[q] += rate * d; e->var[q] += rate * (d * (e->now[q] - e->mean[q]) - e->var[q]); } }
  if (done) { while (e->np > 0) pop(e, 0.f); e->conf = 0; e->V = 0; memset(e->info, 0, sizeof e->info); (void)rng_next(&e->r); return 0; } // an end: nothing comes after for the moments waiting
  likeness(e, e->now); float Sw = 0, Swr = 0; for (int i = 0; i < e->n; i++) { Sw += e->w[i]; Swr += e->w[i] * e->ret[i]; }
  e->V = Swr / (Sw + 1.f);
  float S = 0, Sn = 0, A[32] = {0}; for (int i = 0; i < e->n; i++) { const float g = e->w[i] * (e->ret[i] - e->loc[i] - s->z * sqrtf(e->rv[i] + e->gvar / e->cnt[i])); if (g > 0) { const float *q = e->act + (size_t)i * (size_t)NO; S += g; for (int o = 0; o < NO; o++) { A[o] += g * q[o]; Sn += g * fabsf(q[o]); } } }
  float An = 0; for (int o = 0; o < NO; o++) An += fabsf(A[o]); e->conf = S > 0 && Sn > 0 ? S / (S + s->eps) * (An / Sn) : 0.f; // the gain recalled, and how far the acts recalled agree
  for (int o = 0; o < 3; o++) e->info[o == 2 ? 3 : o] = o < NO && S > 0 ? e->conf * A[o] / S : 0.f; e->info[2] = e->V; e->info[4] = e->conf;
  const double u = rng_next(&e->r);
  if (!s->inform && s->K > 0 && u < (double)(s->K * e->conf)) { for (int o = 0; o < NO; o++) { double a = (double)(A[o] / S) + (double)s->noise * rng_gauss(&e->r); val[o] = a > 0.999 ? 0.999 : a < -0.999 ? -0.999 : a; mask |= 1u << o; } e->nDrv += 1; }
  if (e->np == L) { const float V = e->V; pop(e, e->gpow[L] * V); } // (store() writes over w: every use of this thought's likeness is above)
  { const int j = (e->p0 + e->np) % L; memcpy(e->pk + (size_t)j * (size_t)D, e->now, sizeof(float) * (size_t)D); e->pr[j] = 0; e->pok[j] = 0; e->np++; }
  return mask;
}
void b4e_wrote(B4E *e, const float *act) { if (e->np < 1) return; const int j = (e->p0 + e->np - 1) % e->s.L; if (e->pok[j]) return; if (!act) { e->np--; return; } memcpy(e->pa + (size_t)j * (size_t)e->no, act, sizeof(float) * (size_t)e->no); e->pok[j] = 1; }
void b4e_slots(B4E *e, const int *slots, int n) { e->nSlot = 0; for (int k = 0; k < n && e->nSlot < 8; k++) if (slots[k] >= 0 && slots[k] < e->ni) { e->slot[e->nSlot] = slots[k]; e->fired[e->nSlot++] = 0; } }
int b4e_tells(const B4E *e) { return e->s.inform && e->nSlot > 0; }
void b4e_tell(B4E *e, const float *obs, float *out) { memcpy(out, obs, sizeof(float) * (size_t)e->ni); int q = 0;
  for (int k = 0; k < e->nSlot; k++) { if (obs[e->slot[k]] != 0) e->fired[k] = 1; if (!e->fired[k] && q < 5) out[e->slot[k]] = e->info[q++]; } }
double b4e_stat(const B4E *e, int which) { return which == 0 ? (double)e->t : which == 1 ? e->nDrv : which == 2 ? e->nStore : which == 3 ? e->nMerge : which == 4 ? (double)e->conf : which == 5 ? (double)e->V : 0; }
