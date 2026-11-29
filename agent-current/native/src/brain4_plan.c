// libbrain4's planner (brain4_plan.h; native/findings/brain_v4_plan.md).
// A small tape of matrix operations (rows: a batch; columns: a layer) gives the gradients; losses put their gradients straight onto the
// heads' outputs. One thread, fixed order everywhere; exp, tanh and the logistic are the kernel's own (brain4_kern.h), so nothing here
// leans on a maths library but sqrtf.
#include "brain4_plan.h"
#include <math.h>
#include <stddef.h>
#include "brain4_kern.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct T { int r, c; float *v, *g; } T;
typedef struct Par { T t; float *m, *s; int grp; } Par; // a block of weights: rows are what feeds it, columns what it feeds
enum { OP_LIN, OP_TANH, OP_SIG, OP_CAT, OP_COLS, OP_AFF, OP_SAMPLE, OP_MASK, OP_GRU };
typedef struct Op { int op, i0; T *a, *b, *o; Par *W, *Bi, *W2, *B2; float *aux; float k0, k1; } Op;
typedef struct Tape { float *pool; size_t cap, top; T *nodes; int nN, capN; Op *ops; int nO, capO, rec; double fl; } Tape; // fl: the multiply-adds done so far through its weights (a recorded pass counts three times: forward, backward, and the step)
enum { G_WM, G_ACT, G_CRIT, G_N };
enum { W_GX, W_GB, W_GH, W_GBN, W_P1, W_BP1, W_P2, W_BP2, W_Q1, W_BQ1, W_Q2, W_BQ2, W_D1, W_BD1, W_D2, W_BD2, W_A1, W_BA1, W_A2, W_BA2, W_C1, W_BC1, W_C2, W_BC2, W_R1, W_BR1, W_R2, W_BR2, W_N };
struct B4P {
  B4PSet s; Par w[W_N]; float *sc1, *sbc1, *sc2, *sbc2; // the slow critic
  Tape tp; uint32_t rng; long steps, trains, adamT[G_N]; int first, frozen;
  float *h, *z, *lastA, *act;
  int cnt, pos; float *bX, *bA, *bR, *bD, *bF, *bH, *bZ; // what it remembers: a ring
  float *SH, *SZ, *SW; int *rowAt;                       // the last batch's states (imagination starts from them)
  float retS, stat[8];
  int thinkN; float thinkM; double thinks, searches; // b4p_think
};

// ---- small things ----
static float p_log(float x) { union { float f; uint32_t u; } v; v.f = x; int e = (int)((v.u >> 23) & 255u) - 127; v.u = (v.u & 0x7fffffu) | 0x3f800000u; float m = v.f; if (m > 1.41421356f) { m *= 0.5f; e++; }
  const float q = (m - 1.f) / (m + 1.f), q2 = q * q; return 2.f * q * (1.f + q2 * (0.33333334f + q2 * (0.2f + q2 * (0.14285715f + q2 * 0.11111111f)))) + (float)e * 0.69314718f; }
static float symlog(float x) { return x < 0 ? -p_log(1.f - x) : p_log(1.f + x); }
static float symexp(float y) { return y < 0 ? -(b4_exp(-y) - 1.f) : b4_exp(y) - 1.f; }
static uint32_t p_u32(uint32_t *s) { uint32_t t = (*s += 0x6d2b79f5u); t = (t ^ (t >> 15)) * (t | 1u); t ^= t + (t ^ (t >> 7)) * (t | 61u); return t ^ (t >> 14); }
static float p_uni(uint32_t *s) { return (float)(p_u32(s) >> 8) * (1.f / 16777216.f); }
static float p_gauss(uint32_t *s) { const uint32_t a = p_u32(s), b = p_u32(s); const int q = (int)(a & 0xffff) + (int)(a >> 16) + (int)(b & 0xffff) + (int)(b >> 16); return (float)(q - 131070) * 2.6429e-5f; }
static float *fz(size_t n) { float *p = calloc(n ? n : 1, sizeof(float)); if (!p) abort(); return p; }

// ---- the tape ----
static void tp_reset(Tape *t, int rec) { t->top = 0; t->nN = 0; t->nO = 0; t->rec = rec; }
static T *tn(Tape *t, int r, int c) {
  const size_t n = (size_t)r * (size_t)c; if (t->nN >= t->capN || t->top + 2 * n > t->cap) { fprintf(stderr, "b4p: tape full (%zu of %zu floats, %d nodes)\n", t->top + 2 * n, t->cap, t->nN); abort(); }
  T *x = &t->nodes[t->nN++]; x->r = r; x->c = c; x->v = t->pool + t->top; t->top += n; x->g = t->pool + t->top; t->top += n; memset(x->g, 0, n * sizeof(float)); return x;
}
static float *taux(Tape *t, size_t n) { if (t->top + n > t->cap) { fprintf(stderr, "b4p: tape full\n"); abort(); } float *p = t->pool + t->top; t->top += n; return p; }
static Op *top(Tape *t, int op, T *a, T *b, T *o) { static _Thread_local Op scratch; /* (written, never read, when not recording; per thread: reads run lives in threads, bug log pass 21) */ if (!t->rec) return &scratch; if (t->nO >= t->capO) { fprintf(stderr, "b4p: too many ops\n"); abort(); } Op *q = &t->ops[t->nO++]; memset(q, 0, sizeof *q); q->op = op; q->a = a; q->b = b; q->o = o; return q; }
static T *tconst(Tape *t, int r, int c, const float *v) { T *x = tn(t, r, c); if (v) memcpy(x->v, v, (size_t)r * (size_t)c * sizeof(float)); else memset(x->v, 0, (size_t)r * (size_t)c * sizeof(float)); return x; }
static void axpy(float *restrict y, const float *restrict x, float a, int n) { for (int i = 0; i < n; i++) y[i] += a * x[i]; }

static T *lin(Tape *t, Par *W, Par *Bi, T *a) {
  const int n = W->t.r, m = W->t.c; T *o = tn(t, a->r, m); t->fl += (double)a->r * n * m * (t->rec ? 3 : 1);
  for (int i = 0; i < a->r; i++) { float *y = o->v + i * m; const float *x = a->v + i * n; memcpy(y, Bi->t.v, (size_t)m * sizeof(float)); for (int k = 0; k < n; k++) if (x[k] != 0) axpy(y, W->t.v + k * m, x[k], m); }
  Op *q = top(t, OP_LIN, a, NULL, o); q->W = W; q->Bi = Bi; return o;
}
static T *tanh_(Tape *t, T *a) { T *o = tn(t, a->r, a->c); const int n = a->r * a->c; for (int i = 0; i < n; i++) o->v[i] = b4_tanh(a->v[i]); top(t, OP_TANH, a, NULL, o); return o; }
static T *sig_(Tape *t, T *a) { T *o = tn(t, a->r, a->c); const int n = a->r * a->c; for (int i = 0; i < n; i++) o->v[i] = b4_sig(a->v[i]); top(t, OP_SIG, a, NULL, o); return o; }
static T *cat(Tape *t, T *a, T *b) { T *o = tn(t, a->r, a->c + b->c); for (int i = 0; i < a->r; i++) { memcpy(o->v + i * o->c, a->v + i * a->c, (size_t)a->c * sizeof(float)); memcpy(o->v + i * o->c + a->c, b->v + i * b->c, (size_t)b->c * sizeof(float)); } top(t, OP_CAT, a, b, o); return o; }
static T *cols(Tape *t, T *a, int i0, int c) { T *o = tn(t, a->r, c); for (int i = 0; i < a->r; i++) memcpy(o->v + i * c, a->v + i * a->c + i0, (size_t)c * sizeof(float)); Op *q = top(t, OP_COLS, a, NULL, o); q->i0 = i0; return o; }
static T *aff(Tape *t, T *a, float k0, float k1) { T *o = tn(t, a->r, a->c); const int n = a->r * a->c; for (int i = 0; i < n; i++) o->v[i] = k0 + k1 * a->v[i]; Op *q = top(t, OP_AFF, a, NULL, o); q->k0 = k0; q->k1 = k1; return o; }
static T *sample(Tape *t, T *mu, T *sd, uint32_t *rng) { T *o = tn(t, mu->r, mu->c); const int n = mu->r * mu->c; float *e = taux(t, (size_t)n); for (int i = 0; i < n; i++) { e[i] = rng ? p_gauss(rng) : 0.f; o->v[i] = mu->v[i] + sd->v[i] * e[i]; } Op *q = top(t, OP_SAMPLE, mu, sd, o); q->aux = e; return o; }
static T *mask(Tape *t, T *a, const float *rowK) { T *o = tn(t, a->r, a->c); float *e = taux(t, (size_t)a->r); for (int i = 0; i < a->r; i++) { e[i] = rowK[i]; for (int j = 0; j < a->c; j++) o->v[i * a->c + j] = a->v[i * a->c + j] * e[i]; } Op *q = top(t, OP_MASK, a, NULL, o); q->aux = e; return o; }
static T *gru(Tape *t, Par *W, Par *Bi, Par *W2, Par *B2, T *x, T *h) {
  const int H = h->c, H3 = 3 * H, nx = x->c, R = x->r; T *o = tn(t, R, H); t->fl += (double)R * (nx + H) * H3 * (t->rec ? 3 : 1); float *aux = taux(t, (size_t)R * 4 * (size_t)H); float gx[3 * 512], gh[3 * 512];
  for (int i = 0; i < R; i++) { const float *xi = x->v + i * nx, *hi = h->v + i * H; float *r = aux + (size_t)i * 4 * H, *z = r + H, *nn = z + H, *ghn = nn + H, *ho = o->v + i * H;
    memcpy(gx, Bi->t.v, (size_t)H3 * sizeof(float)); for (int k = 0; k < nx; k++) if (xi[k] != 0) axpy(gx, W->t.v + k * H3, xi[k], H3);
    memset(gh, 0, (size_t)H3 * sizeof(float)); for (int k = 0; k < H; k++) if (hi[k] != 0) axpy(gh, W2->t.v + k * H3, hi[k], H3);
    for (int j = 0; j < H; j++) { r[j] = b4_sig(gx[j] + gh[j]); z[j] = b4_sig(gx[H + j] + gh[H + j]); ghn[j] = gh[2 * H + j] + B2->t.v[j]; nn[j] = b4_tanh(gx[2 * H + j] + r[j] * ghn[j]); ho[j] = nn[j] + z[j] * (hi[j] - nn[j]); } }
  Op *q = top(t, OP_GRU, x, h, o); q->W = W; q->Bi = Bi; q->W2 = W2; q->B2 = B2; q->aux = aux; return o;
}
static void backward(Tape *t) {
  for (int e = t->nO - 1; e >= 0; e--) { Op *q = &t->ops[e]; T *a = q->a, *b = q->b, *o = q->o; const int n = o->r * o->c;
    switch (q->op) {
    case OP_LIN: { const int ni = q->W->t.r, m = q->W->t.c; for (int i = 0; i < o->r; i++) { const float *gy = o->g + i * m, *x = a->v + i * ni; float *gxa = a->g + i * ni; axpy(q->Bi->t.g, gy, 1.f, m);
        for (int k = 0; k < ni; k++) { if (x[k] != 0) axpy(q->W->t.g + k * m, gy, x[k], m); gxa[k] += b4_dot(gy, q->W->t.v + k * m, m); } } break; }
    case OP_TANH: for (int i = 0; i < n; i++) a->g[i] += o->g[i] * (1.f - o->v[i] * o->v[i]); break;
    case OP_SIG: for (int i = 0; i < n; i++) a->g[i] += o->g[i] * o->v[i] * (1.f - o->v[i]); break;
    case OP_CAT: for (int i = 0; i < o->r; i++) { axpy(a->g + i * a->c, o->g + i * o->c, 1.f, a->c); axpy(b->g + i * b->c, o->g + i * o->c + a->c, 1.f, b->c); } break;
    case OP_COLS: for (int i = 0; i < o->r; i++) axpy(a->g + i * a->c + q->i0, o->g + i * o->c, 1.f, o->c); break;
    case OP_AFF: for (int i = 0; i < n; i++) a->g[i] += q->k1 * o->g[i]; break;
    case OP_SAMPLE: for (int i = 0; i < n; i++) { a->g[i] += o->g[i]; b->g[i] += o->g[i] * q->aux[i]; } break;
    case OP_MASK: for (int i = 0; i < o->r; i++) axpy(a->g + i * a->c, o->g + i * o->c, q->aux[i], o->c); break;
    case OP_GRU: { const int H = b->c, H3 = 3 * H, nx = a->c; float dgx[3 * 512], dgh[3 * 512];
      for (int i = 0; i < o->r; i++) { const float *xi = a->v + i * nx, *hi = b->v + i * H, *r = q->aux + (size_t)i * 4 * H, *z = r + H, *nn = z + H, *ghn = nn + H, *go = o->g + i * H; float *gxi = a->g + i * nx, *ghi = b->g + i * H;
        for (int j = 0; j < H; j++) { const float dn = go[j] * (1.f - z[j]), dz = go[j] * (hi[j] - nn[j]), dan = dn * (1.f - nn[j] * nn[j]), dr = dan * ghn[j], daz = dz * z[j] * (1.f - z[j]), dar = dr * r[j] * (1.f - r[j]);
          ghi[j] += go[j] * z[j]; dgx[j] = dar; dgx[H + j] = daz; dgx[2 * H + j] = dan; dgh[j] = dar; dgh[H + j] = daz; dgh[2 * H + j] = dan * r[j]; }
        axpy(q->Bi->t.g, dgx, 1.f, H3); axpy(q->B2->t.g, dgh + 2 * H, 1.f, H);
        for (int k = 0; k < nx; k++) { if (xi[k] != 0) axpy(q->W->t.g + k * H3, dgx, xi[k], H3); gxi[k] += b4_dot(dgx, q->W->t.v + k * H3, H3); }
        for (int k = 0; k < H; k++) { if (hi[k] != 0) axpy(q->W2->t.g + k * H3, dgh, hi[k], H3); ghi[k] += b4_dot(dgh, q->W2->t.v + k * H3, H3); } } break; }
    default: break; } }
}

// ---- the learner ----
static void par_init(Par *p, int r, int c, int grp, float scale, uint32_t *rng) { const size_t n = (size_t)r * (size_t)c; p->t.r = r; p->t.c = c; p->t.v = fz(n); p->t.g = fz(n); p->m = fz(n); p->s = fz(n); p->grp = grp; for (size_t i = 0; i < n; i++) p->t.v[i] = scale * p_gauss(rng); }
B4PSet b4p_set_for(int ni, int na) { B4PSet s = {ni, na, 64, 8, 64, 8, 16, 8, 2, 1024, 1, 1, 0.002f, 0.001f, 0.002f, 0.95f, 0.9f, 0.003f, 0.1f, 1.0f, 0.5f, 0.1f, 1.0f, 0.5f, 0.02f, 100.f, 0.f, 1.f, 0.5f, 64, 0}; return s; }
int b4p_set_parse(B4PSet *s, const char *text) {
  static const struct { const char *k; int isF; size_t off; } tab[] = {
#define KI(n) {#n, 0, offsetof(B4PSet, n)}
#define KF(n) {#n, 1, offsetof(B4PSet, n)}
    KI(H), KI(Z), KI(M), KI(B), KI(L), KI(hor), KI(every), KI(buf), KI(K), KI(depth), KF(lr), KF(lrA), KF(lrC), KF(gamma), KF(lam), KF(ent), KF(smin), KF(smax), KF(klD), KF(klR), KF(freeb), KF(recent), KF(slow), KF(clip), KF(tK), KF(tW), KF(sW), KI(start), KI(rh)};
  if (!text) return 1;
  char buf[1024]; snprintf(buf, sizeof buf, "%s", text);
  char *sv_ = NULL; /* strtok_r: the parse may run in a life's thread (self-v2's B24, a per-life strtok race) */ for (char *p = strtok_r(buf, ", ", &sv_); p; p = strtok_r(NULL, ", ", &sv_)) { char *eq = strchr(p, '='); if (!eq) return 0; *eq = 0; int found = 0;
    for (size_t i = 0; i < sizeof tab / sizeof tab[0]; i++) if (!strcmp(tab[i].k, p)) { if (tab[i].isF) *(float *)((char *)s + tab[i].off) = (float)atof(eq + 1); else *(int *)((char *)s + tab[i].off) = atoi(eq + 1); found = 1; }
    if (!found) return 0; }
  return 1;
}
B4P *b4p_new(B4PSet s, uint32_t seed) {
  if (s.H > 512 || s.H < 1 || s.ni < 1 || s.na < 1 || s.L < 2 || s.B < 1) { fprintf(stderr, "b4p_new: sizes out of range\n"); abort(); }
  if (s.buf < 2 * s.L) s.buf = 2 * s.L;
  if (s.start < s.L) s.start = s.L;
  B4P *p = calloc(1, sizeof *p); if (!p) abort(); p->s = s; p->rng = seed * 2654435761u + 12345u; uint32_t *r = &p->rng;
  const int H = s.H, Z = s.Z, M = s.M, S = H + Z, NI = s.ni, NA = s.na; Par *w = p->w;
#define INI(i, rr, cc, g, sc) par_init(&w[i], rr, cc, g, sc, r)
  INI(W_GX, Z + NA, 3 * H, G_WM, 1.f / sqrtf((float)(Z + NA))); INI(W_GB, 1, 3 * H, G_WM, 0); INI(W_GH, H, 3 * H, G_WM, 1.f / sqrtf((float)H)); INI(W_GBN, 1, H, G_WM, 0);
  INI(W_P1, H, M, G_WM, 1.f / sqrtf((float)H)); INI(W_BP1, 1, M, G_WM, 0); INI(W_P2, M, 2 * Z, G_WM, 0.3f / sqrtf((float)M)); INI(W_BP2, 1, 2 * Z, G_WM, 0);
  INI(W_Q1, H + NI, M, G_WM, 1.f / sqrtf((float)(H + NI))); INI(W_BQ1, 1, M, G_WM, 0); INI(W_Q2, M, 2 * Z, G_WM, 0.3f / sqrtf((float)M)); INI(W_BQ2, 1, 2 * Z, G_WM, 0);
  INI(W_D1, S, M, G_WM, 1.f / sqrtf((float)S)); INI(W_BD1, 1, M, G_WM, 0); INI(W_D2, M, NI + 2, G_WM, 0); INI(W_BD2, 1, NI + 2, G_WM, 0);
  INI(W_A1, S, M, G_ACT, 1.f / sqrtf((float)S)); INI(W_BA1, 1, M, G_ACT, 0); INI(W_A2, M, 2 * NA, G_ACT, 0); INI(W_BA2, 1, 2 * NA, G_ACT, 0);
  INI(W_R1, s.rh == 2 ? S + NA : H, M, G_WM, 1.f / sqrtf((float)(s.rh == 2 ? S + NA : H))); INI(W_BR1, 1, M, G_WM, 0); INI(W_R2, M, 1, G_WM, 0); INI(W_BR2, 1, 1, G_WM, 0);
  INI(W_C1, S, M, G_CRIT, 1.f / sqrtf((float)S)); INI(W_BC1, 1, M, G_CRIT, 0); INI(W_C2, M, 1, G_CRIT, 0); INI(W_BC2, 1, 1, G_CRIT, 0);
#undef INI
  w[W_BD2].t.v[NI + 1] = 3.f; // it expects to go on
  p->sc1 = fz((size_t)S * M); memcpy(p->sc1, w[W_C1].t.v, sizeof(float) * (size_t)S * M); p->sbc1 = fz((size_t)M); p->sc2 = fz((size_t)M); p->sbc2 = fz(1);
  const size_t rows = (size_t)s.B * s.L * (size_t)(s.hor + 2), wide = (size_t)(S + 4 * M + 8 * NA + NI + 16);
  size_t cap = 6 * rows * wide + (size_t)s.B * s.L * 40 * (size_t)(8 * H + 6 * M + 6 * Z + 2 * NI + 2 * NA + 16) + (size_t)(s.K > 1 ? s.K : 1) * (size_t)(s.depth + 2) * 40 * wide + 200000;
  if (s.tK > 1) cap += (size_t)s.B * s.L * (size_t)s.tK * 12 * (size_t)(8 * H + 6 * M + 16);
  p->tp.cap = cap; p->tp.pool = fz(cap); p->tp.capN = 64 * (s.L + s.hor + s.depth + 8); p->tp.nodes = calloc((size_t)p->tp.capN, sizeof(T)); p->tp.capO = p->tp.capN; p->tp.ops = calloc((size_t)p->tp.capO, sizeof(Op)); if (!p->tp.nodes || !p->tp.ops) abort();
  p->h = fz((size_t)H); p->z = fz((size_t)Z); p->lastA = fz((size_t)NA); p->act = fz((size_t)NA); p->first = 1;
  p->bX = fz((size_t)s.buf * NI); p->bA = fz((size_t)s.buf * NA); p->bR = fz((size_t)s.buf); p->bD = fz((size_t)s.buf); p->bF = fz((size_t)s.buf); p->bH = fz((size_t)s.buf * H); p->bZ = fz((size_t)s.buf * Z);
  p->SH = fz((size_t)s.B * s.L * H); p->SZ = fz((size_t)s.B * s.L * Z); p->SW = fz((size_t)s.B * s.L); p->rowAt = calloc((size_t)s.B, sizeof(int)); p->retS = 1.f;
  return p;
}
B4P *b4p_create(int obs_dim, int act_dim, const char *settings, uint32_t seed) { B4PSet s = b4p_set_for(obs_dim, act_dim); if (!b4p_set_parse(&s, settings)) return NULL; return b4p_new(s, seed); }
void b4p_free(B4P *p) { if (!p) return; for (int i = 0; i < W_N; i++) { free(p->w[i].t.v); free(p->w[i].t.g); free(p->w[i].m); free(p->w[i].s); }
  free(p->sc1); free(p->sbc1); free(p->sc2); free(p->sbc2); free(p->tp.pool); free(p->tp.nodes); free(p->tp.ops); free(p->h); free(p->z); free(p->lastA); free(p->act);
  free(p->bX); free(p->bA); free(p->bR); free(p->bD); free(p->bF); free(p->bH); free(p->bZ); free(p->SH); free(p->SZ); free(p->SW); free(p->rowAt); free(p); }
void b4p_freeze(B4P *p, int on) { p->frozen = on; }
void b4p_new_problem(B4P *p) { p->cnt = 0; p->pos = 0; p->first = 1; memset(p->h, 0, sizeof(float) * (size_t)p->s.H); memset(p->z, 0, sizeof(float) * (size_t)p->s.Z); memset(p->lastA, 0, sizeof(float) * (size_t)p->s.na); }
float b4p_stat(const B4P *p, int which) { return which == 4 ? (float)p->trains : p->stat[which & 7]; }

// The model's parts. Each returns nodes on the tape (recorded or not).
static T *m_h(B4P *p, T *z, T *a, T *h) { Tape *t = &p->tp; return gru(t, &p->w[W_GX], &p->w[W_GB], &p->w[W_GH], &p->w[W_GBN], cat(t, z, a), h); }
static void m_dist(B4P *p, int w1, T *in, T **mu, T **sd) { Tape *t = &p->tp; const int Z = p->s.Z; T *q = lin(t, &p->w[w1 + 2], &p->w[w1 + 3], tanh_(t, lin(t, &p->w[w1], &p->w[w1 + 1], in))); *mu = cols(t, q, 0, Z); *sd = aff(t, sig_(t, cols(t, q, Z, Z)), 0.1f, 0.9f); }
static T *m_head(B4P *p, T *s) { Tape *t = &p->tp; return lin(t, &p->w[W_D2], &p->w[W_BD2], tanh_(t, lin(t, &p->w[W_D1], &p->w[W_BD1], s))); }
static void m_actor(B4P *p, T *s, T **mu, T **sd) { Tape *t = &p->tp; const int NA = p->s.na; T *q = lin(t, &p->w[W_A2], &p->w[W_BA2], tanh_(t, lin(t, &p->w[W_A1], &p->w[W_BA1], s))); *mu = tanh_(t, cols(t, q, 0, NA)); *sd = aff(t, sig_(t, aff(t, cols(t, q, NA, NA), 1.f, 1.f)), p->s.smin, p->s.smax - p->s.smin); }
static T *m_rew(B4P *p, T *h) { Tape *t = &p->tp; return lin(t, &p->w[W_R2], &p->w[W_BR2], tanh_(t, lin(t, &p->w[W_R1], &p->w[W_BR1], h))); }
static T *m_critic(B4P *p, T *s) { Tape *t = &p->tp; return lin(t, &p->w[W_C2], &p->w[W_BC2], tanh_(t, lin(t, &p->w[W_C1], &p->w[W_BC1], s))); }
static void slow_critic(const B4P *p, const float *s, int rows, float *out) { const int S = p->s.H + p->s.Z, M = p->s.M; float hid[1024];
  for (int i = 0; i < rows; i++) { const float *x = s + (size_t)i * S; memcpy(hid, p->sbc1, sizeof(float) * (size_t)M); for (int k = 0; k < S; k++) if (x[k] != 0) axpy(hid, p->sc1 + (size_t)k * M, x[k], M); float acc = p->sbc2[0]; for (int j = 0; j < M; j++) acc += b4_tanh(hid[j]) * p->sc2[j]; out[i] = acc; } }

static void adam(B4P *p, int grp, float lr) {
  float nn[8] = {0}; for (int i = 0; i < W_N; i++) if (p->w[i].grp == grp) { const int n = p->w[i].t.r * p->w[i].t.c; nn[i & 7] += b4_dot(p->w[i].t.g, p->w[i].t.g, n); }
  const float norm = sqrtf(((nn[0] + nn[4]) + (nn[2] + nn[6])) + ((nn[1] + nn[5]) + (nn[3] + nn[7]))), k = norm > p->s.clip ? p->s.clip / norm : 1.f;
  const long tt = ++p->adamT[grp]; float b1 = 1.f, b2 = 1.f; if (tt < 2000) { b1 = 1.f - b4_exp((float)tt * -0.105360516f); b2 = 1.f - b4_exp((float)tt * -0.0010005003f); }
  for (int i = 0; i < W_N; i++) if (p->w[i].grp == grp) { Par *w = &p->w[i]; const int n = w->t.r * w->t.c;
    for (int e = 0; e < n; e++) { const float g = w->t.g[e] * k; w->m[e] = 0.9f * w->m[e] + 0.1f * g; w->s[e] = 0.999f * w->s[e] + 0.001f * g * g; w->t.v[e] -= lr * (w->m[e] / b1) / (sqrtf(w->s[e] / b2) + 1e-8f); w->t.g[e] = 0; } }
}
static int ring_at(const B4P *p, int age) { int e = p->pos - 1 - age; while (e < 0) e += p->s.buf; return e; } // age 0: the newest step

// The model's loss over a batch of remembered stretches, gradients onto the tape; the states it passed through are kept for imagination.
static double wm_pass(B4P *p, uint32_t *rng) {
  const B4PSet *s = &p->s; const int B = s->B, L = s->L, H = s->H, Z = s->Z, NI = s->ni, NA = s->na; Tape *t = &p->tp; tp_reset(t, 1);
  const float inv = 1.f / (float)(B * L); double loss = 0, klSum = 0, rewErr = 0; float mk[4096];
  T *h = tn(t, B, H), *z = tn(t, B, Z);
  for (int b = 0; b < B; b++) { const int e = ring_at(p, p->rowAt[b] + L - 1); memcpy(h->v + b * H, p->bH + (size_t)e * H, sizeof(float) * (size_t)H); memcpy(z->v + b * Z, p->bZ + (size_t)e * Z, sizeof(float) * (size_t)Z); }
  for (int q = 0; q < L; q++) { T *x = tn(t, B, NI), *a = tn(t, B, NA); int anyF = 0;
    for (int b = 0; b < B; b++) { const int e = ring_at(p, p->rowAt[b] + L - 1 - q); memcpy(x->v + b * NI, p->bX + (size_t)e * NI, sizeof(float) * (size_t)NI); memcpy(a->v + b * NA, p->bA + (size_t)e * NA, sizeof(float) * (size_t)NA); mk[b] = 1.f - p->bF[e]; if (q > 0 && p->bF[e] != 0) anyF = 1; }
    if (anyF) { h = mask(t, h, mk); z = mask(t, z, mk); }
    T *rin = s->rh == 2 ? cat(t, cat(t, h, z), a) : NULL; h = m_h(p, z, a, h); T *pm, *ps, *qm, *qs; m_dist(p, W_P1, h, &pm, &ps); m_dist(p, W_Q1, cat(t, h, x), &qm, &qs); z = sample(t, qm, qs, rng);
    T *st = cat(t, h, z), *o = m_head(p, st), *ro = s->rh ? m_rew(p, rin ? rin : h) : NULL;
    for (int b = 0; b < B; b++) { const int e = ring_at(p, p->rowAt[b] + L - 1 - q); float *ov = o->v + b * (NI + 2), *og = o->g + b * (NI + 2);
      for (int j = 0; j < NI; j++) { const float d = ov[j] - x->v[b * NI + j]; og[j] = d * inv; loss += 0.5 * (double)(d * d); }
      { const float d = (ro ? ro->v[b] : ov[NI]) - symlog(p->bR[e]); if (ro) ro->g[b] = d * mk[b] * inv; else og[NI] = d * mk[b] * inv; loss += 0.5 * (double)(d * d * mk[b]); rewErr += 0.5 * (double)(d * d * mk[b]); }
      { const float pc = b4_sig(ov[NI + 1]), c = 1.f - p->bD[e]; og[NI + 1] = (pc - c) * inv; loss -= (double)(c > 0.5f ? p_log(pc + 1e-6f) : p_log(1.f - pc + 1e-6f)); }
      float kl = 0; for (int j = 0; j < Z; j++) { const float mq = qm->v[b * Z + j], sq = qs->v[b * Z + j], mp = pm->v[b * Z + j], sp = ps->v[b * Z + j], d = mq - mp; kl += p_log(sp / sq) + (sq * sq + d * d) / (2.f * sp * sp) - 0.5f; }
      klSum += (double)kl;
      if (kl > s->freeb) { loss += (double)(0.5f * (s->klD + s->klR) * kl);
        for (int j = 0; j < Z; j++) { const float mq = qm->v[b * Z + j], sq = qs->v[b * Z + j], mp = pm->v[b * Z + j], sp = ps->v[b * Z + j], d = mq - mp, ip = 1.f / (sp * sp);
          qm->g[b * Z + j] += s->klR * inv * d * ip; qs->g[b * Z + j] += s->klR * inv * (sq * ip - 1.f / sq); pm->g[b * Z + j] -= s->klD * inv * d * ip; ps->g[b * Z + j] += s->klD * inv * (1.f / sp - (sq * sq + d * d) * ip / sp); } }
      else loss += (double)(0.5f * (s->klD + s->klR) * s->freeb);
      memcpy(p->SH + ((size_t)q * B + b) * H, h->v + b * H, sizeof(float) * (size_t)H); memcpy(p->SZ + ((size_t)q * B + b) * Z, z->v + b * Z, sizeof(float) * (size_t)Z); p->SW[q * B + b] = 1.f - p->bD[e]; } }
  p->stat[1] = (float)(klSum * (double)inv); p->stat[5] = (float)(rewErr * (double)inv);
  return loss * (double)inv;
}
static int cmpf(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return x < y ? -1 : x > y; }

// One imagined step for n rows held in h and z (plain arrays): the act a is taken, the model's prior gives what follows. r, c: what it
// expects the act to bring and the chance it goes on (may be NULL). The tape is used as scratch and not recorded.
static void imag_step(B4P *p, float *h, float *z, const float *a, int n, float *r, float *c, uint32_t *rng) {
  const int H = p->s.H, Z = p->s.Z, NI = p->s.ni, NA = p->s.na; Tape *t = &p->tp; tp_reset(t, 0);
  T *z0 = tconst(t, n, Z, z), *a0 = tconst(t, n, NA, a), *h0 = tconst(t, n, H, h); T *hn = m_h(p, z0, a0, h0); T *pm, *ps; m_dist(p, W_P1, hn, &pm, &ps); T *zn = sample(t, pm, ps, rng); T *o = m_head(p, cat(t, hn, zn)), *ro = p->s.rh ? m_rew(p, p->s.rh == 2 ? cat(t, cat(t, h0, z0), a0) : hn) : NULL;
  memcpy(h, hn->v, sizeof(float) * (size_t)n * H); memcpy(z, zn->v, sizeof(float) * (size_t)n * Z);
  for (int i = 0; i < n; i++) { if (r) r[i] = symexp(ro ? ro->v[i] : o->v[i * (NI + 2) + NI]); if (c) c[i] = b4_sig(o->v[i * (NI + 2) + NI + 1]); }
}
// The actor's means and spreads, and the critic's value (as it is, not symlog), for n states (rows of [h | z] built from h and z).
static void eval_states(B4P *p, const float *h, const float *z, int n, float *mu, float *sd, float *v) {
  const int H = p->s.H, Z = p->s.Z, NA = p->s.na; Tape *t = &p->tp; tp_reset(t, 0); T *s = cat(t, tconst(t, n, H, h), tconst(t, n, Z, z));
  if (mu) { T *m, *d; m_actor(p, s, &m, &d); memcpy(mu, m->v, sizeof(float) * (size_t)n * NA); memcpy(sd, d->v, sizeof(float) * (size_t)n * NA); }
  if (v) { T *c = m_critic(p, s); for (int i = 0; i < n; i++) v[i] = symexp(c->v[i]); }
}
static float clip1(float x) { return x < -1.f ? -1.f : x > 1.f ? 1.f : x; }

// Search (approach 2): from n states, K candidate first acts each (candidate 0: the actor's own draw u0; the others drawn sW wide round
// its mean, clipped), each followed depth steps in the model by the actor's means, the value at the leaf. best[i]: the best act's
// place; cand: every candidate (n x K x NA); score: its worth (n x K).
static void search(B4P *p, const float *h, const float *z, const float *mu, const float *u0, int n, int K, int depth, float *cand, float *score, int *best, uint32_t *rng) {
  const int H = p->s.H, Z = p->s.Z, NA = p->s.na, R = n * K; const float g = p->s.gamma;
  float *hh = fz((size_t)R * H), *zz = fz((size_t)R * Z), *r = fz((size_t)R), *c = fz((size_t)R), *disc = fz((size_t)R), *m2 = fz((size_t)R * NA), *s2 = fz((size_t)R * NA), *v = fz((size_t)R);
  for (int i = 0; i < n; i++) for (int k = 0; k < K; k++) { const int e = i * K + k; memcpy(hh + (size_t)e * H, h + (size_t)i * H, sizeof(float) * (size_t)H); memcpy(zz + (size_t)e * Z, z + (size_t)i * Z, sizeof(float) * (size_t)Z); disc[e] = 1.f; score[e] = 0;
    for (int o = 0; o < NA; o++) cand[e * NA + o] = k == 0 ? clip1(u0[i * NA + o]) : k == 1 ? mu[i * NA + o] : clip1(mu[i * NA + o] + p->s.sW * 2.f * (2.f * p_uni(rng) - 1.f)); }
  const float *a = cand;
  for (int d = 0; d < depth; d++) { imag_step(p, hh, zz, a, R, r, c, NULL); for (int e = 0; e < R; e++) { score[e] += disc[e] * r[e]; disc[e] *= g * c[e]; }
    if (d + 1 < depth) { eval_states(p, hh, zz, R, m2, s2, NULL); a = m2; } }
  eval_states(p, hh, zz, R, NULL, NULL, v);
  for (int i = 0; i < n; i++) { int bi = 0; for (int k = 0; k < K; k++) { const int e = i * K + k; score[e] += disc[e] * v[e]; if (score[e] > score[i * K + bi]) bi = k; } best[i] = bi; }
  free(hh); free(zz); free(r); free(c); free(disc); free(m2); free(s2); free(v);
}

// The actor and the critic learn from what the model imagines, starting at every state of the last batch.
static void ac_train(B4P *p) {
  const B4PSet *s = &p->s; const int N = s->B * s->L, Hor = s->hor, H = s->H, Z = s->Z, S = H + Z, NA = s->na, R = N * (Hor + 1); Tape *t = &p->tp;
  float *SS = fz((size_t)R * S), *U = fz((size_t)R * NA), *rw = fz((size_t)R), *cn = fz((size_t)R), *h = fz((size_t)N * H), *z = fz((size_t)N * Z), *mu = fz((size_t)N * NA), *sd = fz((size_t)N * NA), *a = fz((size_t)N * NA);
  float *ret = fz((size_t)R), *wt = fz((size_t)R), *val = fz((size_t)R), *slow = fz((size_t)R), *srt = fz((size_t)R);
  memcpy(h, p->SH, sizeof(float) * (size_t)N * H); memcpy(z, p->SZ, sizeof(float) * (size_t)N * Z);
  // search as teacher: at the start states, the best of tK candidate acts by the model
  const int tK = (int)s->tK; float *tBest = NULL; if (tK > 1 && s->tW > 0) { tBest = fz((size_t)N * NA); float *cand = fz((size_t)N * tK * NA), *sc = fz((size_t)N * tK), *u0 = fz((size_t)N * NA); int *best = calloc((size_t)N, sizeof(int)); if (!best) abort();
    eval_states(p, h, z, N, mu, sd, NULL); for (int i = 0; i < N * NA; i++) u0[i] = mu[i] + sd[i] * p_gauss(&p->rng);
    search(p, h, z, mu, u0, N, tK, s->depth > 0 ? s->depth : 1, cand, sc, best, &p->rng);
    for (int i = 0; i < N; i++) memcpy(tBest + (size_t)i * NA, cand + ((size_t)i * tK + best[i]) * NA, sizeof(float) * (size_t)NA);
    free(cand); free(sc); free(u0); free(best); }
  for (int q = 0; q <= Hor; q++) {
    for (int i = 0; i < N; i++) { memcpy(SS + ((size_t)q * N + i) * S, h + (size_t)i * H, sizeof(float) * (size_t)H); memcpy(SS + ((size_t)q * N + i) * S + H, z + (size_t)i * Z, sizeof(float) * (size_t)Z); }
    if (q == Hor) break;
    eval_states(p, h, z, N, mu, sd, NULL);
    for (int i = 0; i < N * NA; i++) { const float u = mu[i] + sd[i] * p_gauss(&p->rng); U[(size_t)q * N * NA + i] = u; a[i] = clip1(u); }
    imag_step(p, h, z, a, N, rw + (size_t)(q + 1) * N, cn + (size_t)(q + 1) * N, &p->rng); }
  slow_critic(p, SS, R, slow);
  tp_reset(t, 1); T *st = tconst(t, R, S, SS); T *am, *as; m_actor(p, st, &am, &as); T *cv = m_critic(p, st);
  for (int i = 0; i < R; i++) val[i] = symexp(cv->v[i]);
  for (int i = 0; i < N; i++) { ret[(size_t)Hor * N + i] = val[(size_t)Hor * N + i]; wt[i] = p->SW[i]; }
  for (int q = Hor - 1; q >= 0; q--) for (int i = 0; i < N; i++) { const size_t e = (size_t)q * N + i, n1 = e + N; ret[e] = rw[n1] + s->gamma * cn[n1] * ((1.f - s->lam) * val[n1] + s->lam * ret[n1]); }
  for (int q = 1; q <= Hor; q++) for (int i = 0; i < N; i++) { const size_t e = (size_t)q * N + i; wt[e] = wt[e - N] * s->gamma * cn[e]; }
  { const int n = N * Hor; memcpy(srt, ret, sizeof(float) * (size_t)n); qsort(srt, (size_t)n, sizeof(float), cmpf); const float spread = srt[(int)(0.95f * (float)(n - 1))] - srt[(int)(0.05f * (float)(n - 1))]; p->retS = p->trains ? 0.99f * p->retS + 0.01f * spread : spread; p->stat[2] = p->retS; }
  const float sc = 1.f / (p->retS > 1.f ? p->retS : 1.f), inv = 1.f / (float)(N * Hor);
  for (int q = 0; q < Hor; q++) for (int i = 0; i < N; i++) { const size_t e = (size_t)q * N + i; const float w = wt[e] * inv, adv = (ret[e] - val[e]) * sc;
    cv->g[e] = w * ((cv->v[e] - symlog(ret[e])) + (cv->v[e] - slow[e]));
    for (int o = 0; o < NA; o++) { const float m = am->v[e * NA + o], d = as->v[e * NA + o], du = U[e * NA + o] - m;
      am->g[e * NA + o] = -w * adv * du / (d * d); as->g[e * NA + o] = -w * adv * (du * du - d * d) / (d * d * d) - w * s->ent / d;
      if (tBest && q == 0) am->g[e * NA + o] += w * s->tW * (float)Hor * (m - tBest[(size_t)i * NA + o]); } }
  backward(t); adam(p, G_ACT, s->lrA); adam(p, G_CRIT, s->lrC);
  { const int M = s->M; const float k = s->slow; for (int i = 0; i < S * M; i++) p->sc1[i] += k * (p->w[W_C1].t.v[i] - p->sc1[i]); for (int i = 0; i < M; i++) { p->sbc1[i] += k * (p->w[W_BC1].t.v[i] - p->sbc1[i]); p->sc2[i] += k * (p->w[W_C2].t.v[i] - p->sc2[i]); } p->sbc2[0] += k * (p->w[W_BC2].t.v[0] - p->sbc2[0]); }
  free(SS); free(U); free(rw); free(cn); free(h); free(z); free(mu); free(sd); free(a); free(ret); free(wt); free(val); free(slow); free(srt); free(tBest);
}
static void pick_rows(B4P *p) { const B4PSet *s = &p->s; const int span = p->cnt - s->L; // row 0: the newest stretch
  for (int b = 0; b < s->B; b++) { int lim = span; if (p_uni(&p->rng) < s->recent && lim > 4 * s->L) lim = 4 * s->L; p->rowAt[b] = b == 0 ? 0 : (int)(p_uni(&p->rng) * (float)(lim + 1)); if (p->rowAt[b] > span) p->rowAt[b] = span; } }
static void train(B4P *p) { pick_rows(p); p->stat[0] = (float)wm_pass(p, &p->rng); backward(&p->tp); adam(p, G_WM, p->s.lr); ac_train(p); p->trains++; }

float b4p_expect(B4P *p, const float *act) { const int H = p->s.H, Z = p->s.Z; float h[512], z[512], r = 0; memcpy(h, p->h, sizeof(float) * (size_t)H); memcpy(z, p->z, sizeof(float) * (size_t)Z); imag_step(p, h, z, act, 1, &r, NULL, NULL); return r; }
const float *b4p_step(B4P *p, const float *obs, float reward, int done) { return b4p_step_ctl(p, obs, reward, done, 2, -1); }
double b4p_flops(const B4P *p) { return p->tp.fl; }
void b4p_think(B4P *p, int n, float margin) { p->thinkN = n; p->thinkM = margin; }
double b4p_thinks(const B4P *p, int which) { return which ? p->searches : p->thinks; }
void b4p_set_act(B4P *p, const float *act) { for (int o = 0; o < p->s.na; o++) { p->act[o] = clip1(act[o]); p->lastA[o] = p->act[o]; } }
const float *b4p_step_ctl(B4P *p, const float *obs, float reward, int done, int act, int lrn) {
  const B4PSet *s = &p->s; const int H = s->H, Z = s->Z, NI = s->ni, NA = s->na; Tape *t = &p->tp;
  const int e = p->pos; p->pos = (p->pos + 1) % s->buf; if (p->cnt < s->buf) p->cnt++;
  for (int j = 0; j < NI; j++) p->bX[(size_t)e * NI + j] = symlog(obs[j]);
  memcpy(p->bA + (size_t)e * NA, p->lastA, sizeof(float) * (size_t)NA); p->bR[e] = p->first ? 0.f : reward; p->bD[e] = done ? 1.f : 0.f; p->bF[e] = p->first ? 1.f : 0.f;
  memcpy(p->bH + (size_t)e * H, p->h, sizeof(float) * (size_t)H); memcpy(p->bZ + (size_t)e * Z, p->z, sizeof(float) * (size_t)Z);
  tp_reset(t, 0); { T *hn = m_h(p, tconst(t, 1, Z, p->z), tconst(t, 1, NA, p->lastA), tconst(t, 1, H, p->h)); T *qm, *qs; m_dist(p, W_Q1, cat(t, hn, tconst(t, 1, NI, p->bX + (size_t)e * NI)), &qm, &qs); T *zn = sample(t, qm, qs, &p->rng); memcpy(p->h, hn->v, sizeof(float) * (size_t)H); memcpy(p->z, zn->v, sizeof(float) * (size_t)Z); }
  p->first = 0; p->steps++;
  const int learn = !p->frozen && p->cnt >= s->start && p->cnt >= s->L + 1 && (lrn < 0 ? p->steps % s->every == 0 : lrn);
  if (done) { if (learn) train(p); p->first = 1; memset(p->h, 0, sizeof(float) * (size_t)H); memset(p->z, 0, sizeof(float) * (size_t)Z); memset(p->lastA, 0, sizeof(float) * (size_t)NA); return NULL; }
  if (act == 0) { if (learn) train(p); return p->act; } // another acts (b4p_set_act tells it what was done)
  float mu[64], sd[64], u[64], v; eval_states(p, p->h, p->z, 1, mu, sd, &v); p->stat[3] = v;
  for (int o = 0; o < NA; o++) u[o] = mu[o] + sd[o] * p_gauss(&p->rng);
  if (s->K > 1 && act > 1) {
    float *cand = fz((size_t)s->K * NA), *sc = fz((size_t)s->K); int best = 0; search(p, p->h, p->z, mu, u, 1, s->K, s->depth > 0 ? s->depth : 1, cand, sc, &best, &p->rng); for (int o = 0; o < NA; o++) u[o] = cand[best * NA + o]; p->searches += 1;
    for (int it = 0; it < p->thinkN; it++) { // a close call: the best leads the next by little of the candidates' whole range, so it looks again, the best so far among the new candidates
      float lo = sc[0], second = -1e30f; for (int k = 0; k < s->K; k++) { if (sc[k] < lo) lo = sc[k]; if (k != best && sc[k] > second) second = sc[k]; }
      if (sc[best] - second >= p->thinkM * (sc[best] - lo) || !(sc[best] - lo > 1e-6f)) break;
      search(p, p->h, p->z, mu, u, 1, s->K, s->depth > 0 ? s->depth : 1, cand, sc, &best, &p->rng); for (int o = 0; o < NA; o++) u[o] = cand[best * NA + o]; p->thinks += 1; }
    free(cand); free(sc); }
  for (int o = 0; o < NA; o++) { p->act[o] = clip1(u[o]); p->lastA[o] = p->act[o]; }
  if (learn) train(p);
  return p->act;
}

void b4p_blend(B4P **list, int n) {
  if (n < 2) return; const float inv = 1.f / (float)n;
  for (int i = 0; i < W_N; i++) { const int m = list[0]->w[i].t.r * list[0]->w[i].t.c;
    for (int e = 0; e < m; e++) { float a = 0, b = 0, c = 0; for (int q = 0; q < n; q++) { a += list[q]->w[i].t.v[e]; b += list[q]->w[i].m[e]; c += list[q]->w[i].s[e]; } a *= inv; b *= inv; c *= inv; for (int q = 0; q < n; q++) { list[q]->w[i].t.v[e] = a; list[q]->w[i].m[e] = b; list[q]->w[i].s[e] = c; } } }
  const int S = list[0]->s.H + list[0]->s.Z, M = list[0]->s.M;
#define BL(f, cnt) for (int e = 0; e < (cnt); e++) { float a = 0; for (int q = 0; q < n; q++) a += list[q]->f[e]; a *= inv; for (int q = 0; q < n; q++) list[q]->f[e] = a; }
  BL(sc1, S * M) BL(sbc1, M) BL(sc2, M) BL(sbc2, 1)
#undef BL
}

double b4p_gradcheck(uint32_t seed) {
  B4PSet s = b4p_set_for(5, 2); s.H = 6; s.Z = 3; s.M = 5; s.B = 2; s.L = 4; s.hor = 2; s.buf = 16; s.freeb = 0; s.klD = 0.3f; s.klR = 0.3f; s.rh = (int)(seed % 3u); /* equal sides: then the balanced KL is the gradient of one loss */ B4P *p = b4p_new(s, seed); p->frozen = 1;
  for (int i = 0; i < W_N; i++) if (p->w[i].grp == G_WM) { const int n = p->w[i].t.r * p->w[i].t.c; for (int e = 0; e < n; e++) p->w[i].t.v[e] += 0.3f * p_gauss(&p->rng); }
  float obs[5]; for (int q = 0; q < 12; q++) { for (int j = 0; j < 5; j++) obs[j] = p_gauss(&p->rng); b4p_step(p, obs, p_gauss(&p->rng), q == 5); }
  p->rowAt[0] = 0; p->rowAt[1] = 4; uint32_t r0 = 777u, r = r0; wm_pass(p, &r); backward(&p->tp); double worst = 0;
  for (int i = 0; i < W_N; i++) if (p->w[i].grp == G_WM) { Par *w = &p->w[i]; const int n = w->t.r * w->t.c; float *g = fz((size_t)n); memcpy(g, w->t.g, sizeof(float) * (size_t)n);
    for (int k = 0; k < 6 && k < n; k++) { const int e = (int)(p_uni(&p->rng) * (float)n) % n; const float keep = w->t.v[e], d = 2e-2f; w->t.v[e] = keep + d; r = r0; const double lp = wm_pass(p, &r); w->t.v[e] = keep - d; r = r0; const double lm = wm_pass(p, &r); w->t.v[e] = keep;
      const double num = (lp - lm) / (2.0 * (double)d), err = fabs(num - (double)g[e]) / (fabs(num) + fabs((double)g[e]) + 1e-3); if (err > worst) worst = err; if (err > 0.05) fprintf(stderr, "gradcheck: block %d element %d analytic %g numeric %g\n", i, e, (double)g[e], num); }
    free(g); }
  b4p_free(p); return worst;
}
