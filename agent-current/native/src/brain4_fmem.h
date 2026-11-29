// libbrain4's place-act memory (native/findings/brain_v4_failmem.md; generic, header only, off unless asked). A small table beside
// the mind that remembers, within one life, which act failed and which act paid where the mind was, and leans the next act away
// from what failed there and toward what paid there. Nothing of any task is in it: "where" is a key made of what is sensed
// (every sense but those the caller leaves out, each rounded to steps of 2/q), "which act" is the sector of the first two outputs
// (8 sectors; the rest of the act is not touched), and the two outcomes are only these:
//   failed:  an act of some size after which nothing that is sensed changed at all (the body did not move: a wall, an edge), -1;
//            and any felt reward below 0 (its size), given back to the recent acts by a fading trace (lam a thought).
//   paid:    any felt reward above 0, given back the same way.
// A slot's score of an act is s += rate * outcome * trace (neg scales the failures, pos the gains; pos = 0 is a memory of failures
// only); every score fades by keep a thought (a life of years forgets). The act sent is a = u + k * tanh(sum_c s_c d_c) in the first
// two outputs, with d_c the sector's direction: away from what failed here, toward what paid here, nothing where nothing is known.
// Until something is stored, and wherever the senses' key has no score, the acts pass to the last bit. b4f_reset at a new life.
//   B4F *f = b4f_new(obs_dim, act_dim, b4f_set_default()); each thought: b4f_map(f, obs, reward_of_last_act, u, a); world gets a.
#ifndef BRAIN4_FMEM_H
#define BRAIN4_FMEM_H
#include "brain4_pmath.h" // (B22) tanhf, atan2f with the same bits on every machine
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#define B4F_SEC 8
#define B4F_TR 32
typedef struct B4FSet { float q, k, rate, neg, pos, lam, keep, still; int slots; uint32_t skip; float nr; } B4FSet; // nr: how much a felt reward below 0 counts as a failure (1; 0: only acts after which nothing changed) // skip: a bit a sense left out of the key and of "nothing changed" (the gym: the felt reward's two senses)
typedef struct B4F { B4FSet s; int ni, no; uint32_t *tag; float *sc; long *ts, t; float *prev; int have; int tk[B4F_TR], tc[B4F_TR], tn, th; float lastMag; long nStill, nPaid, nFail, nBias, nEvict; } B4F; // nEvict: slots given to another key (what was stored there is lost)
static inline B4FSet b4f_set_default(void) { B4FSet s = {10.f, 0.5f, 1.f, 1.f, 1.f, 0.7f, 0.9995f, 0.2f, 4096, 0, 1.f}; return s; }
// The settings confirmed as part of the recommended way of living (native/minds/README.md; brain_v4_failmem.md, fmT): failures and felt losses only, kept for the
// whole life, 65,536 slots, the lean 1.5 ("pos=0,keep=1,slots=65536,k=1.5"). The caller still sets skip (the senses that are outcomes, not where it is).
static inline B4FSet b4f_set_life(void) { B4FSet s = b4f_set_default(); s.pos = 0.f; s.keep = 1.f; s.slots = 65536; s.k = 1.5f; return s; }
static inline int b4f_set_parse(B4FSet *s, const char *t) {
  while (t && *t) { const char *eq = strchr(t, '='); if (!eq) return 0; char nm[16] = {0}; if (eq - t > 15) return 0; memcpy(nm, t, (size_t)(eq - t)); const char *v = eq + 1;
    if (!strcmp(nm, "q")) s->q = (float)atof(v); else if (!strcmp(nm, "k")) s->k = (float)atof(v); else if (!strcmp(nm, "rate")) s->rate = (float)atof(v);
    else if (!strcmp(nm, "neg")) s->neg = (float)atof(v); else if (!strcmp(nm, "pos")) s->pos = (float)atof(v); else if (!strcmp(nm, "lam")) s->lam = (float)atof(v);
    else if (!strcmp(nm, "keep")) s->keep = (float)atof(v); else if (!strcmp(nm, "still")) s->still = (float)atof(v); else if (!strcmp(nm, "slots")) s->slots = atoi(v); else if (!strcmp(nm, "nr")) s->nr = (float)atof(v);
    else if (!strcmp(nm, "skip")) { s->skip = 0; const char *p = v; while (*p && *p != ',') { s->skip |= 1u << atoi(p); while (*p && *p != ':' && *p != ',') p++; if (*p == ':') p++; } } // skip=6:7
    else return 0; t = strchr(v, ','); if (t) t++; }
  return 1; }
static inline void b4f_reset(B4F *f) { memset(f->tag, 0, sizeof(uint32_t) * (size_t)f->s.slots); memset(f->sc, 0, sizeof(float) * (size_t)f->s.slots * B4F_SEC); memset(f->ts, 0, sizeof(long) * (size_t)f->s.slots); f->t = 0; f->have = 0; f->tn = 0; f->th = 0; f->lastMag = 0; f->nStill = f->nPaid = f->nFail = f->nBias = f->nEvict = 0; }
static inline B4F *b4f_new(int ni, int no, B4FSet s) { B4F *f = calloc(1, sizeof *f); if (!f) return NULL; if (s.slots < 16) s.slots = 16; f->s = s; f->ni = ni; f->no = no;
  f->tag = malloc(sizeof(uint32_t) * (size_t)s.slots); f->sc = malloc(sizeof(float) * (size_t)s.slots * B4F_SEC); f->prev = calloc((size_t)ni, sizeof(float)); f->ts = malloc(sizeof(long) * (size_t)s.slots); if (!f->tag || !f->sc || !f->prev || !f->ts) abort(); b4f_reset(f); return f; }
static inline void b4f_free(B4F *f) { if (!f) return; free(f->tag); free(f->sc); free(f->prev); free(f->ts); free(f); }
static inline uint32_t b4f_key(const B4F *f, const float *x) { uint32_t h = 2166136261u; for (int i = 0; i < f->ni; i++) { if (i < 32 && (f->s.skip >> i & 1)) continue; const int v = (int)lrintf(x[i] * f->s.q * 0.5f); h = (h ^ (uint32_t)(v + 1000)) * 16777619u; h ^= h >> 13; } return h | 1u; }
static inline int b4f_slot(B4F *f, uint32_t key, int make) { const int i = (int)((key >> 1) % (uint32_t)f->s.slots); // (the key is odd, h | 1: its lowest bit tells nothing; key % slots reached only the odd slots of an even table, native/findings/brain_v4_bugs.md B3) // a slot's scores fade by keep a thought, applied when it is next touched
  if (f->tag[i] == key) { if (f->s.keep < 1 && f->ts[i] != f->t) { const float d = powf(f->s.keep, (float)(f->t - f->ts[i])); for (int c = 0; c < B4F_SEC; c++) f->sc[(size_t)i * B4F_SEC + c] *= d; } f->ts[i] = f->t; return i; }
  if (!make) return -1; if (f->tag[i]) f->nEvict++; f->tag[i] = key; f->ts[i] = f->t; memset(f->sc + (size_t)i * B4F_SEC, 0, sizeof(float) * B4F_SEC); return i; }
static inline int b4f_sector(float a0, float a1) { const float an = b4pm_atan2f(a1, a0); int c = (int)floorf((an + 3.14159265f) / (2 * 3.14159265f) * B4F_SEC); return c < 0 ? 0 : c >= B4F_SEC ? B4F_SEC - 1 : c; }
static inline void b4f_give(B4F *f, float out) { float w = 1; for (int j = 0; j < f->tn; j++) { const int q = (f->th - 1 - j + B4F_TR) % B4F_TR; const int i = b4f_slot(f, (uint32_t)f->tk[q], 0); if (i >= 0) f->sc[(size_t)i * B4F_SEC + f->tc[q]] += f->s.rate * out * w; w *= f->s.lam; if (w < 0.01f) break; } }
static inline void b4f_map(B4F *f, const float *x, float rew, const float *u, float *a) {
  if (a != u) memcpy(a, u, sizeof(float) * (size_t)f->no);
  if (f->have) { // the outcome of the last act
    int same = 1; for (int i = 0; i < f->ni && same; i++) { if (i < 32 && (f->s.skip >> i & 1)) continue; if (x[i] != f->prev[i]) same = 0; }
    if (same && f->lastMag > f->s.still && f->tn) { const int q = (f->th - 1 + B4F_TR) % B4F_TR; const int i = b4f_slot(f, (uint32_t)f->tk[q], 0); if (i >= 0) f->sc[(size_t)i * B4F_SEC + f->tc[q]] -= f->s.rate * f->s.neg; f->nStill++; }
    if (rew > 0 && f->s.pos > 0) { b4f_give(f, rew * f->s.pos); f->nPaid++; }
    if (rew < 0 && f->s.neg > 0 && f->s.nr > 0) { b4f_give(f, rew * f->s.neg * f->s.nr); f->nFail++; } }
  const uint32_t key = b4f_key(f, x); const int i = b4f_slot(f, key, 1); const float *s = f->sc + (size_t)i * B4F_SEC; float px = 0, py = 0; int any = 0;
  for (int c = 0; c < B4F_SEC; c++) if (s[c] != 0) { const float an = -3.14159265f + (c + 0.5f) * 2 * 3.14159265f / B4F_SEC; px += s[c] * cosf(an); py += s[c] * sinf(an); any = 1; }
  if (any && f->no >= 2) { const float m = sqrtf(px * px + py * py); if (m > 0) { const float g = f->s.k * b4pm_tanhf(m) / m; a[0] += g * px; a[1] += g * py; if (a[0] > 1) a[0] = 1; if (a[0] < -1) a[0] = -1; if (a[1] > 1) a[1] = 1; if (a[1] < -1) a[1] = -1; f->nBias++; } }
  f->tk[f->th] = (int)key; f->tc[f->th] = b4f_sector(a[0], a[1]); f->th = (f->th + 1) % B4F_TR; if (f->tn < B4F_TR) f->tn++;
  f->t++; f->lastMag = sqrtf(a[0] * a[0] + (f->no > 1 ? a[1] * a[1] : 0)); memcpy(f->prev, x, sizeof(float) * (size_t)f->ni); f->have = 1; }
#endif
