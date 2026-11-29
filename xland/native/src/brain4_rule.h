// libbrain4's rules of thumb (native/findings/brain_rules.md; generic, header only, every rule off unless asked). A small layer beside
// the mind, in the manner of brain4_fmem.h: nothing of any task is in it, no sense is named, no link of the mind is touched. It sees
// what the mind senses, what it is brought and what it does, keeps a table keyed by what is sensed (every sense but those the caller
// leaves out, each rounded to steps of 2/q) and by which act was made (16 codes: the sector of the first two outputs, 8, and the sign of
// the third), and from it does up to seven simple things animals are known to do, each its own switch:
//   ws    win-stay, lock in a new win: an act that paid where nothing had paid before is repeated the next wsN times the same is
//         sensed (the act is leaned toward it by ws), unless it fails first.            (Thorndike 1911; Harlow 1949; Nowak & Sigmund 1993)
//   ls    lose-shift to the second-best KNOWN act: after a felt loss, an act that changed nothing, or an act that had paid here and
//         now brought nothing, the next lsN acts here lean to the best other act that has paid here lately (one pointing away
//         from the failed one), if there is one (else nothing). What acts brought fades by keep a thought.
//   try   try the untried: where nothing has paid yet, lean away from the acts already made here, by how lopsided the tries are
//         (it vanishes once they are even).                                             (count-based directed exploration: Auer 2002)
//   step  stepping stones: a value of each place sensed, learned by TD(lam) from what is felt; the mind is given, beside its reward,
//         step * (g * V(now) - V(before)): places on the way to a reward pay a little themselves, and what is added sums to nothing
//         round any loop.                      (Hull 1932 goal gradient; conditioned reinforcement; shaping by a potential: Ng et al. 1999)
//   lp    learning progress: the mind is given lp * how much its error predicting its senses fell at this key since it was last
//         here (only falls count).                                                      (Schmidhuber 1991; Oudeyer & Kaplan 2007)
//   nov   novelty: nov / sqrt(times this key was sensed).                              (Strehl & Littman 2008; Bellemare et al. 2016)
//   cost  effort: the mind is given cost * |act|^2 less (of two ways that pay the same, the cheaper).   (Hull 1943 least effort)
//   mix   ws and ls stop for a key once an act that had paid there has then brought nothing mix times (2; 0: never): what is
//         sensed there does not tell what to do (the answer hangs on something no longer sensed), and the mind is left to it.
//   tell  1: ws and ls drive the mind (b4u_want) and do not lean its act after: the mind makes the act and learns from it as its own.
//   surp  the step follows surprise: b4u_lr gives a multiplier for the mind's step, (recent |surprise| / usual |surprise|)^surp,
//         held within 1/surpMax..surpMax: it learns fast when outcomes surprise it and slowly when they are as usual.
//                                                                              (Pearce & Hall 1980; Yu & Dayan 2005; Behrens et al. 2007)
// With every switch at 0 the reward and the acts pass to the last bit and the multiplier is exactly 1.
//   B4U *u = b4u_new(obs_dim, act_dim, set); each thought: r = b4u_feel(u, obs, reward_of_last_act, mind's_sense_error);
//   act = mind(obs, r); step *= b4u_lr(u, |mind's reward surprise|); b4u_lean(u, act, a); ...; b4u_sent(u, the act the world is given).
#ifndef BRAIN4_RULE_H
#define BRAIN4_RULE_H
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#define B4U_C 16
#define B4U_TR 32
typedef struct B4USet { float q, ws, ls, tr, step, lp, nov, cost, surp; int wsN, lsN, slots; float rate, lam, beta, still, stepA, stepG, stepL, surpMax, surpF, surpS, near, keep; int tell, hold, mix; float surpLo; uint32_t skip; } B4USet; // hold: an act held for a key is dropped when it was set more than so many thoughts ago (a new win is rehearsed at once or not at all)
// near: how recent an act must be for a gain or a loss to be its own (its trace's weight, lam a thought back, at least this; 1: only the last act)
typedef struct B4U { B4USet s; int ni, no; uint32_t *tag; float *sc, *V, *pe; uint8_t *n, *lastC, *paid, *tgN, *mixed; int8_t *tgC; uint32_t *vis; long *lastT, *ts, *tgT; float *tgA, ta[B4U_TR][3]; long nTold;
  float *prev, lastA[3]; int have, cur; uint32_t tk[B4U_TR]; int tc[B4U_TR], tn, th; float lastMag, aF, aS; long t, nWs, nLs, nTry, nLean, nOmit, nEvict; double shaped; } B4U;
static inline B4USet b4u_set_default(void) { B4USet s; memset(&s, 0, sizeof s); s.q = 10.f; s.wsN = 3; s.lsN = 1; s.slots = 32768; s.rate = 1.f; s.lam = 0.7f; s.beta = 0.3f; s.still = 0.2f;
  s.stepA = 0.2f; s.stepG = 0.95f; s.stepL = 0.8f; s.surpMax = 3.f; s.surpF = 0.05f; s.surpS = 0.0005f; s.near = 1.f; s.keep = 0.9995f; s.hold = 256; s.mix = 2; return s; }
static inline int b4u_set_parse(B4USet *s, const char *t) {
  while (t && *t) { const char *eq = strchr(t, '='); if (!eq) return 0; char nm[16] = {0}; if (eq - t > 15) return 0; memcpy(nm, t, (size_t)(eq - t)); const char *v = eq + 1; const float x = (float)atof(v);
    if (!strcmp(nm, "q")) s->q = x; else if (!strcmp(nm, "ws")) s->ws = x; else if (!strcmp(nm, "ls")) s->ls = x; else if (!strcmp(nm, "try")) s->tr = x;
    else if (!strcmp(nm, "step")) s->step = x; else if (!strcmp(nm, "lp")) s->lp = x; else if (!strcmp(nm, "nov")) s->nov = x; else if (!strcmp(nm, "cost")) s->cost = x;
    else if (!strcmp(nm, "surp")) s->surp = x; else if (!strcmp(nm, "wsN")) s->wsN = atoi(v); else if (!strcmp(nm, "lsN")) s->lsN = atoi(v); else if (!strcmp(nm, "slots")) s->slots = atoi(v);
    else if (!strcmp(nm, "rate")) s->rate = x; else if (!strcmp(nm, "lam")) s->lam = x; else if (!strcmp(nm, "beta")) s->beta = x; else if (!strcmp(nm, "still")) s->still = x;
    else if (!strcmp(nm, "stepA")) s->stepA = x; else if (!strcmp(nm, "stepG")) s->stepG = x; else if (!strcmp(nm, "stepL")) s->stepL = x; else if (!strcmp(nm, "surpMax")) s->surpMax = x;
    else if (!strcmp(nm, "surpF")) s->surpF = x; else if (!strcmp(nm, "surpS")) s->surpS = x; else if (!strcmp(nm, "near")) s->near = x; else if (!strcmp(nm, "keep")) s->keep = x; else if (!strcmp(nm, "tell")) s->tell = atoi(v); else if (!strcmp(nm, "hold")) s->hold = atoi(v); else if (!strcmp(nm, "surpLo")) s->surpLo = x; else if (!strcmp(nm, "mix")) s->mix = atoi(v); else return 0;
    t = strchr(v, ','); if (t) t++; }
  return 1; }
static inline int b4u_table(const B4USet *s) { return s->ws != 0 || s->ls != 0 || s->tr != 0 || s->step != 0 || s->lp != 0 || s->nov != 0; } // whether any rule that needs the table is on
static inline void b4u_reset(B4U *u) { const size_t S = (size_t)u->s.slots; memset(u->tag, 0, 4 * S); memset(u->sc, 0, sizeof(float) * S * B4U_C); memset(u->V, 0, sizeof(float) * S); memset(u->pe, 0, sizeof(float) * S);
  memset(u->n, 0, S * B4U_C); memset(u->lastC, 255, S); memset(u->paid, 0, S); memset(u->tgN, 0, S); memset(u->mixed, 0, S); memset(u->tgC, -1, S); memset(u->vis, 0, 4 * S); memset(u->lastT, 0, sizeof(long) * S); memset(u->ts, 0, sizeof(long) * S);
  u->have = 0; u->cur = -1; u->tn = u->th = 0; u->lastMag = 0; u->aF = u->aS = 0; u->t = 0; u->nTold = u->nWs = u->nLs = u->nTry = u->nLean = u->nOmit = u->nEvict = 0; u->shaped = 0; memset(u->lastA, 0, sizeof u->lastA); }
static inline B4U *b4u_new(int ni, int no, B4USet s) { B4U *u = calloc(1, sizeof *u); if (!u) return NULL; if (s.slots < 16) s.slots = 16; u->s = s; u->ni = ni; u->no = no; const size_t S = (size_t)s.slots;
  u->tag = malloc(4 * S); u->sc = malloc(sizeof(float) * S * B4U_C); u->V = malloc(sizeof(float) * S); u->pe = malloc(sizeof(float) * S); u->n = malloc(S * B4U_C); u->lastC = malloc(S); u->paid = malloc(S);
  u->tgN = malloc(S); u->mixed = malloc(S); u->tgC = malloc(S); u->vis = malloc(4 * S); u->lastT = malloc(sizeof(long) * S); u->ts = malloc(sizeof(long) * S); u->tgA = calloc(S * 3, sizeof(float)); u->tgT = calloc(S, sizeof(long)); u->prev = calloc((size_t)ni, sizeof(float));
  if (!u->tag || !u->sc || !u->V || !u->pe || !u->n || !u->lastC || !u->paid || !u->tgN || !u->mixed || !u->tgC || !u->vis || !u->lastT || !u->ts || !u->tgA || !u->tgT || !u->prev) abort(); b4u_reset(u); return u; }
static inline void b4u_free(B4U *u) { if (!u) return; free(u->tag); free(u->sc); free(u->V); free(u->pe); free(u->n); free(u->lastC); free(u->paid); free(u->tgN); free(u->mixed); free(u->tgC); free(u->vis); free(u->lastT); free(u->ts); free(u->tgA); free(u->tgT); free(u->prev); free(u); }
static inline uint32_t b4u_key(const B4U *u, const float *x) { uint32_t h = 2166136261u; for (int i = 0; i < u->ni; i++) { if (i < 32 && (u->s.skip >> i & 1)) continue; const int v = (int)lrintf(x[i] * u->s.q * 0.5f); h = (h ^ (uint32_t)(v + 1000)) * 16777619u; h ^= h >> 13; } return h | 1u; }
static inline int b4u_slot(B4U *u, uint32_t key, int make) { const int i = (int)((key >> 1) % (uint32_t)u->s.slots); // (B3: the key is odd; its other bits pick the slot) // what acts brought here fades by keep a thought (applied when the slot is next touched; under 0.05 it is forgotten): what is known is what is known lately
  if (u->tag[i] == key) { if (u->s.keep < 1 && u->ts[i] != u->t) { const float d = powf(u->s.keep, (float)(u->t - u->ts[i])); float *s = u->sc + (size_t)i * B4U_C; for (int c = 0; c < B4U_C; c++) { s[c] *= d; if (s[c] < 0.05f && s[c] > -0.05f) s[c] = 0; } } u->ts[i] = u->t; return i; }
  if (!make) return -1; if (u->tag[i]) u->nEvict++; u->ts[i] = u->t;
  u->tag[i] = key; memset(u->sc + (size_t)i * B4U_C, 0, sizeof(float) * B4U_C); memset(u->n + (size_t)i * B4U_C, 0, B4U_C); u->V[i] = 0; u->pe[i] = -1; u->lastC[i] = 255; u->paid[i] = 0; u->tgN[i] = 0; u->mixed[i] = 0; u->tgC[i] = -1; u->vis[i] = 0; return i; }
static inline int b4u_code(const B4U *u, const float *a) { const float a1 = u->no > 1 ? a[1] : 0; const float an = atan2f(a1, a[0]); int c = (int)floorf((an + 3.14159265f) / (2 * 3.14159265f) * 8); c = c < 0 ? 0 : c > 7 ? 7 : c; return c + (u->no > 2 && a[2] > 0 ? 8 : 0); }
static inline void b4u_dir(int c, float *d) { const float an = -3.14159265f + ((c & 7) + 0.5f) * 2 * 3.14159265f / 8; d[0] = cosf(an); d[1] = sinf(an); d[2] = c & 8 ? 1.f : -1.f; }
// A loss at slot i for code c: the lock on it goes; with ls, the next acts here lean to the best other act known to pay here.
static inline void b4u_lost(B4U *u, int i, int c) { if (u->tgC[i] == c) { u->tgC[i] = -1; u->tgN[i] = 0; }
  if (u->s.ls != 0 && !(u->s.mix > 0 && u->mixed[i] >= u->s.mix)) { const float *s = u->sc + (size_t)i * B4U_C; int best = -1; float dc[3], dk[3]; b4u_dir(c, dc); for (int k = 0; k < B4U_C; k++) if (k != c && s[k] > 0 && (best < 0 || s[k] > s[best])) { b4u_dir(k, dk); if (dc[0] * dk[0] + dc[1] * dk[1] + (u->no > 2 ? dc[2] * dk[2] : 0) < 0) best = k; } /* another act: one that points away from the one that failed */ if (best >= 0) { b4u_dir(best, dk); for (int q = 0; q < 3; q++) u->tgA[(size_t)i * 3 + q] = 0.9f * dk[q]; u->tgT[i] = u->t; u->tgC[i] = (int8_t)best; u->tgN[i] = (uint8_t)(u->s.lsN > 0 ? u->s.lsN : 1); u->nLs++; } } }
// What the last acts brought, given back along a fading trace. A gain on an act near enough that had nothing to its name is a new win.
static inline void b4u_give(B4U *u, float out) { float w = 1; for (int j = 0; j < u->tn; j++) { const int q = (u->th - 1 - j + B4U_TR) % B4U_TR; const int i = b4u_slot(u, u->tk[q], 0);
    if (w < u->s.near) break;
    if (i >= 0) { float *s = u->sc + (size_t)i * B4U_C + u->tc[q]; const float was = *s; *s += u->s.rate * out * w;
      if (out > 0) { u->paid[i] = 1; if (u->s.ws != 0 && was <= 0 && u->tgC[i] != u->tc[q] && !(u->s.mix > 0 && u->mixed[i] >= u->s.mix)) { for (int z = 0; z < 3; z++) u->tgA[(size_t)i * 3 + z] = u->ta[q][z]; u->tgT[i] = u->t; u->tgC[i] = (int8_t)u->tc[q]; u->tgN[i] = (uint8_t)(u->s.wsN > 0 ? u->s.wsN : 1); u->nWs++; } }
      else if (out < 0) b4u_lost(u, i, u->tc[q]); }
    w *= u->s.lam; if (w < 0.01f) break; } }
// Before the mind's thought: books what the last act brought and returns the reward the mind is to be given. perr: the mind's error
// predicting its senses at this thought (lp; 0 if it has none).
static inline float b4u_feel(B4U *u, const float *x, float rew, float perr) { float r = rew;
  if (u->s.cost != 0 && u->have) r -= u->s.cost * u->lastMag * u->lastMag;
  if (!b4u_table(&u->s)) { u->have = 1; return r; }
  const uint32_t key = b4u_key(u, x); const int i = b4u_slot(u, key, 1); const int pi = u->have && u->tn ? b4u_slot(u, u->tk[(u->th - 1 + B4U_TR) % B4U_TR], 0) : -1;
  if (u->have) {
    int same = 1; for (int k = 0; k < u->ni && same; k++) { if (k < 32 && (u->s.skip >> k & 1)) continue; if (x[k] != u->prev[k]) same = 0; }
    if (same && u->lastMag > u->s.still && pi >= 0) { const int c = u->tc[(u->th - 1 + B4U_TR) % B4U_TR]; u->sc[(size_t)pi * B4U_C + c] -= u->s.rate; b4u_lost(u, pi, c); }
    if (rew > 0) b4u_give(u, rew); else if (rew < 0) b4u_give(u, rew);
    if (u->s.step != 0) { const float vp = pi >= 0 ? u->V[pi] : 0; const float d = rew + u->s.stepG * u->V[i] - vp; r += u->s.step * (u->s.stepG * u->V[i] - vp);
      float w = u->s.stepA; for (int j = 0; j < u->tn; j++) { const int q = (u->th - 1 - j + B4U_TR) % B4U_TR; const int k = b4u_slot(u, u->tk[q], 0); if (k >= 0) u->V[k] += w * d; w *= u->s.stepG * u->s.stepL; if (w < 0.002f) break; } }
    if (u->s.lp != 0 && pi >= 0) { if (u->pe[pi] >= 0) { float g = u->pe[pi] - perr; if (g > 1) g = 1; if (g > 0) r += u->s.lp * g; u->pe[pi] += 0.3f * (perr - u->pe[pi]); } else u->pe[pi] = perr; } }
  if (u->tgC[i] >= 0 && u->s.hold > 0 && u->t - u->tgT[i] > u->s.hold) { u->tgC[i] = -1; u->tgN[i] = 0; }
  { float *s = u->sc + (size_t)i * B4U_C; const int c = u->lastC[i]; // the act made here last time had paid before and has brought nothing since (and has had the time to): an omission, a loss
    if (c != 255 && !u->paid[i] && u->t - u->lastT[i] > 4 && s[c] > 0) { u->nOmit++; if (u->mixed[i] < 255) u->mixed[i]++; s[c] *= 1 - u->s.beta; if (s[c] < 0.05f) s[c] = 0; u->paid[i] = 1; b4u_lost(u, i, c); } }
  if (u->vis[i] < 0xFFFFFFFFu) u->vis[i]++;
  if (u->s.nov != 0) r += u->s.nov / sqrtf((float)u->vis[i]);
  u->cur = i; u->shaped += (double)(r - rew); memcpy(u->prev, x, sizeof(float) * (size_t)u->ni); u->have = 1; return r; }
// The mind's step's multiplier (surp): surprise is the size of its reward surprise at this thought (the caller's: |TD error|).
static inline float b4u_lr(B4U *u, float surprise) { if (u->s.surp == 0) return 1.f; if (!(surprise >= 0)) surprise = 0; if (u->aS == 0 && u->aF == 0) { u->aF = u->aS = surprise; return 1.f; }
  u->aF += u->s.surpF * (surprise - u->aF); u->aS += u->s.surpS * (surprise - u->aS); if (u->aS <= 1e-8f) return 1.f;
  float m = powf(u->aF / u->aS, u->s.surp); const float hi = u->s.surpMax > 1 ? u->s.surpMax : 1; const float lo = u->s.surpLo > 0 ? u->s.surpLo : 1 / hi; if (m > hi) m = hi; if (m < lo) m = lo; return m; } // surpLo: the least multiplier (0: 1/surpMax; 1: surprise only ever speeds the step)
// tell=1, before the mind's thought (after b4u_feel): if an act is held for this key (ws: the very act that paid; ls: the known other),
// returns the mask of outputs and their values for the mind to be driven with (b4m_drive): the mind makes the act itself and learns
// from it as its own, where a lean after the thought is an act the mind never knew it made. 0: nothing held; then b4u_lean passes.
static inline uint32_t b4u_want(B4U *u, double *val) { const int i = u->cur; if (!u->s.tell || i < 0 || !(u->s.ws != 0 || u->s.ls != 0) || u->tgC[i] < 0 || !u->tgN[i]) return 0u;
  uint32_t m = 0; for (int q = 0; q < u->no && q < 3; q++) { val[q] = (double)u->tgA[(size_t)i * 3 + q]; m |= 1u << q; } u->tgN[i]--; if (!u->tgN[i]) u->tgC[i] = -1; u->nTold++; return m; }
// After the mind's thought: its act mu, leaned into a (ws, ls: toward the act held for this key; try: away from what was tried here).
static inline void b4u_lean(B4U *u, const float *mu, float *a) { if (a != mu) memcpy(a, mu, sizeof(float) * (size_t)u->no);
  const int i = u->cur; if (i < 0 || !(u->s.ws != 0 || u->s.ls != 0 || u->s.tr != 0)) return; float d[3], k = 0; int on = 0;
  if (u->tgC[i] >= 0 && u->tgN[i] > 0) { b4u_dir(u->tgC[i], d); const float *s = u->sc + (size_t)i * B4U_C; k = s[u->tgC[i]] > 0 && u->s.ws != 0 ? u->s.ws : u->s.ls != 0 ? u->s.ls : u->s.ws; u->tgN[i]--; if (!u->tgN[i]) u->tgC[i] = -1; on = 1; u->nLean++; }
  else if (u->s.tr != 0) { const float *s = u->sc + (size_t)i * B4U_C; const uint8_t *n = u->n + (size_t)i * B4U_C; int any = 0; float v[3] = {0, 0, 0}, e[3]; for (int c = 0; c < B4U_C; c++) { if (s[c] > 0) { any = 1; break; } if (n[c]) { b4u_dir(c, e); for (int q = 0; q < 3; q++) v[q] += (float)n[c] * e[q]; } }
    if (!any) { const float m = sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); if (m > 0) { const float g = -tanhf(m) / m; for (int q = 0; q < 3; q++) d[q] = g * v[q]; k = u->s.tr; on = 1; u->nTry++; } } }
  if (on) for (int q = 0; q < u->no && q < 3; q++) { a[q] += k * d[q]; if (a[q] > 1) a[q] = 1; if (a[q] < -1) a[q] = -1; } }
// The act the world was given (after anything else beside the mind has had its say): what is credited with what follows.
static inline void b4u_sent(B4U *u, const float *a) { u->lastMag = 0; for (int q = 0; q < u->no; q++) u->lastMag += a[q] * a[q]; u->lastMag = sqrtf(u->lastMag); for (int q = 0; q < 3; q++) u->lastA[q] = q < u->no ? a[q] : 0; u->t++;
  const int i = u->cur; if (i < 0) return; const int c = b4u_code(u, a); float *s = u->sc + (size_t)i * B4U_C; uint8_t *n = u->n + (size_t)i * B4U_C;
  (void)s; u->lastC[i] = (uint8_t)c; u->paid[i] = 0; u->lastT[i] = u->t; if (n[c] < 255) n[c]++; else for (int k = 0; k < B4U_C; k++) n[k] >>= 1;
  for (int q = 0; q < 3; q++) u->ta[u->th][q] = u->lastA[q]; u->tk[u->th] = u->tag[i]; u->tc[u->th] = c; u->th = (u->th + 1) % B4U_TR; if (u->tn < B4U_TR) u->tn++; }
#endif
