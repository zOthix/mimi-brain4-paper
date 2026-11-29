// S, the one per-sense surprise source (merge M3, docs/merge-plan.md; native/findings/brain_v4_m3.md). Header only, beside the core,
// nothing of any task in it: it is given, each thought, what the mind is fed, the world's reward, and the core's own per-sense error
// (b4_surprise_each) and usual change (b4_sense_spread), and the frame's sense groups (start, length: the layout only). For every group,
// the same code keeps three learned numbers a thought, and readers only read them (none keeps its own):
//   SURPRISE  the core's error over that group's senses (the core's one predictor; no second predictor here), over its usual.
//   NOVELTY   how seldom this was met: (a) the count table of the whole frame (nov's, brain4_rule.h: key = every kept sense rounded to
//             steps of 2/q; visits a key), (b) per group, learned keys that must be SEEN TWICE (chg's, brain4_chg.h a133b619).
//   CHANGE    chg's lasting test per group: a fast mean at a learned look-back against the long history (Welch t^2 over its usual);
//             the alarm is judged by whether the shift lasted, against a chance control, and its threshold learned from that.
// Which senses carry the reward is LEARNED, not named: per sense, the share of the world's reward its value explains (rho^2 of a
// correlation since the group's last confirmed change, adjusted for how few thoughts it has); each sense's weight is 1 - its group's
// share, in the count key (rounded at its weight) and for readers (play pays nothing for predicting its own reward); no threshold,
// no window: the change detector picks how far back (user rule 2026-11-27: no hand-set numbers that decide how far it looks). compat=1
// (bit checks only) instead keeps the caller's hand mask (skip) and weights 1: the old readers' bits.
// Readers (this branch): play's per-sense pay (brain4_rule.h ps=1: err, spread, weights, the count table), the novelty bonus
// (brain4_rule.h nov: the count), the change alarm (kap: the in-life step x (1 + kap x orient)). No reader: nothing of the mind is
// touched, every bit as without S.
// Carried in from chg (brain4_chg.h, playmix-brain4-change a133b619): the groups, the change and key-novelty code, the learned alarm
// thresholds, orient and pressure, unchanged; its own NLMS predictor (D x (D+1) weights) is gone: SURPRISE is the core's error.
#ifndef GOD_BRAIN4_SURP_H
#define GOD_BRAIN4_SURP_H
// (the code carried from chg is kept as it ran, a133b619: its int-index and statement-expression warnings are silenced here only)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-conversion"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wpedantic"
#pragma GCC diagnostic ignored "-Wmisleading-indentation"
#pragma GCC diagnostic ignored "-Wconversion"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define B4X_GMAX 32
#define B4X_NBMAX 20
#define B4X_KMAX 32
static const int B4X_TAU[B4X_NBMAX] = {2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576}; // look-backs on offer (a bank joins the choice once the life is that long; NBMAX is storage only)
typedef struct B4XSet { float kap, prec, th0, eta, plr, sig; int K, slow, warm, trace, vlead, nb; } B4XSet; // nb: look-backs offered (B4X_NBMAX: all; 6 = chg's old cap 64); slow 0: the long history runs since the group's last confirmed change (4096 = chg's old window)
static inline B4XSet b4x_set_default(void) { B4XSet s = {2.f, 0.8f, 4.f, 0.25f, 0.02f, 4.f, 16, 0, 256, 0, 1, B4X_NBMAX}; return s; }
static inline int b4x_set_parse(B4XSet *s, const char *t) { // "kap=2,prec=0.5,..." (1 alone: the defaults); 0 on a key it doesn't know
  if (!t || !*t || (t[0] == '1' && !t[1])) return 1;
  char buf[512]; snprintf(buf, sizeof buf, "%s", t); char *sv = NULL;
  for (char *p = strtok_r(buf, ",", &sv); p; p = strtok_r(NULL, ",", &sv)) { char *e = strchr(p, '='); if (!e) return 0; *e++ = 0; const float v = (float)atof(e);
    if (!strcmp(p, "kap")) s->kap = v; else if (!strcmp(p, "prec")) s->prec = v; else if (!strcmp(p, "th0")) s->th0 = v; else if (!strcmp(p, "eta")) s->eta = v;
    else if (!strcmp(p, "plr")) s->plr = v; else if (!strcmp(p, "sig")) s->sig = v; else if (!strcmp(p, "K")) s->K = (int)v; else if (!strcmp(p, "slow")) s->slow = (int)v; else if (!strcmp(p, "warm")) s->warm = (int)v;
    else if (!strcmp(p, "trace")) s->trace = (int)v; else if (!strcmp(p, "vlead")) s->vlead = (int)v; else if (!strcmp(p, "nb")) s->nb = (int)v; else return 0; }
  if (s->K < 1) s->K = 1;
  if (s->K > B4X_KMAX) s->K = B4X_KMAX;
  if (s->slow != 0 && s->slow < 16) s->slow = 16;
  if (s->nb < 1) s->nb = 1;
  if (s->nb > B4X_NBMAX) s->nb = B4X_NBMAX;
  return 1; }
typedef struct B4XG {
  int s, n, b;                      // its senses (start, how many); its look-back (index into B4X_TAU)
  float lthC, lthN;                 // the learned alarm thresholds (log of the ratio to usual)
  float uS, uN, uC, uSh; long nU;   // the usual sizes of surprise, novelty, change, and of the fast mean's distance from the long one (running means while no alarm is pending)
  float p0[2]; int cC, cN; long cCT, cNT, cNA, cand; float cD; // CHANCE: how often the same judgement passes at times of no alarm (change, novelty; a control check runs whenever none is pending), and those checks
  float S, N, C, e;                 // this thought's ratios to usual; e: its mean squared prediction error
  int pend, pKey; long pT, pA; float pD; // an alarm waiting for its judgement: 1 change, 2 novelty; the new key; its deadline; the shift at the alarm
  long t0; int nk; float eb[B4X_NBMAX];         // keys in use; each look-back's running error predicting the next senses
  long nAl[2], nHit[2];             // alarms (change, novelty) and those confirmed
} B4XG;
typedef struct B4X {
  B4XSet s; int D, G; long t; B4XG g[B4X_GMAX];
  float *ms, *vs, *mf, *vf, *snM, *snV, *cM, *cV, *cP, *nc, *key, *kn; // long mean/var (D); bank means/vars (NB*D); snapshot (D); keys (K*D), counts (G*K)
  float O, press, pS, pN, pC; int Og, alarmG, alarmK; long nAlarm;    // orient trace and its group; sleep pressure; pooled; this thought's alarm (group, 1 change 2 novelty) or -1
} B4X;
static inline float b4x_sq(float r) { r -= 1.f; if (!(r > 0)) return 0.f; return r / (1.f + r); }
static inline B4X *b4x_new(const B4XSet *set, int D, int G, const int *start, const int *len) {
  if (G < 1 || G > B4X_GMAX || D < 1) return NULL; B4X *x = (B4X *)calloc(1, sizeof *x); x->s = *set; x->D = D; x->G = G; x->Og = x->alarmG = -1;
  const size_t K = (size_t)x->s.K;
  x->ms = calloc((size_t)D, 4); x->vs = calloc((size_t)D, 4); x->mf = calloc((size_t)D * B4X_NBMAX, 4); x->vf = calloc((size_t)D * B4X_NBMAX, 4); x->snM = calloc((size_t)D, 4); x->snV = calloc((size_t)D, 4); x->cM = calloc((size_t)D, 4); x->cV = calloc((size_t)D, 4); x->cP = calloc((size_t)D, 4); x->nc = calloc((size_t)D, 4);
  x->key = calloc(K * D, 4); x->kn = calloc(K * G, 4);
  for (int g = 0; g < G; g++) { B4XG *q = x->g + g; q->s = start[g]; q->n = len[g]; if (q->s < 0 || q->n < 1 || q->s + q->n > D) { fprintf(stderr, "b4x: group %d out of the senses\n", g); exit(2); }
    q->b = 3; q->lthC = q->lthN = logf(x->s.th0 > 1.01f ? x->s.th0 : 1.01f); }
  return x; }
static inline void b4x_free(B4X *x) { if (!x) return; free(x->ms); free(x->vs); free(x->mf); free(x->vf); free(x->snM); free(x->snV); free(x->cM); free(x->cV); free(x->cP); free(x->nc); free(x->key); free(x->kn); free(x); }
// groups from text "start:len,start:len,..." (at most B4X_GMAX); returns how many
static inline int b4x_groups(const char *t, int *start, int *len) { int G = 0; const char *p = t; while (p && *p && G < B4X_GMAX) { char *e; start[G] = (int)strtol(p, &e, 10); if (*e != ':') break; len[G] = (int)strtol(e + 1, &e, 10); G++; p = *e == ',' ? e + 1 : NULL; } return G; }
// An alarm judged: the threshold moves so that the alarms are right a share prec of the way from chance (p0, the same judgement at times
// of no alarm) to always: a sense whose every wander persists (a drifting state) must beat its own chance, not 0.
static inline void b4x_judge(B4X *x, B4XG *q, int kind, int hit) { const float p = q->p0[kind - 1] + (1.f - q->p0[kind - 1]) * x->s.prec; float *l = kind == 1 ? &q->lthC : &q->lthN; *l += hit ? -x->s.eta * (1.f - p) : x->s.eta * p; if (*l < logf(1.5f)) *l = logf(1.5f); if (*l > logf(1000.f)) *l = logf(1000.f); q->nHit[kind - 1] += hit; q->pend = 0; }
// One thought: the senses as given (D numbers).
static inline void b4x_see(B4X *x, const float *obs, const float *err) {
  const int D = x->D, K = x->s.K; const long t = ++x->t; const float eps = 1e-3f; const int NB = x->s.nb;
#define B4X_AS(q) (x->s.slow > 0 ? 1.f / (float)(t < x->s.slow ? t : x->s.slow) : 1.f / (float)(t - (q)->t0 > 1 ? t - (q)->t0 : 1))
  x->alarmG = -1; x->alarmK = 0; float pS = 0, pN = 0, pC = 0;
  // SURPRISE (M3): no predictor of its own. The error is the core's, sense by sense (b4_surprise_each: each sense's squared miss of
  // its change, over its usual change), handed in as err; the group's is its mean, judged against its own usual. err NULL: none (0).
  for (int g = 0; g < x->G; g++) { B4XG *q = x->g + g; float e = 0;
    if (err) { for (int i = q->s; i < q->s + q->n; i++) e += err[i] > 0 ? err[i] : 0.f; e /= (float)q->n; }
    q->e = e; q->S = t > 2 && q->uS > 0 ? e / q->uS : 1.f; if (t > 1) { const float r = 1.f / (float)(4 * B4X_TAU[q->b]), uRate = B4X_AS(q); q->uS = q->uS > 0 ? q->uS + (r > uRate ? r : uRate) * (e - q->uS) : e; } }
  // the long history (before this thought joins it) and the bank of look-backs
  for (int g = 0; g < x->G; g++) { B4XG *q = x->g + g; const float as = B4X_AS(q); float ib[B4X_NBMAX] = {0};
    for (int i = q->s; i < q->s + q->n; i++) { const float v = x->vs[i] + eps; for (int b = 0; b < NB; b++) { const float d = obs[i] - x->mf[(size_t)b * D + i]; ib[b] += d * d / v; } }
    if (t > 1) { int best = 0; for (int b = 0; b < NB; b++) { q->eb[b] += (t <= 2 ? 1.f : as) * (ib[b] / (float)q->n - q->eb[b]); if (t >= B4X_TAU[b] && q->eb[b] < q->eb[best]) best = b; } if (t > x->s.warm / 2) q->b = best; } }
  for (int i = 0; i < D; i++) { if (t == 1) { x->ms[i] = obs[i]; for (int b = 0; b < NB; b++) x->mf[(size_t)b * D + i] = obs[i]; continue; }
    for (int b = 0; b < NB; b++) { const float a = 1.f / (float)B4X_TAU[b], d = obs[i] - x->mf[(size_t)b * D + i]; x->mf[(size_t)b * D + i] += a * d; x->vf[(size_t)b * D + i] = (1.f - a) * (x->vf[(size_t)b * D + i] + a * d * d); } }
  // CHANGE and NOVELTY, each group
  for (int g = 0; g < x->G; g++) { B4XG *q = x->g + g; const int b = q->b; const float as = B4X_AS(q), uRate = as, a = 1.f / (float)B4X_TAU[b], fa = a / (2.f - a), sa = as / (2.f - as); float C = 0, sh = 0;
    const int bv = x->s.vlead && b >= 2 ? b - 2 : b; /* (vlead) the noise is judged at a quarter of the look-back: a noisier sense raises its spread before its mean can stray */
    for (int i = q->s; i < q->s + q->n; i++) { const float mf = x->mf[(size_t)b * D + i], d = mf - x->ms[i]; C += d * d / (x->vf[(size_t)bv * D + i] * fa + x->vs[i] * sa + eps); sh += d * d / (x->vs[i] + eps); }
    C /= (float)q->n; sh /= (float)q->n;
    // novelty: the nearest key in the group's spread
    float *kk = x->key + (size_t)K * q->s, *kn = x->kn + (size_t)K * g; int nb = -1; float dm = 0;
    for (int k = 0; k < q->nk; k++) { float d2 = 0; const float *ky = kk + (size_t)k * q->n; for (int i = 0; i < q->n; i++) { const float d = obs[q->s + i] - ky[i]; d2 += d * d / (x->vs[q->s + i] + eps); } d2 /= (float)q->n; if (nb < 0 || d2 < dm) { dm = d2; nb = k; } }
    for (int k = 0; k < q->nk; k++) kn[k] *= 1.f - (x->s.slow > 0 ? 1.f / (float)x->s.slow : as);
    q->C = t > 2 && q->uC > 0 ? C / q->uC : 1.f; q->N = nb >= 0 && q->uN > 0 ? dm / q->uN : (nb < 0 ? 1e3f : 1.f);
    const int live = t > x->s.warm && q->nU > 16; int made = -1;
    // a pending alarm's judgement
    if (q->pend == 2 && t > q->pA && nb == q->pKey && q->N < expf(q->lthN)) b4x_judge(x, q, 2, 1);
    else if (q->pend && t >= q->pT) { if (q->pend == 1) { float d2 = 0; for (int i = q->s; i < q->s + q->n; i++) { const float d = x->mf[(size_t)b * D + i] - x->snM[i]; d2 += d * d / (x->snV[i] + eps); } d2 /= (float)q->n;
        const int hit = d2 >= 0.5f * q->pD && d2 >= x->s.sig * q->uSh; b4x_judge(x, q, 1, hit); if (hit) { for (int i = q->s; i < q->s + q->n; i++) x->ms[i] = x->mf[(size_t)b * D + i]; q->C = 1.f; q->t0 = t - B4X_TAU[b]; /* the new long history holds the look-back it was started from */ } /* a new regime: its long history starts from here (and this thought's ratio, made against the old one, is void) */ }
      else b4x_judge(x, q, 2, 0); }
    // the control checks (chance): the same judgements from a time of no alarm
    if (q->cC && t >= q->cCT) { float d2 = 0; for (int i = q->s; i < q->s + q->n; i++) { const float d = x->mf[(size_t)b * D + i] - x->cM[i]; d2 += d * d / (x->cV[i] + eps); } d2 /= (float)q->n; q->p0[0] += (1.f / 32.f) * ((d2 >= 0.5f * q->cD && d2 >= x->s.sig * q->uSh ? 1.f : 0.f) - q->p0[0]); q->cC = 0; }
    if (q->cN && t > q->cNA) { float d2 = 0; for (int i = 0; i < q->n; i++) { const float d = obs[q->s + i] - x->cP[q->s + i]; d2 += d * d / (x->vs[q->s + i] + eps); } d2 /= (float)q->n; const int met = nb >= 0 && d2 < dm && q->uN > 0 && d2 / q->uN < expf(q->lthN);
      if (met || t >= q->cNT) { q->p0[1] += (1.f / 32.f) * ((float)met - q->p0[1]); q->cN = 0; } }
    if (live && !q->pend && !q->cC) { q->cC = 1; q->cCT = t + 4 * B4X_TAU[b] + 8; q->cD = sh; for (int i = q->s; i < q->s + q->n; i++) { x->cM[i] = x->ms[i]; x->cV[i] = x->vs[i]; } }
    if (live && !q->pend && !q->cN) { q->cN = 1; q->cNA = t; q->cNT = t + 4 * B4X_TAU[b] + 8; memcpy(x->cP + q->s, obs + q->s, sizeof(float) * (size_t)q->n); }
    // alarms
    if (live && !q->pend && q->C > expf(q->lthC)) { q->pend = 1; q->pA = t; q->pT = t + 4 * B4X_TAU[b] + 8; q->pD = sh; for (int i = q->s; i < q->s + q->n; i++) { x->snM[i] = x->ms[i]; x->snV[i] = x->vs[i]; } q->nAl[0]++; x->alarmG = g; x->alarmK = 1; }
    // NOVELTY must be SEEN TWICE: a novel thought is a candidate; the alarm is the next thought's, if that one is novel too and nearer the
    // candidate than any key (a real new thing lasts; a noise outlier is not met again). The new key is the two's mean.
    else if (live && !q->pend && q->N > expf(q->lthN) && !(q->cand == t - 1 && q->n > 0 && ({ float d2 = 0; for (int i = q->s; i < q->s + q->n; i++) { const float d = obs[i] - x->nc[i]; d2 += d * d / (x->vs[i] + eps); } d2 / (float)q->n < dm; })))
      { q->cand = t; memcpy(x->nc + q->s, obs + q->s, sizeof(float) * (size_t)q->n); }
    else if (live && !q->pend && q->N > expf(q->lthN)) { q->pend = 2; q->pA = t; q->pT = t + 4 * B4X_TAU[b] + 8; q->nAl[1]++; x->alarmG = g; x->alarmK = 2; nb = -1; }
    if ((x->alarmG == g && x->alarmK == 2) || q->nk == 0) { int at = 0; if (q->nk < K) at = q->nk++; else for (int k = 1; k < K; k++) if (kn[k] < kn[at]) at = k; made = at; /* a new key, in place of the least met when all are taken */
      memcpy(kk + (size_t)at * q->n, obs + q->s, sizeof(float) * (size_t)q->n); if (q->pend == 2 && q->cand == t - 1) for (int i = 0; i < q->n; i++) kk[(size_t)at * q->n + i] = 0.5f * (obs[q->s + i] + x->nc[q->s + i]); kn[at] = 1.f; if (q->pend == 2) q->pKey = at; }
    if (made < 0 && nb >= 0) { float r = 1.f / (kn[nb] + 1.f); if (r < 1.f / 256.f) r = 1.f / 256.f; float *ky = kk + (size_t)nb * q->n; for (int i = 0; i < q->n; i++) ky[i] += r * (obs[q->s + i] - ky[i]); kn[nb] += 1.f; }
    if (!q->pend && t > 2) { q->nU++; q->uC = q->uC > 0 ? q->uC + uRate * (C - q->uC) : C; q->uSh = q->uSh > 0 ? q->uSh + uRate * (sh - q->uSh) : sh; if (nb >= 0 && made < 0) q->uN = q->uN > 0 ? q->uN + uRate * (dm - q->uN) : dm; }
    const float s1 = b4x_sq(q->S), n1 = b4x_sq(q->N), c1 = b4x_sq(q->C); if (s1 > pS) pS = s1; if (n1 > pN) pN = n1; if (c1 > pC) pC = c1; }
  // the long history takes this thought in (a group whose change is pending keeps its pre-alarm history: snM holds it)
  if (x->s.slow > 0) { const float as = 1.f / (float)(t < x->s.slow ? t : x->s.slow); for (int i = 0; i < D; i++) { if (t == 1) continue; const float d = obs[i] - x->ms[i]; x->ms[i] += as * d; x->vs[i] = (1.f - as) * (x->vs[i] + as * d * d); } }
  else if (t > 1) for (int g = 0; g < x->G; g++) { const B4XG *q = x->g + g; const float as = B4X_AS(q); for (int i = q->s; i < q->s + q->n; i++) { const float d = obs[i] - x->ms[i]; x->ms[i] += as * d; x->vs[i] = (1.f - as) * (x->vs[i] + as * d * d); } }
#undef B4X_AS
  // ORIENT, the pooled signals, the pressure
  if (x->Og >= 0) x->O *= 1.f - 1.f / (float)(4 * B4X_TAU[x->g[x->Og].b]);
  if (x->alarmG >= 0) { x->O = 1.f; x->Og = x->alarmG; x->nAlarm++; if (x->s.trace) fprintf(stderr, "B4X t %ld ALARM group %d %s (C %.2f N %.2f S %.2f tau %d)\n", t, x->alarmG, x->alarmK == 1 ? "change" : "novelty", (double)x->g[x->alarmG].C, (double)x->g[x->alarmG].N, (double)x->g[x->alarmG].S, B4X_TAU[x->g[x->alarmG].b]); }
  x->pS = pS; x->pN = pN; x->pC = pC; x->press += pS + pN; }
static inline int b4x_nsense(const B4X *x) { return 3 * x->G; }
static inline void b4x_senses(const B4X *x, float *out) { for (int g = 0; g < x->G; g++) { out[3 * g] = b4x_sq(x->g[g].S); out[3 * g + 1] = b4x_sq(x->g[g].N); out[3 * g + 2] = b4x_sq(x->g[g].C); } }
static inline float b4x_pool(const B4X *x, int w) { return w == 0 ? x->pS : w == 1 ? x->pN : w == 2 ? x->pC : x->O; } // 0 surprise, 1 novelty, 2 change, 3 orient
static inline int b4x_orient_group(const B4X *x) { return x->O > 0.05f ? x->Og : -1; }
static inline float b4x_press(B4X *x, int reset) { const float p = x->press; if (reset) x->press = 0; return p; } // sleep pressure since the last sleep
static inline float b4x_mul(const B4X *x) { return 1.f + x->s.kap * x->O; } // the in-life step's multiplier
// ---- S itself -------------------------------------------------------------------------------------------------------------
typedef struct B4QSet { float q; int slots, compat, chg; uint32_t skip; float kap; B4XSet x; } B4QSet;
static inline B4QSet b4q_set_default(void) { B4QSet s; memset(&s, 0, sizeof s); s.q = 10.f; s.slots = 32768; s.chg = 1; s.x = b4x_set_default(); s.x.kap = 0; s.kap = 0; return s; }
// "1" alone: the defaults (no reader). Keys: q, slots, compat, chg, kap (the change alarm reader), and chg's own (prec, th0,
// eta, sig, K, slow, warm, trace, vlead, nb) for its detector. 0 on a key it doesn't know.
static inline int b4q_set_parse(B4QSet *s, const char *t) { if (!t || !*t || (t[0] == '1' && !t[1])) return 1;
  char buf[512]; snprintf(buf, sizeof buf, "%s", t); char *sv = NULL;
  for (char *p = strtok_r(buf, ",", &sv); p; p = strtok_r(NULL, ",", &sv)) { char *e = strchr(p, '='); if (!e) return 0; *e++ = 0; const float v = (float)atof(e);
    if (!strcmp(p, "q")) s->q = v; else if (!strcmp(p, "slots")) s->slots = (int)v; else if (!strcmp(p, "compat")) s->compat = (int)v; else if (!strcmp(p, "chg")) s->chg = (int)v;
    else if (!strcmp(p, "kap")) { s->kap = v; s->x.kap = v; }
    else { char one[64]; snprintf(one, sizeof one, "%s=%s", p, e); if (!b4x_set_parse(&s->x, one)) return 0; } }
  if (s->slots < 16) s->slots = 16; return 1; }
typedef struct B4Q {
  B4QSet s; int D; long t; B4X *x;                    // the change and key-novelty detector (NULL with chg=0)
  int G, gs[B4X_GMAX], gl[B4X_GMAX], *gOf;            // the groups (again here: the count key and the reward share use them with chg=0 too); each sense's group (-1: none)
  uint32_t *tag, *vis; int cur; long nEvict;          // the count table (nov's): key, visits; this thought's slot
  uint8_t *keep; const float *err, *spread;           // senses in the count key; the core's per-sense error and usual change as last handed in
  float *mx, *mxx, *mxr, *mr, *mrr, *rho2, *gRho, *rw; long *nS, gHit[B4X_GMAX]; uint8_t gRew[B4X_GMAX]; long nRew; // the reward share: moments a sense (with the reward's, over the same thoughts); adjusted rho^2 a sense, its group's; weights 1 - share; gRew: share over half (the log only)
} B4Q;
static inline B4Q *b4q_new(const B4QSet *set, int D, int G, const int *start, const int *len) {
  if (D < 1 || G < 0 || G > B4X_GMAX) return NULL; B4Q *q = (B4Q *)calloc(1, sizeof *q); if (!q) return NULL; q->s = *set; q->D = D; q->G = G; q->cur = -1;
  const size_t S = (size_t)q->s.slots, n = (size_t)D; q->tag = calloc(S, 4); q->vis = calloc(S, 4); q->keep = malloc(n); q->gOf = malloc(n * sizeof(int));
  q->mx = calloc(n, 4); q->mxx = calloc(n, 4); q->mxr = calloc(n, 4); q->rho2 = calloc(n, 4); q->gRho = calloc(B4X_GMAX, 4); q->rw = malloc(n * 4); q->mr = calloc(n, 4); q->mrr = calloc(n, 4); q->nS = calloc(n, sizeof(long));
  if (!q->tag || !q->vis || !q->keep || !q->gOf || !q->mx || !q->mxx || !q->mxr || !q->rho2 || !q->gRho || !q->rw || !q->mr || !q->mrr || !q->nS) abort();
  for (int i = 0; i < D; i++) { q->gOf[i] = -1; q->rw[i] = 1.f; q->keep[i] = !(q->s.compat && i < 32 && (q->s.skip >> i & 1)); /* learned: every sense in the key, at its weight */ }
  for (int g = 0; g < G; g++) { q->gs[g] = start[g]; q->gl[g] = len[g]; if (start[g] < 0 || len[g] < 1 || start[g] + len[g] > D) { fprintf(stderr, "b4q: group %d out of the senses\n", g); exit(2); } for (int i = start[g]; i < start[g] + len[g]; i++) q->gOf[i] = g; }
  if (q->s.chg && G > 0) q->x = b4x_new(&q->s.x, D, G, start, len);
  return q; }
static inline void b4q_free(B4Q *q) { if (!q) return; b4x_free(q->x); free(q->tag); free(q->vis); free(q->keep); free(q->gOf); free(q->mx); free(q->mxx); free(q->mxr); free(q->rho2); free(q->gRho); free(q->rw); free(q->mr); free(q->mrr); free(q->nS); free(q); }
// the count key: nov's (brain4_rule.h b4u_key), over the kept senses
static inline uint32_t b4q_key(const B4Q *q, const float *x) { uint32_t h = 2166136261u; for (int i = 0; i < q->D; i++) { if (!q->keep[i]) continue; const int v = (int)lrintf(q->s.compat ? x[i] * q->s.q * 0.5f : x[i] * q->s.q * 0.5f * q->rw[i]); /* learned: each sense at its weight (the reward share coarsens it away) */ h = (h ^ (uint32_t)(v + 1000)) * 16777619u; h ^= h >> 13; } return h | 1u; }
// The reward share (learned mode): per sense the correlation of its value with the world's reward this thought, over all the thoughts
// since its group's last confirmed lasting change (the detector chooses how far back; no detector: the whole of S's life), as
// adjusted rho^2 (1 - (1 - r^2)(n - 1)/(n - 2): a few thoughts cannot fake a share; no warm-up). A group's share is the largest of its
// senses'; each sense's weight is 1 - its group's share (key and readers). No threshold decides anything (gRew only labels the log).
static inline void b4q_reward(B4Q *q, const float *x, float r) { q->nRew++;
  if (q->x) for (int g = 0; g < q->G; g++) if (q->x->g[g].nHit[0] != q->gHit[g]) { q->gHit[g] = q->x->g[g].nHit[0]; for (int i = q->gs[g]; i < q->gs[g] + q->gl[g]; i++) q->nS[i] = 0; }
  for (int i = 0; i < q->D; i++) { const long n = ++q->nS[i]; const float a = 1.f / (float)n;
    q->mr[i] += a * (r - q->mr[i]); q->mrr[i] += a * (r * r - q->mrr[i]); q->mx[i] += a * (x[i] - q->mx[i]); q->mxx[i] += a * (x[i] * x[i] - q->mxx[i]); q->mxr[i] += a * (x[i] * r - q->mxr[i]);
    const float vr = q->mrr[i] - q->mr[i] * q->mr[i], vx = q->mxx[i] - q->mx[i] * q->mx[i], c = q->mxr[i] - q->mx[i] * q->mr[i];
    float r2 = vx > 1e-8f && vr > 1e-8f ? c * c / (vx * vr) : 0.f; if (r2 > 1.f) r2 = 1.f;
    r2 = n > 2 ? 1.f - (1.f - r2) * (float)(n - 1) / (float)(n - 2) : 0.f; q->rho2[i] = r2 > 0 ? r2 : 0.f; }
  for (int g = 0; g < q->G; g++) { float m = 0; for (int i = q->gs[g]; i < q->gs[g] + q->gl[g]; i++) if (q->rho2[i] > m) m = q->rho2[i]; q->gRho[g] = m; q->gRew[g] = m > 0.5f; }
  for (int i = 0; i < q->D; i++) { const int g = q->gOf[i]; q->rw[i] = 1.f - (g >= 0 ? q->gRho[g] : q->rho2[i]); } }
// One thought: x what the mind is fed (D numbers), r the world's reward it is fed with, err/spread the core's per-sense error and usual
// change (NULL outside a core). Call before any reader reads this thought.
static inline void b4q_see(B4Q *q, const float *x, float r, const float *err, const float *spread) { q->t++; q->err = err; q->spread = spread;
  if (!q->s.compat) b4q_reward(q, x, r);
  const uint32_t key = b4q_key(q, x); const int i = (int)((key >> 1) % (uint32_t)q->s.slots);
  if (q->tag[i] != key) { if (q->tag[i]) q->nEvict++; q->tag[i] = key; q->vis[i] = 0; }
  if (q->vis[i] < 0xFFFFFFFFu) q->vis[i]++; q->cur = i;
  if (q->x) b4x_see(q->x, x, err); }
static inline void b4q_reset(B4Q *q) { const size_t S = (size_t)q->s.slots; memset(q->tag, 0, 4 * S); memset(q->vis, 0, 4 * S); q->cur = -1; } // a new life of the same frame: the counts start again (the detector and the reward share keep what they learned)
static inline uint32_t b4q_count(const B4Q *q) { return q->cur >= 0 ? q->vis[q->cur] : 0; }
static inline float b4q_weight(const B4Q *q, int i) { return q->s.compat ? 1.f : q->rw[i]; }        // a reader's weight for sense i: the share of it that is not the reward
static inline int b4q_skip(const B4Q *q, int i) { return q->s.compat ? (i < 32 && (q->s.skip >> i & 1)) : 0; } // compat: the caller's hand mask
static inline float b4q_mul(const B4Q *q) { return q->x ? b4x_mul(q->x) : 1.f; }                  // the change alarm reader: the in-life step's multiplier
// The gym frame's groups (gym.h layout; the bias left out): GO, cues, felt reward, food way, place, touch, danger, gate, objects, lever,
// demo; with more inputs than the frame (the sense loop's slots) they are one more group. Returns G.
static inline int b4q_gym_groups(int ni, int nobs, int *st, int *ln) { const int G = b4x_groups("1:1,2:4,6:2,8:2,10:2,12:1,13:2,15:1,16:4,20:2,22:2", st, ln); if (ni > nobs && G < B4X_GMAX) { st[G] = nobs; ln[G] = ni - nobs; return G + 1; } return G; }
#pragma GCC diagnostic pop
#endif
