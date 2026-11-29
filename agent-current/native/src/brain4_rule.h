// libbrain4's rules of thumb (native/findings/brain_rules.md; generic, header only, off unless asked). A small layer beside the mind,
// in the manner of brain4_fmem.h: nothing of any task is in it, no sense is named, no link of the mind is touched. It sees what the mind
// senses and what it is brought, keeps a table keyed by what is sensed (every sense but those the caller leaves out, each rounded to steps
// of 2/q), and gives the mind, beside its reward:
//   nov   novelty: nov / sqrt(times this key was sensed).                              (Strehl & Littman 2008; Bellemare et al. 2016)
// The other rules it held (ws win-stay, ls lose-shift, try, step stepping stones, lp learning progress, cost effort, surp the step
// following surprise; with mix, tell, hold and their numbers) were removed in the 2026-11-25 cleanup (native/findings/brain_v4_clean.md):
// none was on in any line, none won. nov is the one the site demo uses (nov=0.1 beside the full brain). A settings text that names a
// removed one at its old value is taken (old scripts), at any other value refused. With nov at 0 the reward passes to the last bit.
//   B4U *u = b4u_new(obs_dim, act_dim, set); each thought: r = b4u_feel(u, obs, reward_of_last_act, 0); act = mind(obs, r); b4u_sent(u, act).
#ifndef BRAIN4_RULE_H
#define BRAIN4_RULE_H
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "brain4_surp.h"
typedef struct B4USet { float q, nov; int slots; uint32_t skip; float pl, nv, zP, zN, s0, hF, hS; int nF, nS; float cp, dh, tau, nb; int cap, ev, ps; float ch, rk, lw; } B4USet; // pl..nS: play by progress; cp..cap: play by correct prediction, with boredom (below)
typedef struct B4U { B4USet s; int ni, no; uint32_t *tag, *vis; int have, cur; long t, nEvict; double shaped;
  uint32_t *ptag, *pn; float *pF, *pS, *pX, *pV; int k1, k2; long pt, gN, nPaid, nSamp; double gSum, sumLp, sumGate; float rf, rs, rv, asp, need, needIn, gate, bonus, lpn; float *pB; uint32_t *pT; float *pD, *xp; float bAvg, maxPain, cpc; double sumC, sumBored, dSum; long dN; float *qE, *qD, *qB; const float *eIn, *vIn; float cr; float *wV, *wC, wt; int wR[32], wH, wL; double sumW; long nW; B4Q *ss; /* (M3) S, the one per-sense surprise source, when attached (b4u_attach): the count table, the per-sense error and the weights are its; */ /* (lw) the world's own value of each situation, what acting there has cost, the weight of the last pay; the situations just passed */ } B4U; // (ps) by (situation, act) and sense: the error's and the change's fast average, the boredom; the mind's error sense by sense and each sense's usual change, as last handed over (b4u_each) // (cp) the boredom of each (situation, act) and when it was last paid; the boredom met, its fast average; the largest pain felt // (play) the table by situation and leading act: tag, samples, the error's fast and slow average, its last value, its jitter; k1, k2: the places of the last act and of the one before; the outcome's fast and slow average, spread and aspiration
static inline B4USet b4u_set_default(void) { B4USet s; memset(&s, 0, sizeof s); s.q = 10.f; s.slots = 32768; s.zP = 2.f; s.zN = 2.f; s.s0 = 0.05f; s.hF = 32.f; s.hS = 1024.f; s.nF = 4; s.nS = 16; s.dh = 0.1f; s.tau = 3000.f; s.rk = 1.f; return s; }
static inline int b4u_set_parse(B4USet *s, const char *t) {
  static const struct { const char *k; float v; } gone[] = {{"ws", 0}, {"ls", 0}, {"try", 0}, {"step", 0}, {"lp", 0}, {"cost", 0}, {"surp", 0}, {"wsN", 3}, {"lsN", 1}, {"rate", 1}, {"lam", 0.7f}, {"beta", 0.3f},
    {"still", 0.2f}, {"stepA", 0.2f}, {"stepG", 0.95f}, {"stepL", 0.8f}, {"surpMax", 3}, {"surpF", 0.05f}, {"surpS", 0.0005f}, {"near", 1}, {"keep", 0.9995f}, {"tell", 0}, {"hold", 256}, {"surpLo", 0}, {"mix", 2}, {NULL, 0}};
  while (t && *t) { const char *eq = strchr(t, '='); if (!eq) return 0; char nm[16] = {0}; if (eq - t > 15) return 0; memcpy(nm, t, (size_t)(eq - t)); const char *v = eq + 1; const float x = (float)atof(v);
    if (!strcmp(nm, "q")) s->q = x; else if (!strcmp(nm, "nov")) s->nov = x; else if (!strcmp(nm, "slots")) s->slots = atoi(v);
    else if (!strcmp(nm, "pl")) s->pl = x; else if (!strcmp(nm, "nv")) s->nv = x; else if (!strcmp(nm, "zP")) s->zP = x; else if (!strcmp(nm, "zN")) s->zN = x; else if (!strcmp(nm, "s0")) s->s0 = x;
    else if (!strcmp(nm, "cp")) s->cp = x; else if (!strcmp(nm, "dh")) s->dh = x; else if (!strcmp(nm, "tau")) s->tau = x < 1 ? 1 : x; else if (!strcmp(nm, "nb")) s->nb = x; else if (!strcmp(nm, "cap")) s->cap = atoi(v); else if (!strcmp(nm, "ev")) s->ev = atoi(v); else if (!strcmp(nm, "ps")) s->ps = atoi(v); else if (!strcmp(nm, "ch")) s->ch = x; else if (!strcmp(nm, "rk")) s->rk = x; else if (!strcmp(nm, "lw")) s->lw = x < 0 ? 0 : x;
    else if (!strcmp(nm, "hF")) s->hF = x < 2 ? 2 : x; else if (!strcmp(nm, "hS")) s->hS = x < 2 ? 2 : x; else if (!strcmp(nm, "nF")) s->nF = atoi(v) < 1 ? 1 : atoi(v); else if (!strcmp(nm, "nS")) s->nS = atoi(v) < 2 ? 2 : atoi(v);
    else { int hit = 0; for (int i = 0; gone[i].k; i++) if (!strcmp(nm, gone[i].k)) { if (x != gone[i].v) { fprintf(stderr, "brain v4 rules: %s was removed in the 2026-11-25 cleanup (native/findings/brain_v4_clean.md)\n", nm); return 0; } hit = 1; } if (!hit) return 0; }
    t = strchr(v, ','); if (t) t++; }
  return 1; }
static inline void b4u_reset(B4U *u) { const size_t S = (size_t)u->s.slots; if (!u->ss) { memset(u->tag, 0, 4 * S); memset(u->vis, 0, 4 * S); } u->have = 0; u->cur = -1; u->t = 0; u->nEvict = 0; u->shaped = 0;
  if (u->ptag) { memset(u->ptag, 0, 4 * S); memset(u->pn, 0, 4 * S); memset(u->pF, 0, 4 * S); memset(u->pS, 0, 4 * S); memset(u->pX, 0, 4 * S); memset(u->pV, 0, 4 * S); }
  if (u->pB) { memset(u->pB, 0, 4 * S); memset(u->pT, 0, 4 * S); } u->bAvg = u->maxPain = u->cpc = 0; u->sumC = u->sumBored = 0; u->dSum = 0; u->dN = 0; if (u->pD) memset(u->pD, 0, 4 * S); if (u->xp) memset(u->xp, 0, 4 * (size_t)u->ni); if (u->qE) { const size_t Q = S * (size_t)u->ni; memset(u->qE, 0, 4 * Q); memset(u->qD, 0, 4 * Q); memset(u->qB, 0, 4 * Q); } u->eIn = u->vIn = NULL; if (u->wV) { memset(u->wV, 0, 4 * S); memset(u->wC, 0, 4 * S); } u->wt = 1.f; u->wH = u->wL = 0; u->sumW = 0; u->nW = 0;
  u->k1 = u->k2 = -1; u->pt = u->gN = u->nPaid = u->nSamp = 0; u->gSum = u->sumLp = u->sumGate = 0; u->rf = u->rs = u->rv = u->asp = u->need = 0; u->needIn = -1.f; u->gate = 1.f; u->bonus = u->lpn = 0; }
static inline B4U *b4u_new(int ni, int no, B4USet s) { B4U *u = calloc(1, sizeof *u); if (!u) return NULL; if (s.slots < 16) s.slots = 16; u->s = s; u->ni = ni; u->no = no; const size_t S = (size_t)s.slots;
  u->tag = malloc(4 * S); u->vis = malloc(4 * S); if (!u->tag || !u->vis) abort();
  if (s.pl != 0 || s.cp != 0) { u->ptag = malloc(4 * S); u->pn = malloc(4 * S); u->pF = malloc(4 * S); u->pS = malloc(4 * S); u->pX = malloc(4 * S); u->pV = malloc(4 * S); if (!u->ptag || !u->pn || !u->pF || !u->pS || !u->pX || !u->pV) abort(); }
  if (s.cp != 0) { u->pB = malloc(4 * S); u->pT = malloc(4 * S); if (!u->pB || !u->pT) abort(); if (s.ev || s.ps) { u->xp = malloc(4 * (size_t)(ni > 0 ? ni : 1)); if (!u->xp) abort(); } if (s.ev && !s.ps) { u->pD = malloc(4 * S); if (!u->pD) abort(); }
    if (s.ps) { const size_t Q = S * (size_t)(ni > 0 ? ni : 1); u->qE = malloc(4 * Q); u->qD = malloc(4 * Q); u->qB = malloc(4 * Q); if (!u->qE || !u->qD || !u->qB) abort(); if (s.lw > 0) { u->wV = malloc(4 * S); u->wC = malloc(4 * S); if (!u->wV || !u->wC) abort(); } } }
  b4u_reset(u); return u; }
static inline void b4u_free(B4U *u) { if (!u) return; if (!u->ss) { free(u->tag); free(u->vis); } free(u->ptag); free(u->pn); free(u->pF); free(u->pS); free(u->pX); free(u->pV); free(u->pB); free(u->pT); free(u->pD); free(u->xp); free(u->qE); free(u->qD); free(u->qB); free(u->wV); free(u->wC); free(u); }
static inline uint32_t b4u_key(const B4U *u, const float *x) { uint32_t h = 2166136261u; for (int i = 0; i < u->ni; i++) { if (i < 32 && (u->s.skip >> i & 1)) continue; const int v = (int)lrintf(x[i] * u->s.q * 0.5f); h = (h ^ (uint32_t)(v + 1000)) * 16777619u; h ^= h >> 13; } return h | 1u; }
static inline int b4u_slot(B4U *u, uint32_t key, int make) { const int i = (int)((key >> 1) % (uint32_t)u->s.slots); // (B3: the key is odd; its other bits pick the slot)
  if (u->tag[i] == key) return i;
  if (!make) return -1; if (u->tag[i]) u->nEvict++; u->tag[i] = key; u->vis[i] = 0; if (u->wV) { u->wV[i] = 0; u->wC[i] = 0; } return i; }
// (M3) Attach S (brain4_surp.h): the layer then reads S's count table (S counted this thought in b4q_see, called before b4u_feel*),
// S's per-sense error and usual change (play ps), and S's learned weight of each sense (the share that is not the reward) in place of
// the hand mask skip. With S's compat=1 (bit checks) S keeps the caller's skip and weights 1: every bit as without S. S must count with
// the layer's q and slots; lw (its own per-slot values) is not carried. Returns 0 if they don't fit.
static inline int b4u_attach(B4U *u, B4Q *q) { if (!q || q->s.slots != u->s.slots || q->s.q != u->s.q || q->D != u->ni || u->s.lw > 0 || (q->s.compat && q->s.skip != u->s.skip)) return 0;
  free(u->tag); free(u->vis); u->tag = q->tag; u->vis = q->vis; u->ss = q; return 1; }
static inline int b4u_skipq(const B4U *u, int q) { return u->ss ? b4q_skip(u->ss, q) : (q < 32 && (u->s.skip >> q & 1)); }
static inline float b4u_wq(const B4U *u, int q) { return u->ss ? b4q_weight(u->ss, q) : 1.f; }
static inline int b4u_visit(B4U *u, const float *x) { if (u->ss) { u->nEvict = u->ss->nEvict; return u->ss->cur; } const int i = b4u_slot(u, b4u_key(u, x), 1); if (u->vis[i] < 0xFFFFFFFFu) u->vis[i]++; return i; }
// Before the mind's thought: returns the reward the mind is to be given. perr: not read (it fed the removed lp).
static inline float b4u_feel(B4U *u, const float *x, float rew, float perr) { (void)perr; float r = rew;
  if (u->s.nov == 0) { u->have = 1; return r; }
  const int i = b4u_visit(u, x);
  r += u->s.nov / sqrtf((float)u->vis[i]);
  u->cur = i; u->shaped += (double)(r - rew); u->have = 1; return r; }
// Play (pl over 0; native/findings/brain_v4_play.md): learning progress as an intrinsic reward, gated by need, in the table nov keeps.
//   Progress: at each (situation, leading act) the mind's own error predicting its senses (b4_surprise, its root) is kept as a fast
//     and a slow average over its last nF and nS samples there, with its jitter. Progress is the slow average minus the fast one,
//     less zP of that difference's own chance spread, over the mean error of the whole life, 0..1. A mastered place (no error left
//     to fall) and noise (an error that stays) pay nothing, and one lucky fall pays nothing. (The lp removed on 2026-11-25 paid
//     every fall of the error since the last visit, with no test against chance and no gate: it paid noise and pulled a busy
//     body off its course.)
//   Gated by need: the outcome's fast average (hF thoughts) against the mind's aspiration (the best level its slow average, hS,
//     has held; it falls slowly toward what it gets), as frustration measures its shortfall (brain4_frus.h). need = (that
//     shortfall's z - 2) over zN, 0..1 (b4u_need: a body that knows its need gives it, and the larger counts). Fed and safe: need 0.
//   nv: a share of novelty in the same drive, nv / sqrt(times this situation was sensed) (nov's rule; 0, the default: none).
//   bonus = pl * max(the outcome's spread, s0) * (1 - need) * (progress + novelty). Felt only: added to what the mind is told.
// perr: the mind's error predicting its senses (b4_surprise); fresh: 1 if the mind's last thought was a learning step (perr is then
// new, and is the error of the act before the last one: the thought it learned on). Call b4u_sent after each act.
static inline void b4u_need(B4U *u, float need) { u->needIn = need; } // under 0: none
static inline int b4u_pslot(B4U *u, uint32_t key) { const int i = (int)((key >> 1) % (uint32_t)u->s.slots); if (u->ptag[i] != key) { u->ptag[i] = key; u->pn[i] = 0; u->pF[i] = u->pS[i] = u->pX[i] = u->pV[i] = 0; if (u->pB) { u->pB[i] = 0; u->pT[i] = 0; } if (u->pD) u->pD[i] = 0; if (u->qE) { const size_t o = (size_t)i * (size_t)u->ni, n = 4 * (size_t)u->ni; memset(u->qE + o, 0, n); memset(u->qD + o, 0, n); memset(u->qB + o, 0, n); } } return i; }
static inline void b4u_play_sample(B4U *u, int k, float x) { const float n = (float)(++u->pn[k]), aF = 1.f / (n < (float)u->s.nF ? n : (float)u->s.nF), aS = 1.f / (n < (float)u->s.nS ? n : (float)u->s.nS);
  if (u->pn[k] > 1) { const float d = x - u->pX[k], j = 0.5f * d * d; u->pV[k] += (u->pn[k] == 2 ? 1.f : aS) * (j - u->pV[k]); }
  u->pF[k] += aF * (x - u->pF[k]); u->pS[k] += aS * (x - u->pS[k]); u->pX[k] = x; u->gN++; u->gSum += (double)x; u->nSamp++; }
static inline float b4u_play_lp(const B4U *u, int k) { if (k < 0 || u->pn[k] <= (uint32_t)u->s.nF || u->gN < 1) return 0.f; const float aF = 1.f / (float)u->s.nF, aS = 1.f / (float)u->s.nS;
  const float p = u->pS[k] - u->pF[k] - u->s.zP * sqrtf(u->pV[k] * (aF / (2.f - aF) + aS / (2.f - aS))); if (p <= 0) return 0.f; const float g = (float)(u->gSum / (double)u->gN) + 1e-6f; return p > g ? 1.f : p / g; }
// Play by correct prediction (cp over 0; the user's form, 2026-11-26; brain_v4_play.md s.11): always on, no need gate.
//   Each (situation, leading act) keeps the fast average of the mind's own error predicting its senses there (pl's table). How
//     right the mind is there: c = 1 - that error over the mean error of the whole life, 0..1 (a place it predicts as well as
//     its average pays nothing; noise, whose error stays high, pays nothing). Being there pays c, without waiting for the error
//     to fall: a slow learner is paid as soon as it predicts better than its average.
//   Boredom (habituation): each paid visit makes that (situation, act) more boring, b += dh * c * (1 - b); b fades back with
//     time tau (thoughts) while it is not visited (frustration's vT visit fade). The pay is c * (1 - b): the same right
//     prediction, again and again, pays less and less.
//   Bored everywhere, a pull to something new: the fast average of the boredom met (hF thoughts) times nb over sqrt(the visits of
//     this situation) (nov's count). Boredom lowers only this bonus; the world's own reward is never touched, so a habit that
//     still pays keeps its pull.
//   ev=1: how right counts only as far as something happened: c is weighted by the size of the change of the senses after that
//     act there (its fast average, against the mean change of the life, at most 1). Predicting that nothing happens is not paid.
//   bonus = cp * S * (c * (1 - b) + nb * boredom / sqrt(visits)); S = s0, or with cap=1 the largest pain the mind has felt
//     (so the bonus at cp under 1 can never outbid the worst it has known). Felt only.
// ps=1 (2026-11-26, s.16): the same rule sense by sense. The one averaged error cannot say WHICH change was predicted, so each
//   (situation, leading act) keeps, for every sense, the fast average of the mind's miss on that sense (b4_surprise_each, the
//   per-sense errors the core already works out for its own learning) and of that sense's change there, both in units of the
//   sense's usual change (b4_sense_spread), and a boredom of its own. How right, for one sense: c = 1 - miss / change, 0..1 (the
//   share of what happened to it that the mind foresaw). It counts as far as that sense changed: w = its change there, at most 1
//   (ev's rule, per sense). pay = sum of w * c * (1 - b) over the senses, over the larger of sum of w and 1. Each sense bores
//   alone, b += dh * w * c * (1 - b), and fades back with tau: the mind is paid, and gets bored, per feature it predicts.
//   rk (1): c = 1 - rk * miss / change. At 2 a prediction counts as right only when it is nearer to what happened than to nothing
//   happening (a half-right guess, such as "the light that is on will go off" at a toy that jumps at random, pays nothing).
//   Before each b4u_feel2: b4u_each(u, b4_surprise_each(mind), b4_sense_spread(mind)). ev is implied; nb, cap, s0 as above.
// lw over 0 (ps=1 only; 2026-11-26, s.25): LEARN WHY, for play itself. Play stays always on and is never gated by need; it learns
//   WHERE it costs. The layer keeps the world's own value of each situation (the world's reward only, never the pay; the reach of
//   hF thoughts; learned from what follows, the last 32 situations sharing each surprise). After each act: was what followed it
//   less than that situation usually brings? That shortfall (0 when it was not less) is kept per SITUATION as its cost C: learned
//   fast (over nF visits), forgotten slowly (over hS visits). The pay of every act taken there weighs 1 / (1 + lw * C / S), S the
//   pay's own scale (s0, or the largest pain with cap), and bores by the weighed pay only. The whole situation and not the one
//   act: the smoke (s.25.4) showed that the harm on a long path is the pay of the PATH's own acts fading with boredom, not only
//   the lure of the other acts. Nothing is ever added to or taken from the world's reward; a situation where no act was ever
//   followed by less than expected keeps its whole pay. (Human basis: the child who was burnt still plays, but not at the
//   stove: an outcome-specific, place-specific devaluation of the lure, not a lower drive.) lw at 0: nothing is made, every bit as before.
static inline void b4u_each(B4U *u, const float *err, const float *spread) { u->eIn = err; u->vIn = spread; }
static inline float b4u_feel_ps(B4U *u, const float *x, float rew, float perr, int fresh) { if (u->ss) { u->eIn = u->ss->err; u->vIn = u->ss->spread; } /* (M3) S's, as handed in this thought */
  const float ft = (float)(++u->pt), aF = 1.f / (ft < u->s.hF ? ft : u->s.hF); const int ni = u->ni; const float rF = 1.f / (float)u->s.nF;
  if (-rew > u->maxPain) u->maxPain = -rew; u->need = 0; u->gate = 1.f;
  if (fresh && u->k2 >= 0) { b4u_play_sample(u, u->k2, sqrtf(perr > 0 ? perr : 0.f)); if (u->eIn) { float *E = u->qE + (size_t)u->k2 * (size_t)ni; const float a = u->pn[u->k2] <= 1 ? 1.f : rF; for (int q = 0; q < ni; q++) E[q] += a * (sqrtf(u->eIn[q] > 0 ? u->eIn[q] : 0.f) - E[q]); } }
  const int i = b4u_visit(u, x);
  float c = 0, b = 0, pay = 0, wt = 1.f; const int k = u->k1;
  if (u->wV) { const float g = 1.f - 1.f / u->s.hF; /* (lw) the world's own reward only: was what followed that act less than this situation usually brings? */
    if (k >= 0 && u->cur >= 0) { const float d = rew + g * u->wV[i] - u->wV[u->cur], cost = d < 0 ? -d : 0.f; float *C = u->wC + u->cur; *C += (cost > *C ? rF : 1.f / u->s.hS) * (cost - *C); /* quick to learn that it cost there, slow to forget */
      float e = rF; for (int n = 0; n < u->wL; n++) { u->wV[u->wR[(u->wH - 1 - n) & 31]] += e * d; e *= 0.9f * g; }
      wt = 1.f / (1.f + u->s.lw * *C / (u->s.cap ? u->maxPain + 1e-6f : u->s.s0)); }
    u->wR[u->wH & 31] = i; u->wH = (u->wH + 1) & 31; if (u->wL < 32) u->wL++; }
  u->wt = wt;
  if (k >= 0) { float *E = u->qE + (size_t)k * (size_t)ni, *D = u->qD + (size_t)k * (size_t)ni, *B = u->qB + (size_t)k * (size_t)ni; const float aD = u->pn[k] < 1 ? 1.f : rF, fade = expf(-(float)((uint32_t)u->pt - u->pT[k]) / u->s.tau); float sw = 0, swc = 0, sb = 0;
    for (int q = 0; q < ni; q++) { if (b4u_skipq(u, q)) continue; const float d = fabsf(x[q] - u->xp[q]) / (u->vIn ? sqrtf((u->vIn[q] > 0 ? u->vIn[q] : 0.f) + 0.01f) : 1.f); D[q] += aD * (d - D[q]); u->dSum += (double)d; float bq = B[q] * fade;
      if (u->pn[k] >= 1 && D[q] > 1e-6f) { float cq = 1.f - u->s.rk * E[q] / D[q]; cq = cq < 0 ? 0.f : cq > 1.f ? 1.f : cq; const float w = (D[q] > 1.f ? 1.f : D[q]) * b4u_wq(u, q); sw += w; swc += w * cq; sb += w * cq * bq; pay += wt * w * cq * (1.f - bq); bq += u->s.dh * wt * w * cq * (1.f - bq); }
      B[q] = bq; }
    u->dN++; u->pT[k] = (uint32_t)u->pt; const float z = sw > 1.f ? sw : 1.f; pay /= z; c = swc / z; b = swc > 0 ? sb / swc : 0.f; if (swc > 0) { u->sumW += (double)wt; u->nW++; } }
  memcpy(u->xp, x, 4 * (size_t)ni);
  u->bAvg += aF * (b - u->bAvg); u->cpc = pay; u->cr = c; /* cr: how right, before boredom */
  const float S = u->s.cap ? u->maxPain : u->s.s0, nvl = u->s.nb * u->bAvg / sqrtf((float)u->vis[i]);
  u->bonus = u->s.cp * S * (u->cpc + nvl); u->lpn = u->cpc;
  u->sumC += (double)c; u->sumBored += (double)b; u->sumLp += (double)u->cpc; u->sumGate += 1.0; if (u->cpc > 0) u->nPaid++;
  if (u->s.ch > 0) { u->cur = i; u->have = 1; u->k2 = u->k1; u->k1 = -1; return rew; } /* (ch) the pay is not felt: it only leans the choice (b4u_bias) */
  u->cur = i; u->shaped += (double)u->bonus; u->have = 1; u->k2 = u->k1; u->k1 = -1; return rew + u->bonus; }
// ch over 0 (ps=1 only; s.16.3): the pay never enters the reward the mind learns from (the frustration line found a felt bonus
//   in the raised mind's values: brain_v4_frus.md s.7.9). Instead, after b4u_feel2 and the mind's thought, b4u_bias gives for
//   each act (as the leading output) what it would pay here now, cp * pay, 0..1; the caller adds ch times it to the mind's
//   outputs before the act is read, and tells b4u_sent the outputs so leaned. Nothing is changed by the asking.
static inline void b4u_bias(const B4U *u, float *bias) { for (int j = 0; j < u->no; j++) bias[j] = 0; if (!u->qE || u->cur < 0) return; const int ni = u->ni;
  for (int j = 0; j < u->no; j++) { const uint32_t key = ((u->tag[u->cur] ^ (uint32_t)(j + 1) * 2654435761u) * 16777619u) | 1u; const int k = (int)((key >> 1) % (uint32_t)u->s.slots); if (u->ptag[k] != key || u->pn[k] < 1) continue;
    const float *E = u->qE + (size_t)k * (size_t)ni, *D = u->qD + (size_t)k * (size_t)ni, *B = u->qB + (size_t)k * (size_t)ni; const float fade = expf(-(float)((uint32_t)u->pt - u->pT[k]) / u->s.tau); float sw = 0, pay = 0;
    for (int q = 0; q < ni; q++) { if (b4u_skipq(u, q) || D[q] <= 1e-6f) continue; float cq = 1.f - u->s.rk * E[q] / D[q]; cq = cq < 0 ? 0.f : cq > 1.f ? 1.f : cq; const float w = (D[q] > 1.f ? 1.f : D[q]) * b4u_wq(u, q); sw += w; pay += w * cq * (1.f - B[q] * fade); }
    bias[j] = u->s.cp * pay / (sw > 1.f ? sw : 1.f); } }
static inline float b4u_feel_cp(B4U *u, const float *x, float rew, float perr, int fresh) {
  if (u->qE) return b4u_feel_ps(u, x, rew, perr, fresh);
  const float ft = (float)(++u->pt), aF = 1.f / (ft < u->s.hF ? ft : u->s.hF);
  if (-rew > u->maxPain) u->maxPain = -rew; u->need = 0; u->gate = 1.f;
  if (fresh && u->k2 >= 0) b4u_play_sample(u, u->k2, sqrtf(perr > 0 ? perr : 0.f));
  const int i = b4u_visit(u, x);
  float c = 0, b = 0; const int k = u->k1;
  if (u->pD) { float d = 0; for (int q = 0; q < u->ni; q++) { if (b4u_skipq(u, q)) continue; d += fabsf(x[q] - u->xp[q]); } memcpy(u->xp, x, 4 * (size_t)u->ni);
    if (k >= 0) { u->pD[k] += (u->pn[k] < 1 ? 1.f : 1.f / (float)u->s.nF) * (d - u->pD[k]); u->dSum += (double)d; u->dN++; } }
  if (k >= 0 && u->pn[k] >= 1 && u->gN > 0) { const float g = (float)(u->gSum / (double)u->gN) + 1e-6f; c = 1.f - u->pF[k] / g; c = c < 0 ? 0.f : c > 1.f ? 1.f : c;
    if (u->pD) { const float e = u->pD[k] / ((float)(u->dSum / (double)(u->dN ? u->dN : 1)) + 1e-6f); c *= e > 1.f ? 1.f : e; }
    b = u->pB[k] * expf(-(float)((uint32_t)u->pt - u->pT[k]) / u->s.tau); u->pB[k] = b + u->s.dh * c * (1.f - b); u->pT[k] = (uint32_t)u->pt; }
  u->bAvg += aF * (b - u->bAvg); u->cpc = c * (1.f - b);
  const float S = u->s.cap ? u->maxPain : u->s.s0, nvl = u->s.nb * u->bAvg / sqrtf((float)u->vis[i]);
  u->bonus = u->s.cp * S * (u->cpc + nvl); u->lpn = u->cpc;
  u->sumC += (double)c; u->sumBored += (double)b; u->sumLp += (double)u->cpc; u->sumGate += 1.0; if (u->cpc > 0) u->nPaid++;
  u->cur = i; u->shaped += (double)u->bonus; u->have = 1; u->k2 = u->k1; u->k1 = -1; return rew + u->bonus; }
static inline float b4u_feel2(B4U *u, const float *x, float rew, float perr, int fresh) {
  if (u->s.cp != 0) return b4u_feel_cp(u, x, rew, perr, fresh);
  if (u->s.pl == 0) return b4u_feel(u, x, rew, perr);
  const float ft = (float)(++u->pt), aF = 1.f / (ft < u->s.hF ? ft : u->s.hF), aS = 1.f / (ft < u->s.hS ? ft : u->s.hS);
  u->rf += aF * (rew - u->rf); { const float d = rew - u->rs; u->rs += aS * d; u->rv += aS * (d * (rew - u->rs) - u->rv); }
  if (ft <= u->s.hS || u->rs > u->asp) u->asp = u->rs; else u->asp += (u->rs - u->asp) / (20.f * u->s.hS);
  { const float se = sqrtf((u->rv > 0 ? u->rv : 0) * aF / (2.f - aF)) + 1e-3f + 0.1f * fabsf(u->asp); float nd = u->s.zN > 0 ? ((u->asp - u->rf) / se - 2.f) / u->s.zN : 0.f; /* a shortfall counts from 2 of its chance spreads on: the fast average is under the aspiration by 1 or 2 of them half the time by chance alone */ nd = nd < 0 ? 0.f : nd > 1.f ? 1.f : nd; if (u->needIn > nd) nd = u->needIn > 1.f ? 1.f : u->needIn; u->need = nd; u->gate = 1.f - nd; }
  if (fresh && u->k2 >= 0) b4u_play_sample(u, u->k2, sqrtf(perr > 0 ? perr : 0.f));
  const int i = b4u_visit(u, x);
  u->lpn = b4u_play_lp(u, u->k1); const float nvl = u->s.nv / sqrtf((float)u->vis[i]), sc = sqrtf(u->rv > 0 ? u->rv : 0);
  u->bonus = u->s.pl * (sc > u->s.s0 ? sc : u->s.s0) * u->gate * (u->lpn + nvl);
  u->sumLp += (double)(u->gate * u->lpn); u->sumGate += (double)u->gate; if (u->gate * u->lpn > 0) u->nPaid++;
  u->cur = i; u->shaped += (double)u->bonus; u->have = 1; u->k2 = u->k1; u->k1 = -1; return rew + u->bonus; }
// The act the world was given (after anything else beside the mind has had its say).
static inline void b4u_sent(B4U *u, const float *a) { u->t++; if ((u->s.pl != 0 || u->s.cp != 0) && a && u->cur >= 0) { int j = 0; for (int q = 1; q < u->no; q++) if (a[q] > a[j]) j = q; u->k1 = b4u_pslot(u, ((u->tag[u->cur] ^ (uint32_t)(j + 1) * 2654435761u) * 16777619u) | 1u); } }
static inline void b4u_play_end(B4U *u) { u->k1 = u->k2 = -1; u->wL = 0; } // an episode ended: the next senses do not follow from the last act
#endif
