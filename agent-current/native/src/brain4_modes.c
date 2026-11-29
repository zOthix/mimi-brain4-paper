// The mode arbiter (brain4_modes.h).
#include "brain4_modes.h"
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#define B4M_SIT 16
enum { MD_SLEEP, MD_INVEST, MD_PLAN };
struct B4M { B4MSet s; B4 *b; B4P *p; Rng r; int na, every; float gamma;
  long t; int mode, blkN, sit, nBlk; double blkSum;
  float U[B4M_SIT][B4_SITU]; int sitOn, cut; // U (where the habit has situations, B4Set sit, the situation's own numbers in the mind are used instead, B4_SITU0 on: kept with the mind, and a situation met again brings its account back): 0, 1: R; 2, 3: N; 4: not used; 5: the trial allowance spent in it; 6: planner learning steps made in it; 7: the planner's blocks booked in it (not faded); 8, 9: what its last few blocks brought and its last few dozen.
  // each situation: a block's reward a thought under the habit and under the planner (recent blocks count more), the faded counts of such blocks, and of blocks invested in vain
  float rMean, eB, eM, eH, bMean, bVar, vPrev, pred; int havePred;
  float act[32], spent; int full, learn, ni; double drv[32]; uint32_t xMask; double xVal[32]; /* b4m_drive: an act given from outside for the next thought */
  float *xPrev, *cSx, *cSxx, *cSxa, cSa[32], cSaa[32], cN, ctl; // do its acts move its senses? running sums of each sense's change, each act, and their products; ctl: the best squared correlation of an act with a sense's change
  double nMode[3], rSum[3], tHabit, tPlan, changes, habitFl; FILE *tr;
  // ways of living (b4m_ways): the two ways' settings, the way lived now, this block's sum and length, the situation it is booked to; for each situation: 0 the mean difference (second way less first) of blocks next to each other, 1 their faded count, 2 the way held better (0, 1; -1 none yet), 3 blocks between tries of the other, 4 blocks since the last try, 5 blocks begun in it;
  // this visit to the situation: what each way's last block brought and how many blocks ago (-1: none)
  int nWay, way, wBlkN, wSit, wAge[2]; B4Set wset[2]; double wSum, nWayB, wChanges; float W[B4M_SIT + 16][6], wLast[2]; };
B4MSet b4m_set_default(void) { B4MSet s = {.blk = 64, .bg = 1, .drive = 1, .force = 0, .gate = 1, .cost = 0.5f, .ucb = 2.f, .fade = 0.98f, .rate = 0.01f, .noise = 0.25f, .costA = 0.25f, .gmin = 0.3f, .fade2 = 0.999f,
  .tries = 1000, .warm = 100, .first = 1500, .cmin = 0.2f, .stale = 200.f, .wblk = 256, .wN = 3, .wP = 4, .wPmax = 64}; return s; }
// Removed in the 2026-11-25 cleanup (native/findings/brain_v4_clean.md), never on by default and with no win: a text that names one at its
// old value is taken (old scripts), at any other value refused. pat (not used), think and margin (the planner's extra searches), thin, flat and
// settle (thinned teaching), pair (blocks near in time), wfast (the fast links under two ways), ctlsit, wctl.
static const struct { const char *k; float v; } M_GONE[] = {{"pat", 0.25f}, {"think", 0}, {"margin", 0.25f}, {"thin", 0}, {"flat", 0.25f}, {"settle", 0.5f}, {"pair", 0}, {"wfast", 0}, {"ctlsit", 0}, {"wctl", 0}, {NULL, 0}};
int b4m_set_parse(B4MSet *s, const char *text) {
  static const struct { const char *k; int isF; size_t off; } tab[] = {
#define KI(n) {#n, 0, offsetof(B4MSet, n)}
#define KF(n) {#n, 1, offsetof(B4MSet, n)}
    KI(blk), KI(bg), KI(drive), KI(force), KI(gate), KF(cost), KF(ucb), KF(fade), KF(rate), KF(noise), KF(costA), KF(gmin), KF(fade2), KI(tries), KI(warm), KI(first), KF(cmin), KF(stale), KI(wblk), KI(wN), KI(wP), KI(wPmax)};
#undef KI
#undef KF
  if (!text) return 1;
  char buf[512]; snprintf(buf, sizeof buf, "%s", text);
  char *sv_ = NULL; /* strtok_r: the parse may run in a life's thread (self-v2's B24, a per-life strtok race) */ for (char *p = strtok_r(buf, ", ", &sv_); p; p = strtok_r(NULL, ", ", &sv_)) { char *eq = strchr(p, '='); if (!eq) return 0; *eq = 0; int found = 0;
    for (size_t i = 0; i < sizeof tab / sizeof tab[0]; i++) if (!strcmp(tab[i].k, p)) { if (tab[i].isF) *(float *)((char *)s + tab[i].off) = (float)atof(eq + 1); else *(int *)((char *)s + tab[i].off) = atoi(eq + 1); found = 1; }
    for (size_t i = 0; !found && M_GONE[i].k; i++) if (!strcmp(M_GONE[i].k, p)) { if ((float)atof(eq + 1) != M_GONE[i].v) { fprintf(stderr, "brain v4 modes: the setting %s was removed in the 2026-11-25 cleanup (native/findings/brain_v4_clean.md)\n", p); return 0; } found = 1; }
    if (!found) return 0; }
  return 1;
}
B4MSet b4m_genes(B4MSet s, const float *g) {
#define M4(q) pow(4, 2 * (double)g[q] - 1)
  s.cost = (float)((double)s.cost * M4(B4MG_COST)); s.ucb = (float)((double)s.ucb * M4(B4MG_UCB));
  { int v = (int)floor((double)s.blk * M4(B4MG_BLK) + 0.5); s.blk = v < 8 ? 8 : v; } { int v = (int)floor((double)s.bg * M4(B4MG_BG) + 0.5); s.bg = s.bg > 0 && v < 1 ? 1 : v; }
#undef M4
  return s;
}
static double thread_s(void) { struct timespec a; clock_gettime(CLOCK_THREAD_CPUTIME_ID, &a); return (double)a.tv_sec + (double)a.tv_nsec / 1e9; }
static B4M *b4m_make(B4 *habit, B4Set v4, B4PSet plan, B4MSet s, uint32_t seed) {
  B4M *m = calloc(1, sizeof *m); if (!m) abort(); if (s.blk < 1) s.blk = 1; if (v4.no > 32) { fprintf(stderr, "b4m_new: more than 32 acts\n"); abort(); }
  m->s = s; m->r.s = rng_mix(seed, 77u); m->b = habit ? habit : b4_new(v4, NULL, &m->r); m->p = b4p_new(plan, rng_mix(seed, 78u)); m->na = v4.no; m->ni = v4.ni; m->xPrev = calloc((size_t)v4.ni * (3 + (size_t)v4.no), sizeof(float)); if (!m->xPrev) abort(); m->cSx = m->xPrev + v4.ni; m->cSxx = m->cSx + v4.ni; m->cSxa = m->cSxx + v4.ni; m->every = plan.every < 1 ? 1 : plan.every; m->gamma = v4.gamma;
  m->sitOn = m->b->k.s.sit > 0;
  m->mode = s.force == 2 ? MD_PLAN : s.force == 3 || s.force == 4 ? MD_INVEST : MD_SLEEP; m->full = s.force == 2 || s.force == 4; m->learn = s.force >= 2;
  { const double H = v4.H, D = v4.ni + v4.no, fwd = 3 * H * (H + D) + (H + v4.ni) * (2.0 * v4.no + 1 + v4.ni); m->habitFl = fwd * (1 + 3.0 * v4.T / (v4.every > 0 ? v4.every : 1)) * (v4.ex > 1 && !v4.exShare ? v4.ex : 1); } // a thought: one pass, and its share of a learning step over its window (forward, backward, the step); every expert's part runs
  return m;
}
B4M *b4m_new(B4Set v4, B4PSet plan, B4MSet s, uint32_t seed) { return b4m_make(NULL, v4, plan, s, seed); }
B4M *b4m_adopt(B4 *habit, B4PSet plan, B4MSet s, uint32_t seed) { return b4m_make(habit, habit->set, plan, s, seed); }
B4M *b4m_create(int obs_dim, int act_dim, const char *v4s, const char *ps, const char *ms, uint32_t seed) {
  B4Set a = b4_set_for(obs_dim, act_dim); B4PSet b = b4p_set_for(obs_dim, act_dim); B4MSet c = b4m_set_default();
  if (!b4_set_parse(&a, v4s ? v4s : "") || !b4p_set_parse(&b, ps) || !b4m_set_parse(&c, ms)) return NULL; return b4m_new(a, b, c, seed);
}
void b4m_free(B4M *m) { if (!m) return; b4_free(m->b); b4p_free(m->p); free(m->xPrev); free(m); }
void b4m_trace(B4M *m, void *file) { m->tr = (FILE *)file; }
B4 *b4m_habit(B4M *m) { return m->b; } B4P *b4m_planner(B4M *m) { return m->p; }
#define UU(m, q) ((m)->sitOn ? (m)->b->k.sitS + (q) * B4_SITS + B4_SITU0 : (m)->U[q])
#define NSIT(m) ((m)->sitOn ? (m)->b->k.s.sit : B4M_SIT)
static int sit_now(const B4M *m) { const B4K *k = &m->b->k; int e = m->sitOn ? (int)k->sitS[k->s.sit * B4_SITS] : (int)k->out[B4O_EXCUR]; const int n = NSIT(m); return e < 0 ? 0 : e >= n ? n - 1 : e; }
static float clamp01(float x) { return x < 0 ? 0.f : x > 1.f ? 1.f : x; }
static float unc_h(const B4M *m) { return clamp01(m->eH / (m->eB + 1e-6f)); }
static float unc_m(const B4M *m) { return m->havePred ? clamp01(m->eM / (m->eB + 1e-6f)) : 1.f; }
// Do its acts move its senses (a body in a place) or do its senses come as they will (cues)? The squared correlation of each act with
// each sense's change by the next thought, over its life so far (old thoughts fade); the largest is kept. Where it is high there is a
// state its acts steer, which is what a planner can use; it is known within the first hundred thoughts, long before rewards can tell.
static void ctl_add(B4M *m, const float *x, const float *a) {
  const int NI = m->ni, NA = m->na; const float k = 0.998f; m->cN = m->cN * k + 1.f;
  for (int o = 0; o < NA; o++) { m->cSa[o] = m->cSa[o] * k + a[o]; m->cSaa[o] = m->cSaa[o] * k + a[o] * a[o]; }
  float best = 0;
  for (int j = 0; j < NI; j++) { const float d = x[j] - m->xPrev[j]; m->cSx[j] = m->cSx[j] * k + d; m->cSxx[j] = m->cSxx[j] * k + d * d; const float vx = m->cSxx[j] / m->cN - (m->cSx[j] / m->cN) * (m->cSx[j] / m->cN);
    for (int o = 0; o < NA; o++) { float *q = &m->cSxa[j * NA + o]; *q = *q * k + d * a[o]; const float va = m->cSaa[o] / m->cN - (m->cSa[o] / m->cN) * (m->cSa[o] / m->cN), cv = *q / m->cN - (m->cSx[j] / m->cN) * (m->cSa[o] / m->cN);
      if (vx > 1e-6f && va > 1e-6f) { const float r2 = cv * cv / (vx * va); if (r2 > best) best = r2; } } }
  m->ctl = m->cN > 30.f ? best : 0.f;
}
// Ways of living (brain4_modes.h, b4m_ways). A block of one way has ended (or the situation changed): book it against the other way's
// block next to it in time, and choose the way of the next block from the account of the situation it is in now.
static int way_key(const B4M *m) { return m->sitOn ? sit_now(m) : 0; }
static void way_set(B4M *m, int w) { if (w == m->way) return; m->way = w; m->wChanges += 1; B4 *b = m->b;
  b->set = m->wset[w]; b->base = b->set; b->k.s = b->set; m->gamma = b->set.gamma; } // (B27, native/findings/brain_v4_bugs.md) the habit's own discount for its uncertainty (eH), not the first way's
static void way_judge(B4M *m, int cut) {
  const B4MSet *s = &m->s; const int w = m->way, o = 1 - w, q = m->wSit, key = way_key(m);
  if (!cut && m->wBlkN > 0) { float *a = m->W[q]; const float rate = (float)(m->wSum / (double)m->wBlkN);
    if (m->wAge[o] == 0) { const float d = w ? rate - m->wLast[o] : m->wLast[o] - rate; a[1] = 0.97f * a[1] + 1.f; a[0] += (d - a[0]) / a[1]; }
    m->wLast[w] = rate; m->wAge[w] = 0; if (m->wAge[o] >= 0) m->wAge[o]++; }
  m->wSum = 0; m->wBlkN = 0; if (key != q) { m->wAge[0] = m->wAge[1] = -1; m->wSit = key; }
  float *a = m->W[key]; int next; a[5] += 1.f;
  if (a[1] < (float)s->wN) next = a[5] <= 1.f ? 0 : key != q ? (a[0] > 0) : o; // few pairs yet: the two in turn (a situation come back to starts with the one ahead so far)
  else { const int best = a[0] > 0, turned = a[2] != (float)best; if (turned) { a[2] = (float)best; a[3] = (float)(s->wP > 1 ? s->wP : 1); a[4] = 0; }
    if (turned) next = best; else if (w != best && key == q && m->wAge[best] >= 0) { a[3] = a[3] * 2 > (float)s->wPmax ? (float)s->wPmax : a[3] * 2; a[4] = 0; next = best; } // a try of the other has ended and it is still behind: tried half as often
    else if (++a[4] >= a[3] && m->wAge[best] == 0 && w == best) next = 1 - best; else next = best; }
  way_set(m, next);
}
int b4m_epi(B4M *m, const char *settings) { (void)m; (void)settings; return 0; } // the episodic memory (brain4_epi) was removed in the 2026-11-25 cleanup (harmful twice); kept so callers still link
int b4m_ways(B4M *m, const B4Set *over, const char *second) { B4 *b = m->b; const B4Set a = b->set; if (over) b->set = *over; const int ok = b4_retune(b, second); m->wset[0] = a; m->wset[1] = b->set; b->set = a; b->base = a; b->k.s = a;
  m->nWay = 2; m->way = 0; m->wSit = way_key(m); m->wAge[0] = m->wAge[1] = -1; for (int q = 0; q < B4M_SIT + 16; q++) m->W[q][2] = -1.f; if (m->s.wblk < 1) m->s.wblk = 256; return ok; }
// A block has ended: book it, and choose the next one's mode.
static void judge(B4M *m) {
  const B4MSet *s = &m->s; const int q = m->sit, was = m->mode == MD_PLAN; const float rate = (float)(m->blkSum / (double)(m->blkN > 0 ? m->blkN : 1));
  if (m->nBlk > 0) { const float d = rate - m->bMean; m->bVar += 0.05f * (d * d - m->bVar); m->bMean += 0.05f * d; } else { m->bMean = rate; m->bVar = 0; }
  m->nBlk++; m->blkSum = 0; m->blkN = 0;
  if (!m->cut) { float *u = UU(m, q); for (int k = 0; k < 2; k++) u[2 + k] *= s->fade;
    u[2 + was] += 1.f; u[was] += (rate - u[was]) / u[2 + was];
    if (was) { u[7] += 1.f; if (u[7] <= 1.f) u[8] = u[9] = rate; else { u[8] += 0.15f * (rate - u[8]); u[9] += 0.04f * (rate - u[9]); } }
    } // (cut: the situation changed before the block had run long enough to say anything; it is not booked)
  m->cut = 0; m->sit = sit_now(m);
  int next; m->full = 0;
  if (s->force) { next = s->force == 1 ? MD_SLEEP : s->force == 2 ? MD_PLAN : s->force == 3 ? MD_INVEST : (m->nBlk & 1 ? MD_PLAN : MD_INVEST); m->full = next == MD_PLAN || s->force == 4; }
  else { const int n = m->sit; float *u = UU(m, n), *spent = m->sitOn ? &u[5] : &m->spent; const float here = m->sitOn ? u[6] : b4p_stat(m->p, 4); const float sd = sqrtf(m->bVar) + 1e-4f, Rr = u[2] > 0 ? u[0] : m->bMean, Rp = u[3] > 0 ? u[1] : Rr;
    // What planning has been seen to bring here over the habit (a count faded under one block counts for less: old news), the benefit
    // of the doubt each is given, and how far the planner's is believed: where its model is reliable or the habit is uncertain.
    const float nP = u[3], gain = (Rp - Rr) * (nP < 1.f ? nP : 1.f), uh = unc_h(m), rel = 1.f - unc_m(m), g = s->gate ? (rel > uh ? rel : uh) : 1.f;
    const float bp = s->ucb * sd / sqrtf(1.f + nP), br = s->ucb * sd / sqrtf(1.f + u[2]);
    const int act = m->nBlk >= 2 && b4p_stat(m->p, 4) >= (float)s->warm && gain + g * bp - br - s->costA * sd > 0, pays = act && gain > s->cost * sd;
    // The planner learns at its usual rate while planning pays for it; else, while its trial allowance lasts and the doubt is still there, at the background rate.
    *spent *= s->fade2; const int trial = s->bg > 0 && *spent < (float)s->tries && g > s->gmin;
    next = act ? MD_PLAN : trial ? MD_INVEST : MD_SLEEP; m->full = pays; m->learn = pays || trial;
    // Its acts steer its senses: the planner is given the first word (it acts and learns at its usual rate from the start, for its first so many steps), and the blocks decide after.
    if (s->first > 0 && m->ctl > s->cmin && here < (float)s->first) { m->full = 1; m->learn = 1; next = MD_PLAN; }
    if (m->tr) fprintf(m->tr, "J t %ld sit %d was %d rate %.4f next %d full %d Rr %.4f Rp %.4f Nr %.2f Np %.2f gain %.4f g %.2f rel %.2f uh %.2f bp %.4f br %.4f sd %.4f spent %.0f here %.0f ctl %.2f\n", m->t, n, was, (double)rate, next, m->full, (double)Rr, (double)Rp, (double)u[2], (double)u[3], (double)gain, (double)g, (double)rel, (double)uh, (double)bp, (double)br, (double)sd, (double)*spent, (double)here, (double)m->ctl); }
  if (next != m->mode) m->changes += 1; m->mode = next;
}
void b4m_drive(B4M *m, uint32_t mask, const double *val) { m->xMask = mask; if (mask) memcpy(m->xVal, val, sizeof m->xVal); }
const float *b4m_step(B4M *m, const float *obs, float reward, int done) {
  const B4MSet *s = &m->s; const int NA = m->na;
  if (m->t > 0) { m->blkSum += (double)reward; m->blkN++; m->rSum[m->mode] += (double)reward; const float d = reward - m->rMean; m->eB += s->rate * (d * d - m->eB); m->rMean += s->rate * d;
    if (m->havePred) { const float e = m->pred - reward; m->eM += s->rate * (e * e - m->eM); } }
  if (m->t > 0) ctl_add(m, obs, m->act); memcpy(m->xPrev, obs, sizeof(float) * (size_t)m->ni);
  if (m->nWay > 1) { if (m->t > 0) { m->wSum += (double)reward; m->wBlkN++; } if (m->t == 0) way_judge(m, 1); else if (way_key(m) != m->wSit) way_judge(m, m->wBlkN < s->wblk / 2); else if (m->wBlkN >= s->wblk) way_judge(m, 0); if (m->way) m->nWayB += 1; }
  if (m->sitOn && sit_now(m) != m->sit) { m->cut = m->blkN < 16; judge(m); } // the situation changed: the mode is chosen anew at once, from what the new situation's account says (a situation met before brings back its way of thinking)
  else if (m->blkN >= s->blk) judge(m);
  const int mode = m->mode, lrn = !done && (m->full ? m->t % (long)m->every == 0 : m->learn ? m->t % ((long)m->every * (s->bg > 0 ? s->bg : 1)) == 0 : 0); m->t++; m->nMode[mode] += 1; if (lrn && !m->full) { if (m->sitOn) UU(m, m->sit)[5] += 1.f; else m->spent += 1.f; } if (lrn && m->sitOn) UU(m, m->sit)[6] += 1.f;
  if (lrn && s->stale > 0 && mode != MD_PLAN) { const float k = 1.f - 1.f / s->stale; for (int q = 0; q < NSIT(m); q++) UU(m, q)[3] *= k; } // the planner has learned since it last acted: what its old blocks brought counts for less
  const float *a = NULL; double t0 = thread_s(), t1;
  if (mode == MD_PLAN) { const float *pa = b4p_step_ctl(m->p, obs, reward, done, 2, lrn); t1 = thread_s(); m->tPlan += t1 - t0;
    if (pa) for (int o = 0; o < NA; o++) m->drv[o] = (double)pa[o];
    b4_feed(m->b, obs, (double)reward, done != 0, done != 0, (double)s->noise, &m->r, pa && s->drive ? 0xffffffffu : 0u, m->drv); b4_run(m->b); m->tHabit += thread_s() - t1; a = pa; }
  else { const uint32_t xm = m->xMask; // (b4m_drive) an act given from outside for this thought (a skill library)
    b4_feed(m->b, obs, (double)reward, done != 0, done != 0, (double)s->noise, &m->r, xm, xm ? m->xVal : NULL); b4_run(m->b); t1 = thread_s(); m->tHabit += t1 - t0;
    if (!done) { for (int o = 0; o < NA; o++) m->act[o] = m->b->k.out[o]; a = m->act; }
    if (s->force != 1) { b4p_step_ctl(m->p, obs, reward, done, 0, lrn); if (a) b4p_set_act(m->p, a); m->tPlan += thread_s() - t1; } }
  { const float v = b4_value(m->b), d = (m->t > 1 ? reward - m->rMean : 0.f) + (done ? 0.f : m->gamma * v) - m->vPrev; if (m->t > 1) m->eH += s->rate * (d * d - m->eH); m->vPrev = done ? 0.f : v; }
  if (a && s->force != 1) { t0 = thread_s(); m->pred = b4p_expect(m->p, a); m->havePred = 1; m->tPlan += thread_s() - t0; }
  if (a && a != m->act) { for (int o = 0; o < NA; o++) m->act[o] = a[o]; a = m->act; }
  m->xMask = 0;
  return a;
}
double b4m_stat(const B4M *m, int w) {
  switch (w) { case 0: case 1: case 2: return m->nMode[w]; case 3: return (double)b4p_stat(m->p, 4); case 4: return b4p_flops(m->p); case 5: return m->tHabit; case 6: return m->tPlan;
    case 7: return (double)unc_h(m); case 8: return (double)unc_m(m); case 9: return m->mode; case 10: return m->changes; case 11: return m->habitFl * (double)m->t; case 12: return b4p_thinks(m->p, 0); case 13: return b4p_thinks(m->p, 1); case 14: case 15: case 16: return m->rSum[w - 14]; case 17: return (double)m->ctl; case 20: return m->nWayB; case 21: return m->wChanges; default: return 0; } // 18, 19, 22-25: counters of removed parts (thin, pair, wfast, the episodic memory), always 0
}
