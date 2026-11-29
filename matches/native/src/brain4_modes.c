// The mode arbiter (brain4_modes.h).
#include "brain4_modes.h"
#include "brain4_epi.h"
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#define B4M_SIT 16
enum { MD_SLEEP, MD_INVEST, MD_PLAN };
struct B4M { B4MSet s; B4 *b; B4P *p; struct B4E *epi; float *ex; Rng r; int na, every; float gamma;
  long t; int mode, blkN, sit, nBlk; double blkSum;
  float U[B4M_SIT][B4_SITU]; int sitOn, cut, thinNow; double nThin, nProbe; float bH, pendP; int sinceH, havePend, visP; // (B4MSet pair) this visit to the situation: what the habit's blocks brought lately, blocks since its last (-1: none yet), a planner's block waiting for a habit's to be compared with, the planner's blocks since the habit's last. U 10, 11: the mean difference of paired blocks and their faded count // U (where the habit has situations, B4Set sit, the situation's own numbers in the mind are used instead, B4_SITU0 on: kept with the mind, and a situation met again brings its account back): 0, 1: R; 2, 3: N; 4: not used; 5: the trial allowance spent in it; 6: planner learning steps made in it; 7: the planner's blocks booked in it (not faded); 8, 9: what its last few blocks brought and its last few dozen (B4MSet thin).
  // each situation: a block's reward a thought under the habit and under the planner (recent blocks count more), the faded counts of such blocks, and of blocks invested in vain
  float rMean, eB, eM, eH, bMean, bVar, vPrev, pred; int havePred;
  float act[32], spent; int full, learn, ni; double drv[32]; uint32_t xMask; double xVal[32]; /* b4m_drive: an act given from outside for the next thought */
  float *xPrev, *cSx, *cSxx, *cSxa, cSa[32], cSaa[32], cN, ctl; // do its acts move its senses? running sums of each sense's change, each act, and their products; ctl: the best squared correlation of an act with a sense's change
  double nMode[3], rSum[3], tHabit, tPlan, changes, habitFl; FILE *tr;
  // ways of living (b4m_ways): the two ways' settings, the way lived now, this block's sum and length, the situation it is booked to; for each situation: 0 the mean difference (second way less first) of blocks next to each other, 1 their faded count, 2 the way held better (0, 1; -1 none yet), 3 blocks between tries of the other, 4 blocks since the last try, 5 blocks begun in it;
  // this visit to the situation: what each way's last block brought and how many blocks ago (-1: none)
  int nWay, way, wBlkN, wSit, wAge[2]; float *wF[2]; /* wfast: 1 each way's fast links while the other is lived; 2 wF[0] the fast links as they were when the second way's block began */ B4Set wset[2]; double wSum, nWayB, wChanges, wUndone; float W[B4M_SIT + 16][6], wLast[2]; };
B4MSet b4m_set_default(void) { B4MSet s = {64, 1, 1, 0, 1, 0.5f, 2.f, 0.98f, 0.01f, 0.25f, 0.25f, 0, 0.25f, 0.25f, 0.3f, 0.999f, 1000, 100, 1500, 0.2f, 200.f, 0, 0.25f, 0.5f, 0, 256, 3, 4, 64, 0, 0, 0.f}; return s; }
int b4m_set_parse(B4MSet *s, const char *text) {
  static const struct { const char *k; int isF; size_t off; } tab[] = {
#define KI(n) {#n, 0, offsetof(B4MSet, n)}
#define KF(n) {#n, 1, offsetof(B4MSet, n)}
    KI(blk), KI(bg), KI(drive), KI(force), KI(gate), KF(cost), KF(ucb), KF(fade), KF(rate), KF(pat), KF(noise), KI(think), KF(margin), KF(costA), KF(gmin), KF(fade2), KI(tries), KI(warm), KI(first), KF(cmin), KF(stale), KI(thin), KF(flat), KF(settle), KI(pair), KI(wblk), KI(wN), KI(wP), KI(wPmax), KI(wfast), KI(ctlsit), KF(wctl)};
#undef KI
#undef KF
  if (!text) return 1;
  char buf[512]; snprintf(buf, sizeof buf, "%s", text);
  for (char *p = strtok(buf, ", "); p; p = strtok(NULL, ", ")) { char *eq = strchr(p, '='); if (!eq) return 0; *eq = 0; int found = 0;
    for (size_t i = 0; i < sizeof tab / sizeof tab[0]; i++) if (!strcmp(tab[i].k, p)) { if (tab[i].isF) *(float *)((char *)s + tab[i].off) = (float)atof(eq + 1); else *(int *)((char *)s + tab[i].off) = atoi(eq + 1); found = 1; }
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
  m->sitOn = m->b->k.s.sit > 0; m->sinceH = -1;
  b4p_think(m->p, s.think, s.margin); m->mode = s.force == 2 ? MD_PLAN : s.force == 3 || s.force == 4 ? MD_INVEST : MD_SLEEP; m->full = s.force == 2 || s.force == 4; m->learn = s.force >= 2;
  { const double H = v4.H, D = v4.ni + v4.no, fwd = 3 * H * (H + D) + (H + v4.ni) * (2.0 * v4.no + 1 + v4.ni); m->habitFl = fwd * (1 + 3.0 * v4.T / (v4.every > 0 ? v4.every : 1)) * (v4.ex > 1 && !v4.exShare ? v4.ex : 1); } // a thought: one pass, and its share of a learning step over its window (forward, backward, the step); every expert's part runs
  return m;
}
B4M *b4m_new(B4Set v4, B4PSet plan, B4MSet s, uint32_t seed) { return b4m_make(NULL, v4, plan, s, seed); }
B4M *b4m_adopt(B4 *habit, B4PSet plan, B4MSet s, uint32_t seed) { return b4m_make(habit, habit->set, plan, s, seed); }
B4M *b4m_create(int obs_dim, int act_dim, const char *v4s, const char *ps, const char *ms, uint32_t seed) {
  B4Set a = b4_set_for(obs_dim, act_dim); B4PSet b = b4p_set_for(obs_dim, act_dim); B4MSet c = b4m_set_default();
  if (!b4_set_parse(&a, v4s ? v4s : "") || !b4p_set_parse(&b, ps) || !b4m_set_parse(&c, ms)) return NULL; return b4m_new(a, b, c, seed);
}
void b4m_free(B4M *m) { if (!m) return; b4e_free(m->epi); free(m->ex); b4_free(m->b); b4p_free(m->p); free(m->xPrev); free(m->wF[0]); free(m->wF[1]); free(m); }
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
// The fast links (and their step's moments) of the habit: n floats three times over, out to a store or back from it.
static void way_fast(B4M *m, float **store, int back) { B4 *b = m->b; b4_host(b); const B4K *k = &b->k; const size_t n = (size_t)(k->P - k->oFmu);
  if (!*store) { if (back) { for (int i = k->oFmu; i < k->P; i++) { k->th[i] = 0; k->am[i] = 0; k->av[i] = 0; } return; } *store = malloc(sizeof(float) * 3 * n); if (!*store) abort(); } // a way never lived yet starts with empty fast links
  float *f = *store; if (back) { memcpy(k->th + k->oFmu, f, sizeof(float) * n); memcpy(k->am + k->oFmu, f + n, sizeof(float) * n); memcpy(k->av + k->oFmu, f + 2 * n, sizeof(float) * n); }
  else { memcpy(f, k->th + k->oFmu, sizeof(float) * n); memcpy(f + n, k->am + k->oFmu, sizeof(float) * n); memcpy(f + 2 * n, k->av + k->oFmu, sizeof(float) * n); } }
static void way_set(B4M *m, int w) { if (w == m->way) return; const int from = m->way; m->way = w; m->wChanges += 1; B4 *b = m->b;
  if (m->s.wfast == 1) { way_fast(m, &m->wF[from], 0); way_fast(m, &m->wF[w], 1); } else if (m->s.wfast == 2 && w == 1) way_fast(m, &m->wF[0], 0);
  b->set = m->wset[w]; b->base = b->set; b->k.s = b->set; }
static void way_judge(B4M *m, int cut) {
  const B4MSet *s = &m->s; const int w = m->way, o = 1 - w, q = m->wSit, key = way_key(m);
  if (!cut && m->wBlkN > 0) { float *a = m->W[q]; const float rate = (float)(m->wSum / (double)m->wBlkN);
    if (m->wAge[o] == 0) { const float d = w ? rate - m->wLast[o] : m->wLast[o] - rate; a[1] = 0.97f * a[1] + 1.f; a[0] += (d - a[0]) / a[1];  if (s->wfast == 2 && w == 1 && d < 0 && m->wF[0]) { way_fast(m, &m->wF[0], 1); m->wUndone += 1; } } // wfast=2: the second way's block brought less than the first way's before it: its fast links are undone
    m->wLast[w] = rate; m->wAge[w] = 0; if (m->wAge[o] >= 0) m->wAge[o]++; }
  m->wSum = 0; m->wBlkN = 0; if (key != q) { m->wAge[0] = m->wAge[1] = -1; m->wSit = key; }
  float *a = m->W[key]; int next; a[5] += 1.f;
  if (a[1] < (float)s->wN && s->wctl > 0 && m->cN > 30.f && m->ctl < s->wctl) next = w == 0 && key == q && m->wAge[0] == 0 && (long)a[5] % (s->wPmax > 1 ? s->wPmax : 1) == 0; // (wctl) its acts do not steer its senses here: the first way, and a rare block of the second
  else if (a[1] < (float)s->wN) next = a[5] <= 1.f ? 0 : key != q ? (a[0] > 0) : o; // few pairs yet: the two in turn (a situation come back to starts with the one ahead so far)
  else { const int best = a[0] > 0, turned = a[2] != (float)best; if (turned) { a[2] = (float)best; a[3] = (float)(s->wP > 1 ? s->wP : 1); a[4] = 0; }
    if (turned) next = best; else if (w != best && key == q && m->wAge[best] >= 0) { a[3] = a[3] * 2 > (float)s->wPmax ? (float)s->wPmax : a[3] * 2; a[4] = 0; next = best; } // a try of the other has ended and it is still behind: tried half as often
    else if (++a[4] >= a[3] && m->wAge[best] == 0 && w == best) next = 1 - best; else next = best; }
  way_set(m, next);
}
int b4m_epi(B4M *m, const char *settings) { B4ESet es = b4e_set_default(); if (!b4e_set_parse(&es, settings)) return 0; b4e_free(m->epi); m->epi = b4e_new(m->ni, m->na, es, rng_mix(m->r.s, 0xE9u)); if (!m->ex) m->ex = calloc((size_t)m->ni, sizeof(float)); return m->epi != NULL && m->ex != NULL; }
struct B4E *b4m_store(B4M *m) { return m->epi; }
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
    if (s->pair > 0) { float d = 0; int have = 0; // blocks near in time, compared (B4MSet pair)
      if (!was) { if (m->havePend) { d = m->pendP - rate; have = 1; m->havePend = 0; } m->bH = m->sinceH < 0 ? rate : m->bH + 0.5f * (rate - m->bH); m->sinceH = 0; m->visP = 0; }
      else { if (m->sinceH >= 0 && m->sinceH < s->pair) { d = rate - m->bH; have = 1; } else { m->pendP = rate; m->havePend = 1; } if (m->sinceH >= 0) m->sinceH++; m->visP++; }
      if (have) { u[11] = 0.95f * u[11] + 1.f; u[10] += (d - u[10]) / u[11]; } } } // (cut: the situation changed before the block had run long enough to say anything; it is not booked)
  m->cut = 0; { const int ns = sit_now(m); if (ns != m->sit) { m->sinceH = -1; m->havePend = 0; m->visP = 0; } m->sit = ns; }
  int next; m->full = 0; m->thinNow = 0;
  if (s->force) { next = s->force == 1 ? MD_SLEEP : s->force == 2 ? MD_PLAN : s->force == 3 ? MD_INVEST : (m->nBlk & 1 ? MD_PLAN : MD_INVEST); m->full = next == MD_PLAN || s->force == 4; }
  else { const int n = m->sit; float *u = UU(m, n), *spent = m->sitOn ? &u[5] : &m->spent; const float here = m->sitOn ? u[6] : b4p_stat(m->p, 4); const float sd = sqrtf(m->bVar) + 1e-4f, Rr = u[2] > 0 ? u[0] : m->bMean, Rp = u[3] > 0 ? u[1] : Rr;
    // What planning has been seen to bring here over the habit (a count faded under one block counts for less: old news), the benefit
    // of the doubt each is given, and how far the planner's is believed: where its model is reliable or the habit is uncertain.
    const float nP = s->pair > 0 ? u[11] : u[3], gain = (s->pair > 0 ? u[10] : Rp - Rr) * (nP < 1.f ? nP : 1.f), uh = unc_h(m), rel = 1.f - unc_m(m), g = s->gate ? (rel > uh ? rel : uh) : 1.f;
    const float bp = s->ucb * sd / sqrtf(1.f + nP), br = s->ucb * sd / sqrtf(1.f + u[2]);
    const int act = m->nBlk >= 2 && b4p_stat(m->p, 4) >= (float)s->warm && gain + g * bp - br - s->costA * sd > 0, pays = act && gain > s->cost * sd;
    // The planner learns at its usual rate while planning pays for it; else, while its trial allowance lasts and the doubt is still there, at the background rate.
    *spent *= s->fade2; const int trial = s->bg > 0 && *spent < (float)s->tries && g > s->gmin;
    next = act ? MD_PLAN : trial ? MD_INVEST : MD_SLEEP; m->full = pays; m->learn = pays || trial;
    // Teaching is the dear part. Where planning pays and what its blocks bring has stopped changing, more teaching buys little: it is thinned. (A fall, the problem changed, or a rise, it is still getting better, gives the usual rate back.)
    m->thinNow = s->thin > 1 && pays && u[7] >= 16.f && fabsf(u[8] - u[9]) < s->flat * sd && (s->settle <= 0 || sd < s->settle * gain);
    // Its acts steer its senses: the planner is given the first word (it acts and learns at its usual rate from the start, for its first so many steps), and the blocks decide after.
    // Blocks near in time (B4MSet pair): where the planner would act and there is no fresh block of the habit's to compare with, the habit acts for this one (first, if the account has nothing on this situation yet; after W / 2 planner blocks of a visit begun planning; every W after), and the planner goes on learning as it would.
    const int probe = s->pair > 0 && (m->sinceH < 0 ? (u[11] < 1.f || m->visP >= (s->pair + 1) / 2) : m->sinceH >= s->pair);
    if (probe && act) { next = pays || trial ? MD_INVEST : MD_SLEEP; m->nProbe += 1; }
    // (With pair: the habit still gets its blocks to compare with, and the first word ends early where four or more compared blocks say the planner's acts bring clearly less than the habit's: the blocks decide from there, and the planner learns on trial.)
    if (s->first > 0 && m->ctl > s->cmin && here < (float)s->first && !(s->pair > 0 && u[11] >= 4.f && u[10] < -0.5f * sd)) { m->full = 1; m->learn = 1; m->thinNow = 0; if (probe) { next = MD_INVEST; if (!act) m->nProbe += 1; } else next = MD_PLAN; }
    if (m->tr) fprintf(m->tr, "J t %ld sit %d was %d rate %.4f next %d full %d Rr %.4f Rp %.4f Nr %.2f Np %.2f gain %.4f g %.2f rel %.2f uh %.2f bp %.4f br %.4f sd %.4f spent %.0f here %.0f ctl %.2f G %.4f nG %.2f sinceH %d\n", m->t, n, was, (double)rate, next, m->full, (double)Rr, (double)Rp, (double)u[2], (double)u[3], (double)gain, (double)g, (double)rel, (double)uh, (double)bp, (double)br, (double)sd, (double)*spent, (double)here, (double)m->ctl, (double)u[10], (double)u[11], m->sinceH); }
  if (next != m->mode) m->changes += 1; m->mode = next;
}
void b4m_drive(B4M *m, uint32_t mask, const double *val) { m->xMask = mask; if (mask) memcpy(m->xVal, val, sizeof m->xVal); }
const float *b4m_step(B4M *m, const float *obs, float reward, int done) {
  const B4MSet *s = &m->s; const int NA = m->na;
  if (m->t > 0) { m->blkSum += (double)reward; m->blkN++; m->rSum[m->mode] += (double)reward; const float d = reward - m->rMean; m->eB += s->rate * (d * d - m->eB); m->rMean += s->rate * d;
    if (m->havePred) { const float e = m->pred - reward; m->eM += s->rate * (e * e - m->eM); } }
  if (m->t > 0) ctl_add(m, obs, m->act); memcpy(m->xPrev, obs, sizeof(float) * (size_t)m->ni);
  if (m->nWay > 1) { if (m->t > 0) { m->wSum += (double)reward; m->wBlkN++; } if (m->t == 0) way_judge(m, 1); else if (way_key(m) != m->wSit) way_judge(m, m->wBlkN < s->wblk / 2); else if (m->wBlkN >= s->wblk) way_judge(m, 0); if (m->way) m->nWayB += 1; }
  if (m->sitOn && sit_now(m) != m->sit) { m->cut = m->blkN < 16; judge(m); if (s->ctlsit) { m->cN = 0; m->ctl = 0; memset(m->cSx, 0, sizeof(float) * (size_t)m->ni * (2 + (size_t)NA)); memset(m->cSa, 0, sizeof m->cSa); memset(m->cSaa, 0, sizeof m->cSaa); } } // the situation changed: the mode is chosen anew at once, from what the new situation's account says (a situation met before brings back its way of thinking)
  else if (m->blkN >= s->blk) judge(m);
  const int mode = m->mode, lrn = !done && (m->full ? m->t % ((long)m->every * (m->thinNow ? s->thin : 1)) == 0 : m->learn ? m->t % ((long)m->every * (s->bg > 0 ? s->bg : 1)) == 0 : 0); m->t++; m->nMode[mode] += 1; if (m->full && m->thinNow) m->nThin += 1; if (lrn && !m->full) { if (m->sitOn) UU(m, m->sit)[5] += 1.f; else m->spent += 1.f; } if (lrn && m->sitOn) UU(m, m->sit)[6] += 1.f;
  if (lrn && s->stale > 0 && mode != MD_PLAN) { const float k = 1.f - 1.f / s->stale; for (int q = 0; q < NSIT(m); q++) { UU(m, q)[3] *= k; if (s->pair > 0 && UU(m, q)[10] < 0) UU(m, q)[11] *= k; } } // (with pair: only where the compared blocks said the planner brings less; more learning can mend that, and does not undo a gain) // the planner has learned since it last acted: what its old blocks brought counts for less
  const float *a = NULL; double t0 = thread_s(), t1;
  if (mode == MD_PLAN) { const float *pa = b4p_step_ctl(m->p, obs, reward, done, 2, lrn); t1 = thread_s(); m->tPlan += t1 - t0;
    if (m->epi) b4e_recall(m->epi, obs, reward, done, m->drv); // (the store follows the life while the planner acts; it does not act then)
    if (pa) for (int o = 0; o < NA; o++) m->drv[o] = (double)pa[o];
    b4_feed(m->b, obs, (double)reward, done != 0, done != 0, (double)s->noise, &m->r, pa && s->drive ? 0xffffffffu : 0u, m->drv); b4_run(m->b); m->tHabit += thread_s() - t1; a = pa; if (m->epi) b4e_wrote(m->epi, pa); }
  else { const uint32_t em = m->epi ? b4e_recall(m->epi, obs, reward, done, m->drv) : 0u; // an episodic memory (b4m_epi): where it recalls an act that brought more, that act is made, and the habit learns from it as its own
    const float *hx = obs; if (m->epi && b4e_tells(m->epi)) { b4e_tell(m->epi, obs, m->ex); hx = m->ex; } // (B4ESet inform) the store tells the habit what it recalls, among its senses
    const uint32_t xm = em ? 0u : m->xMask; // (b4m_drive) an act given from outside for this thought (a skill library); what the episodic memory recalls goes first
    b4_feed(m->b, hx, (double)reward, done != 0, done != 0, (double)s->noise, &m->r, em ? em : xm, em ? m->drv : xm ? m->xVal : NULL); b4_run(m->b); t1 = thread_s(); m->tHabit += t1 - t0;
    if (!done) { for (int o = 0; o < NA; o++) m->act[o] = m->b->k.out[o]; a = m->act; } if (m->epi) b4e_wrote(m->epi, done ? NULL : m->act);
    if (s->force != 1) { b4p_step_ctl(m->p, obs, reward, done, 0, lrn); if (a) b4p_set_act(m->p, a); m->tPlan += thread_s() - t1; } }
  { const float v = b4_value(m->b), d = (m->t > 1 ? reward - m->rMean : 0.f) + (done ? 0.f : m->gamma * v) - m->vPrev; if (m->t > 1) m->eH += s->rate * (d * d - m->eH); m->vPrev = done ? 0.f : v; }
  if (a && s->force != 1) { t0 = thread_s(); m->pred = b4p_expect(m->p, a); m->havePred = 1; m->tPlan += thread_s() - t0; }
  if (a && a != m->act) { for (int o = 0; o < NA; o++) m->act[o] = a[o]; a = m->act; }
  m->xMask = 0;
  return a;
}
double b4m_stat(const B4M *m, int w) {
  switch (w) { case 0: case 1: case 2: return m->nMode[w]; case 3: return (double)b4p_stat(m->p, 4); case 4: return b4p_flops(m->p); case 5: return m->tHabit; case 6: return m->tPlan;
    case 7: return (double)unc_h(m); case 8: return (double)unc_m(m); case 9: return m->mode; case 10: return m->changes; case 11: return m->habitFl * (double)m->t; case 12: return b4p_thinks(m->p, 0); case 13: return b4p_thinks(m->p, 1); case 14: case 15: case 16: return m->rSum[w - 14]; case 17: return (double)m->ctl; case 18: return m->nThin; case 19: return m->nProbe; case 20: return m->nWayB; case 21: return m->wChanges; case 22: return m->wUndone; case 23: case 24: case 25: return m->epi ? b4e_stat(m->epi, w - 22) : 0; default: return 0; }
}
