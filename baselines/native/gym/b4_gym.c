// Brain Gym's runner (gym.h; native/findings/brain_gym.md): lives of a learner through the gym's task families, every life's thought in
// one batch a step (on the GPU when it is there), and each family's sample efficiency.
// usage: b4_gym [--arm v4|v3|rand] [--set "T=48,every=4,..."] [--fams all|train|heldout|name,name] [--n 32] [--seed0 700000]
//               [--life 12000] [--noise 0.25] [--cpu] [--load mind.b4] [--save mind.b4] [--curric K] [--genes g0,g1,...] [--list]
//   --share E (with --curric): the N minds are one learner (brain4.h b4_blend every E thoughts; each one's fast links are its own and
//   are emptied when its next stretch begins): meta-learning across many problems at once. The saved mind is the shared one.
//   --curric K: each life is K stretches of --life thoughts, each stretch a family from --fams in a shuffled round, the same mind all
//   through (multi-task pretraining); --save writes the mind that did best over its last round, --load starts every life from a saved mind.
// Prints a line a family:  GYM name heldout lives reached medianTrials meanTrials medianThoughts laterTrials accLast eff effSe
//   (trials to the first problem's criterion, a life that never met it counting as the family's cap; laterTrials: the same for the
//   problems after a change, -1 where there are none) and at the end  GYMSCORE train x heldout y  (mean efficiency, 0 to 1).
// The v3 arm (the game's older brain) is there when built with GYM_WITH_V3 against the game's core; v4 and rand need only libbrain4.
#include "brain4.h"
#include "brain4_plan.h"
#include "brain4_modes.h"
#include "brain4_epi.h"
#include "brain4_body.h"
#include "brain4_route.h"
#include <pthread.h>
#include "gym.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef GYM_WITH_V3
#include "brain.h"
#include "dna.h"
#include "genome.h"
#include "platform.h"
typedef struct { BrainSpec *sp; Brain b; void *block; LearnRule R; } V3;
// The game's v3 brain as its lab makes one (native/tests/test_brain2.c tb_make): every gym sense to every gym act directly and through two slow neurons, at small random weights; the founders' rule set and genes.
static void v3_make(V3 *t, Rng *rng) {
  static BrainLab LAB, LAB_M; static int ready = 0; static double G[13]; if (!ready) { brain_lab_default(&LAB); brain_lab_default(&LAB_M); brain_lab_parse2(&LAB, &LAB_M, BRAIN_LAB_FOUNDERS); memcpy(G, BRAIN_LAB_FOUNDERS_GENES, sizeof G); ready = 1; }
  const double trace = G[0], mem = G[1], mod = G[2], pat = G[3], ar = G[4], ep = G[5], rp = G[6], im = G[7], hl = G[8], cons = G[9], homeo = G[10], hebb = G[11], btsp = G[12];
  const int nS = GYM_NOBS, nO = GYM_NACT, nH = 2, hb = NI + NO, E = nS * nO + 2 * nS + 2 * nO; BrainSpec *sp = spec_new(nH, E); t->sp = sp; int e = 0;
  for (int k = 0; k < nH; k++) for (int i = 0; i < nS; i++) { sp->src[e] = (int16_t)i; sp->dst[e] = (int16_t)(hb + k); sp->w[e] = (float)(rng_gauss(rng) * 0.3); sp->rate[e] = 0.5f; e++; }
  sp->split = e;
  for (int k = 0; k < nH; k++) for (int o = 0; o < nO; o++) { sp->src[e] = (int16_t)(hb + k); sp->dst[e] = (int16_t)(NI + o); sp->w[e] = (float)(rng_gauss(rng) * 0.3); sp->rate[e] = 0.5f; e++; }
  for (int i = 0; i < nS; i++) for (int o = 0; o < nO; o++) { sp->src[e] = (int16_t)i; sp->dst[e] = (int16_t)(NI + o); sp->w[e] = (float)(rng_gauss(rng) * 0.1); sp->rate[e] = 1; e++; }
  static const int CLS[2] = {7, 3};
  for (int k = 0; k < nH; k++) { sp->hid[k] = (uint8_t)(220 + k); sp->alpha[k] = (float)(1 / (1 + mem * CLS[k] * MEM_THOUGHTS)); sp->nLeaky += sp->alpha[k] < 1; }
  sp->traceK = (float)trace; sp->modK = (float)mod; sp->gamma = (float)(0.9 + 0.085 * pat); sp->arK = (float)ar; sp->nEp = ep > 0 ? (int)floor(32 * ep + 0.5) : 0; if (sp->nEp && sp->nEp < 4) sp->nEp = 4; sp->epK = (float)ep; sp->rpK = sp->nEp ? (float)rp : 0.f; sp->imD = im > 0 ? 1 + (int)floor(2 * im + 0.5) : 0; sp->imK = (float)im; sp->hlK = (float)hl; sp->consK = (float)cons; sp->homeoK = (float)homeo; sp->hebbK = (float)hebb; sp->btspK = (float)btsp;
  sp->labv = LAB; sp->labv.A += 0.5 * (double)sp->hebbK; brain_lab_ready(&sp->labv); sp->lab = &sp->labv; sp->labMv = LAB_M; sp->labMv.A += 0.5 * (double)sp->hebbK; brain_lab_ready(&sp->labMv); sp->labM = &sp->labMv;
  for (int k = 0; k < nH; k++) sp->sys[k] = 1;
  spec_systems(sp); t->block = plat_alloc_aligned(brain_block_size(sp)); memset(t->block, 0, brain_block_size(sp)); brain_init(&t->b, sp, t->block); rule_init(&t->R, "tdc");
}
#endif
enum { ARM_V4, ARM_V3, ARM_RAND, ARM_DREAM, ARM_MODES };
#define GYM_MAXF 96
// B4_BODY=1 (or its settings, brain4_body.h): a body map beside every mind: its acts go to the task through it (the v4 and modes arms).
// B4_ROUTE="body=0.5" (brain4_route.h; with B4_BODY): the mind has a gate output a routed module and chooses, thought by thought, how much of the module is used; the number is the gate at birth. B4_ROUTE_FORCE="body=1": gates held (a probe). B4_ROUTE_PICK="body=600": the module all or nothing by blocks, chosen in the life by its own reward (b4r_pick; the modes arm). Wired here: body (the body map).
static B4R ROUTE; static int RV2 = 0; /* B4_ROUTE_V2="hold,lr": body's gate is the learned one (b4r_learn: all or nothing, its own rate; it reads 1, how well the map explains its moved senses, and the mind's gate output); B4_ROUTE_V2FILE: its gates read from there at the start if there, and written there after a raising (--save) */ static int RBODY = -1, RKEY = 0; /* B4_ROUTE_KEY=1: body's gate is 0 and its blocks stand still while the map has no moved sense (b4r_active); B4_ROUTE_PICKSET="marg,thin": b4r_pick_set */ /* ROUTE.n: 0 when off */
static float body_gate(B4R *rt, B4Y *y, const float *out, int no) { int ix[GYM_NACT]; const int k = b4y_moved(y, ix, GYM_NACT); if (RKEY || RV2) b4r_active(rt, RBODY, k > 0); if (!RV2) return b4r_gate(rt, RBODY, out, GYM_NACT); float ev = 0; for (int q = 0; q < k; q++) ev += b4y_explained(y, ix[q]); const float x[3] = {1.f, k ? ev / (float)k : 0.f, out[GYM_NACT]}; return b4r_gate2(rt, RBODY, x, out[no + 1] /* B4O_DELTA */); }
static B4Y *body_new(void) { const char *e = getenv("B4_BODY"); if (!e || !*e || (*e == '0' && !e[1])) return NULL; B4YSet s = b4y_set_default(); if (!(*e == '1' && !e[1]) && !b4y_set_parse(&s, e)) { fprintf(stderr, "b4_gym: a setting in B4_BODY is not known\n"); exit(2); } return b4y_new(GYM_NOBS, GYM_NACT, s); }
typedef struct Life { Gym g; int idx; uint32_t seed; Rng r; B4 *b; B4Y *y; B4R rt; B4E *e; /* (--arm v4, B4M_EPI) an episodic memory beside it (brain4_epi.h) */ float rew, act[GYM_NACT]; double lastEff, lastAcc, lastH2; int lastN;
  int prob, wait, exAt; uint16_t pst[GYM_MAXP]; int8_t pex[GYM_MAXP]; // changes of problem: the problem it is in, whether the expert in charge has yet to change since, who was in charge at the change; each problem's first trial and the expert in charge at its end
#ifdef GYM_WITH_V3
  V3 v3;
#endif
 int8_t famEx[GF_N]; uint8_t famSeen[GF_N]; int ai; /* which of --arms it is (its results are kept at ai * GF_N + its family) */ } Life;
typedef struct Acc { GymRes *r; int n, cap; } Acc;
// After a change of problem (SWITCH lines): how many trials until the expert in charge changes (experts only), how many of the first
// 10 trials are right (any learner), the same where the rule has been met before (the families whose two rules take turns, from the
// third problem on), and how often the expert in charge at a problem's end is the one that ended the same rule's last turn and not
// the one that ended the other rule's.
typedef struct Sw { double *tts; int nT, capT, changes, f10n, f10r, r10n, r10r, exN, exOk; double exEnd, exSpawn, recSw, recNew, recLow, recDir, exLost, exSw, recMerge, recPrune, seqHit; int lives; } Sw;
#define GYM_MAXA 16 // --arms: so many minds and ways of living side by side in one run (one GPU launch a thought for all)
static Sw SW[GYM_MAXA * GF_N];
static void sw_tts(int fam, int trials) { Sw *w = &SW[fam]; if (w->nT == w->capT) { w->capT = w->capT ? w->capT * 2 : 256; w->tts = realloc(w->tts, sizeof(double) * (size_t)w->capT); if (!w->tts) abort(); } w->tts[w->nT++] = trials; }
static Acc ACC[GYM_MAXA * GF_N];
static double CS[8], CS2[8]; static int CN[8]; static const char *CNAME[8] = {"part_first", "part_second", "part_later", "mix_new", "mix_new_met", "mix_new_n", "mix_again", "mix_new_first10"}; // compose (gym.h GymRes cmp): trials to criterion at a part's first block, its second, its later ones; at a mix's first meeting (and the share met, how many, the share right in its first 10 trials); at a mix met again
static void acc_add(int fam, const GymRes *r) { Acc *a = &ACC[fam]; if (a->n == a->cap) { a->cap = a->cap ? a->cap * 2 : 64; a->r = realloc(a->r, sizeof(GymRes) * (size_t)a->cap); if (!a->r) abort(); } a->r[a->n++] = *r; }
// The planner's arm (brain4_plan.h; --arm dream --pset "..."): every life is its own learner on the CPU, so whole lives run side by
// side in --threads threads; a life's result does not depend on which thread ran it or when.
typedef struct DreamJob { int nL, N, nF, LIFE, next; const int *fams; uint32_t seed0; B4PSet set; GymRes *res; int *fam; pthread_mutex_t mu; int modes; B4Set set4; B4MSet mset; double *ms, *tl; int K; double *cu; const char *load, *retune; double *xs; uint32_t *sd;  double *sga; /* each life's gains into the core at its end, a sense each (B4Set gainK) */ } DreamJob; // load, retune (the modes arm with --load): every life's habit starts from that mind, with --set's settings over its own and its fast links empty // K (--mcurric, the modes arm): each of the N minds lives K stretches of LIFE thoughts, the families in turn (the same mind, planner and accounts all through); cu: each stretch's numbers (CU_N)
#define CU_N 10
// The mode arbiter's arm (brain4_modes.h; --arm modes --set "..." --pset "..." --mset "..."): the same pool. ms: each life's account
// (b4m_stat 0..13); tl: every 1000 thoughts, its thoughts so far in each mode, its two uncertainties, and the reward so far.
#define MS_N 26
#define XS_N 10 // tool, toolwarm (the modes arm): a life's changes of the expert in charge before and after thought GYM_TOOLW_WARM, the share of the thoughts after it under the expert then in charge, how well the direct links (slow and fast together) from the food's direction to the two moving acts of the expert in charge fit the turn its life drew (1: the turn itself; 0: nothing of it) at thoughts WARM, LATE and the end, their size at the three, and its experts at the end
static void tool_fit(const B4K *k, int ex, int rot, double *fit, double *size) { const int NO_ = k->s.no, nS = k->s.ni * NO_; double M[2][2], I[2][2], d = 0, mm = 0; // the act that moves it toward the food: the food's direction turned back by the life's turn
  for (int i = 0; i < 2; i++) { const int s = i ? GO_FY : GO_FX; double x = i == 0, y = i == 1; for (int q = 0; q < rot; q++) { const double t = x; x = y; y = -t; } I[0][i] = x; I[1][i] = y;
    for (int o = 0; o < 2; o++) { M[o][i] = (double)k->th[k->oSmu + ex * nS + s * NO_ + o] + (double)k->th[k->oFmu + ex * nS + s * NO_ + o]; d += M[o][i] * I[o][i]; mm += M[o][i] * M[o][i]; } }
  *size = sqrt(mm); *fit = mm > 0 ? d / (sqrt(mm) * sqrt(2.)) : 0; }
#define TL_N 9
static B4M *dream_modes(const DreamJob *J, uint32_t seed) { if (!J->load) return b4m_new(J->set4, J->set, J->mset, seed);
  B4 *b = b4_load_path(J->load); if (!b) { fprintf(stderr, "b4_gym: %s is not a mind this build can load\n", J->load); exit(2); } { B4Set w = b->set; b4_set_parse(&w, J->retune ? J->retune : ""); if (w.ex > b->set.ex || w.sit != b->set.sit) { B4 *n = b4_room(b, w.ex, w.sit); if (!n) { fprintf(stderr, "b4_gym: no room for ex=%d,sit=%d in %s\n", w.ex, w.sit, J->load); exit(2); } b4_free(b); b = n; } } /* --set asks for more experts or for situations than the mind was made with: more room first (b4_room) */ const B4Set own = b->set; b4_retune(b, J->retune); b4_fast_clear(b); B4M *m = b4m_adopt(b, J->set, J->mset, seed); const char *w2 = getenv("B4M_WAY2"); if (w2 && *w2 && !(*w2 == '@' ? b4m_ways(m, &own, w2 + 1) : b4m_ways(m, NULL, w2))) { fprintf(stderr, "b4_gym: a setting in B4M_WAY2 is not known\n"); exit(2); } /* B4M_WAY2: a second way of living for the arbiter to choose from by situation (b4m_ways), read over --set's; with @ in front, over the mind's own settings as loaded */ { const char *ep = getenv("B4M_EPI"); if (ep && *ep && !b4m_epi(m, *ep == '1' && !ep[1] ? NULL : ep)) { fprintf(stderr, "b4_gym: a setting in B4M_EPI is not known\n"); exit(2); } } { const char *sl = getenv("B4M_EPI_SLOTS"); if (sl && *sl && b4m_store(m)) { int v[8], n = 0; for (const char *p = sl; *p && n < 8;) { v[n++] = (int)strtol(p, (char **)&p, 10); if (*p == ',') p++; } b4e_slots(b4m_store(m), v, n); } } /* B4M_EPI: an episodic memory beside the habit (b4m_epi; "1": its defaults); B4M_EPI_SLOTS: the senses it may tell its recall in (b4e_slots; with inform=1) */ return m; }
static void *dream_worker(void *arg) { DreamJob *J = arg;
  for (;;) { pthread_mutex_lock(&J->mu); const int i = J->next++; pthread_mutex_unlock(&J->mu); if (i >= J->nL) return NULL;
    const uint32_t seed = J->seed0 + (uint32_t)(i % J->N); float rew = 0, zero[GYM_NACT] = {0};
    if (J->modes && J->K > 0) { B4M *m = dream_modes(J, seed); const B4K *k = &b4m_habit(m)->k; double pz[8] = {0}; if (i == 0 && getenv("B4M_JUDGE")) b4m_trace(m, stderr); /* B4M_JUDGE=1: mind 0's blocks as the arbiter judged them, on stderr */
      for (int j = 0; j < J->K; j++) { const int fam = J->fams[j % J->nF]; Gym g; gym_init(&g, fam, rng_mix(seed, (uint32_t)j)); rew = 0; if (i == 0 && getenv("B4M_JUDGE")) fprintf(stderr, "STRETCH %d %s\n", j, GYM_FAMS[fam].name); int sitMost = 0; double inSit[33] = {0};
        for (int t = 0; t < J->LIFE; t++) { const float *a = b4m_step(m, g.obs, rew, 0); rew = gym_step(&g, a ? a : zero); if (k->s.sit > 0) inSit[(int)k->sitS[k->s.sit * B4_SITS]] += 1; else inSit[(int)k->out[B4O_EXCUR]] += 1; }
        for (int q = 1; q < 33; q++) if (inSit[q] > inSit[sitMost]) sitMost = q;
        GymRes r; gym_result(&g, &r); gym_free(&g); double *c = J->cu + ((size_t)i * J->K + j) * CU_N, z[8] = {b4m_stat(m, 0), b4m_stat(m, 1), b4m_stat(m, 2), b4m_stat(m, 3), b4m_stat(m, 4), b4m_stat(m, 11), b4m_stat(m, 5), b4m_stat(m, 6)};
        c[0] = r.eff; for (int q = 0; q < 8; q++) { c[1 + q] = z[q] - pz[q]; pz[q] = z[q]; } c[9] = sitMost + 100 * (inSit[sitMost] / J->LIFE > 0.999 ? 99 : (int)(100 * inSit[sitMost] / J->LIFE)); }
      J->ms[(size_t)i * MS_N] = k->s.sit > 0 ? k->sitS[k->s.sit * B4_SITS + 4] : 0; J->ms[(size_t)i * MS_N + 1] = k->s.sit > 0 ? k->sitS[k->s.sit * B4_SITS + 5] : 0; J->ms[(size_t)i * MS_N + 2] = k->s.sit > 0 ? k->sitS[k->s.sit * B4_SITS + 6] : 0; J->ms[(size_t)i * MS_N + 3] = k->E > 1 ? k->hdr[B4H_EXN] : 1; J->ms[(size_t)i * MS_N + 4] = k->hdr[B4H_EXSW];
      b4m_free(m); J->fam[i] = -1; continue; }
    const int fam = J->fams[(i / J->N) % J->nF]; Gym g; gym_init(&g, fam, rng_mix(seed, 0u));
    if (J->modes) { B4M *m = dream_modes(J, seed); B4Y *y = body_new(); float ya[GYM_NACT]; double sum = 0; B4R rt = ROUTE; if (RV2) b4r_share(&rt, &rt, rng_mix(seed, 0x6A7Eu)); /* a life's own copy of the gates: what it learns of them in the life (lr over 0) is its own */ const int nT = J->LIFE / 1000; const B4K *hk = &b4m_habit(m)->k; double *xs = J->xs + (size_t)i * XS_N; int exWas = 0, exW = 0, same = 0, after = 0; const int tool = fam == GF_TOOL || fam == GF_TOOLW; J->sd[i] = seed;
      for (int t = 0; t < J->LIFE; t++) { const float *a = b4m_step(m, g.obs, rew, 0); if (y && a) { if (RBODY >= 0) b4y_map_gated(y, g.obs, a, body_gate(&rt, y, a, hk->s.no), ya); else b4y_map(y, g.obs, a, ya); a = ya; if (i == 0 && getenv("B4_BODY_TRACE") && (t < 200 || t % 1000 == 0)) { int ix[GYM_NACT]; const int k = b4y_moved(y, ix, GYM_NACT); const float *W = b4y_w(y); fprintf(stderr, "BODY t %d rot %d moved %d:", t, g.rot, k); for (int q = 0; q < k; q++) fprintf(stderr, " %d", ix[q]); fprintf(stderr, " ev"); for (int q = 0; q < GYM_NOBS; q++) if (b4y_explained(y, q) != 0) fprintf(stderr, " %d:%.2f", q, b4y_explained(y, q)); fprintf(stderr, " W"); for (int q = 0; q < GYM_NACT * GYM_NACT; q++) fprintf(stderr, " %.2f", W[q]); fprintf(stderr, "\n"); } } rew = gym_step(&g, a ? a : zero); sum += (double)rew; if (rt.n) b4r_reward(&rt, rew);
        if (tool) { const int ex = (int)hk->hdr[B4H_EXCUR]; if (t > 0 && ex != exWas) xs[t < GYM_TOOLW_WARM] += 1; exWas = ex; if (t == GYM_TOOLW_WARM - 1) { exW = ex; tool_fit(hk, ex, g.rot, xs + 3, xs + 6); } if (t >= GYM_TOOLW_WARM) { after++; same += ex == exW; } if (t == GYM_TOOLW_LATE - 1) tool_fit(hk, ex, g.rot, xs + 4, xs + 7); if (t == J->LIFE - 1) { tool_fit(hk, ex, g.rot, xs + 5, xs + 8); xs[2] = after ? (double)same / after : 0; xs[9] = hk->E > 1 ? hk->hdr[B4H_EXN] : 1; } }
        if (t == J->LIFE - 1 && J->sga) for (int c = 0; c < GYM_NOBS; c++) J->sga[(size_t)i * GYM_NOBS + c] = exp((double)hk->sgain[c]);
        if ((fam == GF_MEMORY || fam == GF_MEMLONG || fam == GF_FLICK || fam == GF_DISTRACT) && t == J->LIFE - 1) for (int c = 0; c < 4; c++) xs[c] = exp((double)hk->sgain[GO_C0 + g.perm[c]]); // (B4Set gainK) the gains into the core of the four cue senses at the life's end: the two that carry the cue, then the two that flicker in flick and distract
        if (t % 1000 == 999 && t / 1000 < nT) { double *q = J->tl + ((size_t)i * nT + t / 1000) * TL_N; q[0] = b4m_stat(m, 0); q[1] = b4m_stat(m, 1); q[2] = b4m_stat(m, 2); q[3] = b4m_stat(m, 7); q[4] = b4m_stat(m, 8); q[5] = sum; q[6] = b4m_stat(m, 14); q[7] = b4m_stat(m, 15); q[8] = b4m_stat(m, 16); } }
      for (int q = 0; q < MS_N; q++) J->ms[(size_t)i * MS_N + q] = b4m_stat(m, q); b4m_free(m); if (y) { int ix[GYM_NACT]; fprintf(stderr, "BODYLIFE %s %d changes %d moved %d gate %.4f\n", GYM_FAMS[fam].name, i, b4y_changes(y), b4y_moved(y, ix, GYM_NACT), RBODY >= 0 ? b4r_mean(&rt, RBODY) : 1.0); } b4y_free(y); }
    else { B4P *p = b4p_new(J->set, rng_mix(seed, 77u));
      for (int t = 0; t < J->LIFE; t++) { const float *a = b4p_step(p, g.obs, rew, 0); rew = gym_step(&g, a ? a : zero); }
      b4p_free(p); }
    gym_result(&g, &J->res[i]); J->fam[i] = fam; gym_free(&g); } }
static void run_dream(int nL, int N, int nF, const int *fams, int LIFE, uint32_t seed0, B4PSet set, int threads, int modes, B4Set set4, B4MSet mset, int mtrace, int K, const char *load, const char *retune) {
  if (modes && K > 0) nL = N;
  DreamJob J = {nL, N, nF, LIFE, 0, fams, seed0, set, malloc(sizeof(GymRes) * (size_t)nL), malloc(sizeof(int) * (size_t)nL), PTHREAD_MUTEX_INITIALIZER, modes, set4, mset, calloc((size_t)nL * MS_N, sizeof(double)), calloc((size_t)nL * (size_t)(LIFE / 1000 + 1) * TL_N, sizeof(double)), modes ? K : 0, calloc((size_t)nL * (size_t)(K > 0 ? K : 1) * CU_N, sizeof(double)), modes ? load : NULL, retune, calloc((size_t)nL * XS_N, sizeof(double)), calloc((size_t)nL, sizeof(uint32_t))}; J.sga = calloc((size_t)nL * GYM_NOBS, sizeof(double)); pthread_t th[64]; if (threads > 64) threads = 64; if (threads < 1) threads = 1;
  for (int k = 0; k < threads; k++) pthread_create(&th[k], NULL, dream_worker, &J);
  for (int k = 0; k < threads; k++) pthread_join(th[k], NULL);
  if (modes && K > 0) { // a line a stretch (the minds' mean): efficiency, the share of thoughts in each mode, the planner's learning steps and multiply-adds, the habit's, thread seconds; the share of minds in the same situation (the one they were in most) as in this family's last stretch, and the share of the stretch spent in it
    const int R = (K + nF - 1) / nF;
    for (int j = 0; j < K; j++) { double a[CU_N] = {0}, same = 0, held = 0; int nS = 0; for (int i = 0; i < nL; i++) { const double *c = J.cu + ((size_t)i * K + j) * CU_N; for (int q = 0; q < CU_N; q++) a[q] += c[q] / nL; held += ((int)c[9] / 100) / 100.0 / nL; if (j >= nF) { nS++; same += (int)c[9] % 100 == (int)(c - (size_t)nF * CU_N)[9] % 100; } }
      printf("MCUR %d round %d %s eff %.4f sleep %.3f invest %.3f plan %.3f planner_steps %.0f planner_Gflop %.2f habit_Gflop %.2f habit_s %.1f planner_s %.1f same_situation %.3f in_it %.2f\n", j, j / nF, GYM_FAMS[fams[j % nF]].name, a[0], a[1] / LIFE, a[2] / LIFE, a[3] / LIFE, a[4], a[5] / 1e9, a[6] / 1e9, a[7], a[8], nS ? same / nS : -1., held); }
    for (int r = 0; r < R; r++) { double a[CU_N] = {0}; int n = 0; for (int j = r * nF; j < (r + 1) * nF && j < K; j++) for (int i = 0; i < nL; i++) { const double *c = J.cu + ((size_t)i * K + j) * CU_N; for (int q = 0; q < CU_N; q++) a[q] += c[q]; n++; }
      printf("MROUND %d eff %.4f sleep %.3f invest %.3f plan %.3f planner_steps_a_stretch %.0f planner_Gflop_a_stretch %.2f habit_Gflop_a_stretch %.2f\n", r, a[0] / n, a[1] / n / LIFE, a[2] / n / LIFE, a[3] / n / LIFE, a[4] / n, a[5] / n / 1e9, a[6] / n / 1e9); }
    { double a[5] = {0}; for (int i = 0; i < nL; i++) for (int q = 0; q < 5; q++) a[q] += J.ms[(size_t)i * MS_N + q] / nL; printf("MSIT situations %.2f changes_of_situation %.1f registered %.2f experts %.2f changes_of_expert %.1f\n", a[0], a[1], a[2], a[3], a[4]); }
    free(J.res); free(J.fam); free(J.ms); free(J.tl); free(J.cu); return; }
  for (int i = 0; i < nL; i++) acc_add(J.fam[i], &J.res[i]);
  if (modes) for (int q = 0; q < nF; q++) { const int f = fams[q]; double m[GYM_NOBS] = {0}; int n = 0; // SGA: each sense's mean gain into the core at the lives' ends, a family a line (in the order of gym.h's GO_ list)
    for (int i = 0; i < nL; i++) if (J.fam[i] == f) { n++; for (int c = 0; c < GYM_NOBS; c++) m[c] += J.sga[(size_t)i * GYM_NOBS + c]; }
    int any = 0; for (int c = 0; c < GYM_NOBS; c++) any |= n && m[c] / n < 0.9995; if (any) { printf("SGA %s", GYM_FAMS[f].name); for (int c = 0; c < GYM_NOBS; c++) printf(" %.3f", m[c] / n); printf("\n"); } }
  if (modes) for (int q = 0; q < nF; q++) { const int f = fams[q]; if (f != GF_MEMORY && f != GF_MEMLONG && f != GF_FLICK && f != GF_DISTRACT) continue; // a line a life (SGL: its seed, the four cue senses' gains into the core, its efficiency), then SGX: the mean gain of the two cue senses and of the two others (standard errors)
    double a[2] = {0}, a2[2] = {0}; int n = 0; for (int i = 0; i < nL; i++) if (J.fam[i] == f) { const double *x = J.xs + (size_t)i * XS_N, c = (x[0] + x[1]) / 2, o = (x[2] + x[3]) / 2; n++; printf("SGL %s %u %.4f %.4f %.4f %.4f | %.3f\n", GYM_FAMS[f].name, J.sd[i], x[0], x[1], x[2], x[3], (double)J.res[i].eff); a[0] += c; a2[0] += c * c; a[1] += o; a2[1] += o * o; }
    if (n) { printf("SGX %s:", GYM_FAMS[f].name); for (int k = 0; k < 2; k++) { const double m = a[k] / n, v = a2[k] / n - m * m; printf(" %s %.3f (%.3f)", k ? "others" : "cue_senses", m, n > 1 ? sqrt((v > 0 ? v : 0) / (n - 1)) : 0.); } printf("\n"); } }
  if (modes) for (int q = 0; q < nF; q++) { const int f = fams[q]; if (f != GF_TOOL && f != GF_TOOLW) continue; double a[XS_N] = {0}, a2[XS_N] = {0}; int n = 0; // tool and toolwarm: a line a life (TOOLL: its seed, the eight numbers of TOOLW, the ten of TOOLX, its efficiency), then TOOLX: the means of the ten (standard errors)
    for (int i = 0; i < nL; i++) if (J.fam[i] == f) { const double *x = J.xs + (size_t)i * XS_N; n++; printf("TOOLL %s %u", GYM_FAMS[f].name, J.sd[i]); for (int k = 0; k < 8; k++) printf(" %.4f", (double)J.res[i].cmp[k]); printf(" |"); for (int k = 0; k < XS_N; k++) { printf(" %.3f", x[k]); a[k] += x[k]; a2[k] += x[k] * x[k]; } printf(" | %.3f\n", (double)J.res[i].eff); }
    if (n) { static const char *XN[XS_N] = {"expert_changes_after", "expert_changes_warm", "share_after_under_warm_expert", "fit_warm_end", "fit_8000", "fit_end", "size_warm_end", "size_8000", "size_end", "experts_end"}; printf("TOOLX %s:", GYM_FAMS[f].name); for (int k = 0; k < XS_N; k++) { const double m = a[k] / n, v = a2[k] / n - m * m; printf(" %s %.3f (%.3f)", XN[k], m, n > 1 ? sqrt((v > 0 ? v : 0) / (n - 1)) : 0.); } printf("\n"); } }
  if (modes) { const int nT = LIFE / 1000; double all[MS_N] = {0};
    for (int q = 0; q < nF; q++) { double a[MS_N] = {0}; int n = 0; for (int i = 0; i < nL; i++) if (J.fam[i] == fams[q]) { n++; for (int k = 0; k < MS_N; k++) { a[k] += J.ms[(size_t)i * MS_N + k]; all[k] += J.ms[(size_t)i * MS_N + k]; } } if (!n) continue; for (int k = 0; k < MS_N; k++) a[k] /= n;
      printf("MODES %s sleep %.3f invest %.3f plan %.3f planner_steps %.0f planner_Gflop %.2f habit_Gflop %.2f habit_s %.1f planner_s %.1f habit_unc %.2f model_unrel %.2f mode_changes %.1f searches %.0f rethinks %.0f reward_per_1000_habit %.1f planner %.1f acts_steer_senses %.2f way2 %.3f way_changes %.1f\n", GYM_FAMS[fams[q]].name, a[0] / LIFE, a[1] / LIFE, a[2] / LIFE, a[3], a[4] / 1e9, a[11] / 1e9, a[5], a[6], a[7], a[8], a[10], a[13], a[12], a[0] + a[1] > 0 ? 1000 * (a[14] + a[15]) / (a[0] + a[1]) : 0., a[2] > 0 ? 1000 * a[16] / a[2] : 0., a[17], a[20] / LIFE, a[21]);
      if (a[24] > 0) printf("EPI %s recalled_acts %.4f stored %.0f merged %.0f\n", GYM_FAMS[fams[q]].name, a[23] / LIFE, a[24], a[25]); // an episodic memory (B4M_EPI): the share of thoughts a recalled act was made, moments stored and merged, a life
      if (mtrace) for (int i = 0; i < nL; i++) if (J.fam[i] == fams[q]) { printf("MT %s %u", GYM_FAMS[fams[q]].name, seed0 + (uint32_t)(i % N)); double pz[TL_N] = {0}; for (int t = 0; t < nT; t++) { const double *z = J.tl + ((size_t)i * nT + t) * TL_N; const double dh = z[0] + z[1] - pz[0] - pz[1], dp = z[2] - pz[2]; printf(" | %c%c %.2f %.2f h %.0f p %.0f", dp > 500 ? 'P' : dp > 0 ? 'p' : '.', z[1] - pz[1] > 500 ? 'I' : z[1] - pz[1] > 0 ? 'i' : '.', z[3], z[4], dh > 0 ? 1000 * (z[6] + z[7] - pz[6] - pz[7]) / dh : 0., dp > 0 ? 1000 * (z[8] - pz[8]) / dp : 0.); memcpy(pz, z, sizeof pz); } printf("\n"); } }
    for (int k = 0; k < MS_N; k++) all[k] /= nL;
    printf("MODESALL sleep %.3f invest %.3f plan %.3f planner_steps %.0f planner_Gflop %.2f habit_Gflop %.2f habit_s %.1f planner_s %.1f searches %.0f rethinks %.0f\n", all[0] / LIFE, all[1] / LIFE, all[2] / LIFE, all[3], all[4] / 1e9, all[11] / 1e9, all[5], all[6], all[13], all[12]); }
  free(J.res); free(J.fam); free(J.ms); free(J.tl); free(J.cu); free(J.xs); free(J.sd); }
static int cmpd(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }
static double median(double *v, int n) { if (!n) return 0; qsort(v, (size_t)n, sizeof(double), cmpd); return n & 1 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2; }
static double now_s(void) { struct timespec a; clock_gettime(CLOCK_MONOTONIC, &a); return (double)a.tv_sec + (double)a.tv_nsec / 1e9; }
static const char *arg(int argc, char **argv, const char *k, const char *d) { for (int i = 1; i < argc - 1; i++) if (!strcmp(argv[i], k)) return argv[i + 1]; return d; }
static int has(int argc, char **argv, const char *k) { for (int i = 1; i < argc; i++) if (!strcmp(argv[i], k)) return 1; return 0; }
#define GYM_MAXG 8
// "name,name*3,..." (or all, train, heldout) into a list of families (a family named more than once, or as name*3, has that weight in a --curric round). Returns how many, or -1.
static int fams_parse(const char *famS, int *fams) { int nF = 0;
  if (!strcmp(famS, "all") || !strcmp(famS, "train") || !strcmp(famS, "heldout")) { for (int f = 0; f < GF_N; f++) if (GYM_FAMS[f].heldout < 2 && (!strcmp(famS, "all") || GYM_FAMS[f].heldout == !strcmp(famS, "heldout"))) fams[nF++] = f; return nF; } // (a near neighbour or a probe, heldout 2, is in none of the three: it is named)
  char buf[1024]; snprintf(buf, sizeof buf, "%s", famS); char *sv = NULL; for (char *p = strtok_r(buf, ",", &sv); p; p = strtok_r(NULL, ",", &sv)) { int w = 1; char *st = strchr(p, '*'); if (st) { *st = 0; w = atoi(st + 1); } const int f = gym_fam(p); if (f < 0 || w < 1) { fprintf(stderr, "b4_gym: no family %s (--list)\n", p); return -1; } for (int q = 0; q < w; q++) { if (nF == GYM_MAXF) { fprintf(stderr, "b4_gym: more than %d families in --fams\n", GYM_MAXF); return -1; } fams[nF++] = f; } }
  return nF; }
int main(int argc, char **argv) {
  if (has(argc, argv, "--list")) { for (int f = 0; f < GF_N; f++) printf("%-13s %-8s %s\n", GYM_FAMS[f].name, GYM_FAMS[f].heldout == 1 ? "held-out" : GYM_FAMS[f].heldout ? "near" : "training", GYM_FAMS[f].what); return 0; }
  const char *armS = arg(argc, argv, "--arm", "v4"), *famS = arg(argc, argv, "--fams", "all"), *save = arg(argc, argv, "--save", NULL);
  const int arm = !strcmp(armS, "v3") ? ARM_V3 : !strcmp(armS, "rand") ? ARM_RAND : !strcmp(armS, "dream") ? ARM_DREAM : !strcmp(armS, "modes") ? ARM_MODES : ARM_V4, N = atoi(arg(argc, argv, "--n", "32")), LIFE = atoi(arg(argc, argv, "--life", "12000")), K = atoi(arg(argc, argv, "--curric", "0")), SHARE = atoi(arg(argc, argv, "--share", "0"));
  const int TRACE = has(argc, argv, "--trace");
  // --arms "mind.b4@settings|mind2.b4@settings|@settings": several arms in one run, N lives a family each, the same problems for all
  // (a mind's path may be empty: a newborn with those settings). Each arm gets its own ARM line, table and GYMSCORE. Not with --curric.
  // --groups G (with --curric and --share): G learners side by side, N minds each, blended within a group only; group g's seeds are
  // --seed0 + 10000 g (group 0 is the run without --groups); its lines begin "G g", and its mind is saved to <save>.g<g>.
  const char *armsS = arg(argc, argv, "--arms", NULL); char armBuf[4096]; const char *aLoad[GYM_MAXA], *aSet[GYM_MAXA]; int nA = 1; aLoad[0] = arg(argc, argv, "--load", NULL); aSet[0] = arg(argc, argv, "--set", "");
  if (armsS) { nA = 0; snprintf(armBuf, sizeof armBuf, "%s", armsS); char *p = armBuf; while (p && nA < GYM_MAXA) { char *bar = strchr(p, '|'); if (bar) *bar = 0; char *at = strchr(p, '@'); if (!at) { fprintf(stderr, "b4_gym: an arm is mind@settings\n"); return 2; } *at = 0; aLoad[nA] = *p ? p : NULL; aSet[nA] = at + 1; nA++; p = bar ? bar + 1 : NULL; } }
  const int G = atoi(arg(argc, argv, "--groups", "1")) > 1 ? atoi(arg(argc, argv, "--groups", "1")) : 1;
  GYM_VARY = has(argc, argv, "--vary"); // meta-training: the form of outcomes drawn anew in every life of a family that is not held out (gym.h)
  const int SAMEPARTS = has(argc, argv, "--sameparts"); // (with --curric) compose: a mind meets the same parts (their cues and rules) in every stretch; without it each stretch draws its own
  const int SEGTRACE = has(argc, argv, "--segtrace"); // (with --cpu) life 0, a line a thought: the part of the task it is in (tool: lever pressed or not; maze: the fork; sequence: the frame; detour: touching the wall; else the problem), the expert in charge, the evidence against it (nothing known: outcome, senses; the best stored pattern), what it felt
  const uint32_t seed0 = (uint32_t)strtoul(arg(argc, argv, "--seed0", "700000"), NULL, 10); const double noise = atof(arg(argc, argv, "--noise", "0.25"));
  { const char *ge = getenv("B4_ROUTE"), *gf = getenv("B4_ROUTE_FORCE"); if (!b4r_parse(&ROUTE, ge && *ge ? ge : NULL) || (gf && *gf && !b4r_read(&ROUTE, gf, 1)) || (getenv("B4_ROUTE_PICK") && *getenv("B4_ROUTE_PICK") && !b4r_pick(&ROUTE, getenv("B4_ROUTE_PICK")))) { fprintf(stderr, "b4_gym: B4_ROUTE or B4_ROUTE_FORCE is not read\n"); return 2; } RBODY = b4r_find(&ROUTE, "body"); { const char *ke = getenv("B4_ROUTE_KEY"), *ps = getenv("B4_ROUTE_PICKSET"); RKEY = ke && *ke == '1'; { const char *v2 = getenv("B4_ROUTE_V2"), *vf = getenv("B4_ROUTE_V2FILE"); if (v2 && *v2 && RBODY >= 0) { int hold = 100; float lr = 0.05f; sscanf(v2, "%d,%f", &hold, &lr); RV2 = 1; b4r_learn(&ROUTE, hold < 1 ? 1 : hold, lr, 3, 1u); if (vf && *vf) { FILE *tf = fopen(vf, "r"); if (tf) { fclose(tf); if (!b4r_gates_load(&ROUTE, vf)) { fprintf(stderr, "b4_gym: %s does not hold these gates\n", vf); return 2; } } else if (!save) { fprintf(stderr, "missing input %s\n", vf); return 66; } } } } if (ps && *ps) { float mg = 0; int th = 0; sscanf(ps, "%f,%d", &mg, &th); b4r_pick_set(&ROUTE, mg, th); } } if (ROUTE.n != (RBODY >= 0)) { fprintf(stderr, "b4_gym: a module in B4_ROUTE is not wired in the gym (wired: body)\n"); return 2; } }
  B4Set set = b4_set_for(GYM_NOBS, GYM_NACT + ROUTE.n); if (!b4_set_parse(&set, arg(argc, argv, "--set", ""))) { fprintf(stderr, "b4_gym: a setting in --set is not known\n"); return 2; }
  float genes[B4G_N]; const char *gS = arg(argc, argv, "--genes", NULL); // a learner's genes (brain4.h B4G_*), 0 to 1 each, 0.5: the setting as it is
  if (gS) { int q = 0; char buf[512]; snprintf(buf, sizeof buf, "%s", gS); for (char *p = strtok(buf, ","); p && q < B4G_N; p = strtok(NULL, ",")) genes[q++] = (float)atof(p); if (q != B4G_N) { fprintf(stderr, "b4_gym: --genes wants %d numbers\n", B4G_N); return 2; } set = b4_genes_born(set, genes); }
#ifndef GYM_WITH_V3
  if (arm == ARM_V3) { fprintf(stderr, "b4_gym: built without the v3 arm\n"); return 2; }
#endif
  B4PSet pset = b4p_set_for(GYM_NOBS, GYM_NACT + ROUTE.n); if (!b4p_set_parse(&pset, arg(argc, argv, "--pset", ""))) { fprintf(stderr, "b4_gym: a setting in --pset is not known\n"); return 2; }
  B4MSet mset = b4m_set_default(); if (!b4m_set_parse(&mset, arg(argc, argv, "--mset", ""))) { fprintf(stderr, "b4_gym: a setting in --mset is not known\n"); return 2; }
  int fams[GYM_MAXF]; const int nF = fams_parse(famS, fams); if (nF < 1) return 2;
  // --gfams "list|list|..." and --gsets "settings|settings|..." (with --groups): each group's own families and its own settings over
  // --set's (a group past the last one named has the last one's): several recipes side by side in one run.
  static int gF[GYM_MAXG][GYM_MAXF]; int gnF[GYM_MAXG], gVary[GYM_MAXG]; B4Set gSet[GYM_MAXG]; // --gvary "1|1|0": each group's --vary (all as --vary without it)
  { const char *v = arg(argc, argv, "--gvary", NULL); int last = GYM_VARY; for (int g = 0; g < GYM_MAXG; g++) { if (v && *v) { last = *v == '1'; v = strchr(v, '|'); if (v) v++; } gVary[g] = last; } }
  { char fb[4096], sb[4096]; snprintf(fb, sizeof fb, "%s", arg(argc, argv, "--gfams", "")); snprintf(sb, sizeof sb, "%s", arg(argc, argv, "--gsets", "")); char *fp = *fb ? fb : NULL, *sp = *sb ? sb : NULL; const char *fl = NULL, *sl = NULL;
    for (int g = 0; g < GYM_MAXG; g++) { if (fp) { char *bar = strchr(fp, '|'); if (bar) *bar = 0; fl = fp; fp = bar ? bar + 1 : NULL; } if (sp) { char *bar = strchr(sp, '|'); if (bar) *bar = 0; sl = sp; sp = bar ? bar + 1 : NULL; }
      if (fl) { gnF[g] = fams_parse(fl, gF[g]); if (gnF[g] < 1) return 2; } else { gnF[g] = nF; memcpy(gF[g], fams, sizeof fams); }
      gSet[g] = set; if (sl && !b4_set_parse(&gSet[g], sl)) { fprintf(stderr, "b4_gym: a setting in --gsets is not known\n"); return 2; } } }
  const int gpu = arm == ARM_V4 && !has(argc, argv, "--cpu") && b4_gpu_load(NULL);
  // Lives: without --curric, N of each family; with it, N minds that each go through K stretches.
  if (K > 0 && nA > 1) { fprintf(stderr, "b4_gym: --arms is not for --curric\n"); return 2; } if (G > GYM_MAXG) { fprintf(stderr, "b4_gym: at most %d --groups\n", GYM_MAXG); return 2; } if (G > 1 && (K <= 0 || SHARE <= 0)) { fprintf(stderr, "b4_gym: --groups needs --curric and --share\n"); return 2; }
  const int nL = K > 0 ? N * G : N * nF * nA, nSeg = K > 0 ? K : 1; Life *L = calloc((size_t)nL, sizeof(Life)); B4 **list = malloc(sizeof(B4 *) * (size_t)nL); if (!L || !list) abort();
  for (int i = 0; i < nL; i++) { Life *l = &L[i]; l->idx = i; l->seed = seed0 + (uint32_t)(K > 0 ? (has(argc, argv, "--gsame") ? 0 : (i / N) * 10000) + i % N : i % N); /* --gsame: every group has group 0's seeds (the same lives and problems for each recipe) */ l->r.s = rng_mix(l->seed, 77u); l->ai = K > 0 ? 0 : i / (N * nF); const char *load = aLoad[l->ai];
    if (arm == ARM_V4) { if (load) { FILE *f = fopen(load, "rb"); l->b = f ? b4_load(f) : NULL; if (f) fclose(f); if (!l->b) { fprintf(stderr, "b4_gym: %s is not a mind this build can load\n", load); return 2; } b4_retune(l->b, aSet[l->ai]); b4_fast_clear(l->b); /* the mind's own settings, with --set's over them (its sizes stay) */ }
      else { B4Set st = K > 0 ? gSet[i / N] : set; if (armsS) { st = b4_set_for(GYM_NOBS, GYM_NACT + ROUTE.n); if (!b4_set_parse(&st, aSet[l->ai])) { fprintf(stderr, "b4_gym: a setting in --arms is not known\n"); return 2; } } l->b = b4_new(st, NULL, &l->r); if (gS) b4_set_genes(l->b, genes); }
      { const char *ep = getenv("B4M_EPI"); if (ep && *ep) { B4ESet es = b4e_set_default(); if (!b4e_set_parse(&es, *ep == '1' && !ep[1] ? NULL : ep)) { fprintf(stderr, "b4_gym: a setting in B4M_EPI is not known\n"); return 2; } l->e = b4e_new(GYM_NOBS, GYM_NACT, es, rng_mix(l->seed, 0xE9u)); } }
      l->y = body_new(); l->rt = ROUTE; if (RV2) b4r_share(&l->rt, &ROUTE, rng_mix(l->seed, 0x6A7Eu)); /* a raising: the lives share one learner's gates */ list[i] = l->b; }
#ifdef GYM_WITH_V3
    if (arm == ARM_V3) v3_make(&l->v3, &l->r);
#endif
  }
  const double t0 = now_s(); enum { GM = 8 }; if (G > GM) { fprintf(stderr, "b4_gym: at most %d --groups\n", GM); return 2; } static double rfE[GM * GF_N], rfA[GM * GF_N], cumP[GM * GF_N], cumT[GM * GF_N], rfH[GM * GF_N]; static int rfN[GM * GF_N]; /* every problem and trial lived so far, by family (all minds together); a round's second-trial accuracy (pairs, harlow) */ // a --curric round's efficiency and share right at the end, by family
  for (int seg = 0; seg < nSeg; seg++) {
    if (arm == ARM_DREAM || arm == ARM_MODES) { mset.noise = (float)noise; run_dream(nL, N, nF, fams, LIFE, seed0, pset, atoi(arg(argc, argv, "--threads", "6")), arm == ARM_MODES, set, mset, has(argc, argv, "--mtrace"), atoi(arg(argc, argv, "--mcurric", "0")), aLoad[0], aSet[0]); break; }
    for (int i = 0; i < nL; i++) { Life *l = &L[i]; int fam = fams[(i / N) % nF];
      if (K > 0) { const int *gf = gF[i / N], nFg = gnF[i / N]; Rng q = {rng_mix(l->seed, 1000u + (uint32_t)(seg / nFg))}; int ord[GYM_MAXF]; for (int k = 0; k < nFg; k++) ord[k] = k; for (int k = nFg - 1; k > 0; k--) { const int j = rng_int(&q, k + 1), t = ord[k]; ord[k] = ord[j]; ord[j] = t; } fam = gf[ord[seg % nFg]]; if (seg % nFg == 0) { l->lastEff = 0; l->lastAcc = 0; l->lastH2 = 0; l->lastN = 0; } }
      if (K > 0) GYM_VARY = gVary[i / N];
      gym_init_parts(&l->g, fam, rng_mix(l->seed, (uint32_t)seg), SAMEPARTS ? rng_mix(l->seed, 4242u) : rng_mix(l->seed, (uint32_t)seg)); l->prob = 0; l->wait = 0; l->pst[0] = 0; if (l->y) b4y_reset(l->y); /* a new task: a new body */ if (SHARE > 0 && arm == ARM_V4) { b4_fast_clear(l->b); l->rew = 0; } }
    if (SHARE > 0 && arm == ARM_V4 && seg == 0) for (int g = 0; g < G; g++) b4_blend(list + g * N, N); // one learner from the start
    for (int t = 0; t < LIFE; t++) {
      for (int i = 0; i < nL; i++) { Life *l = &L[i];
        if (arm == ARM_V4) { double ev[GYM_NACT]; const uint32_t em = l->e ? b4e_recall(l->e, l->g.obs, l->rew, 0, ev) : 0u; b4_feed(l->b, l->g.obs, (double)l->rew, 0, 0, noise, &l->r, em, em ? ev : NULL); if (!gpu) b4_run(l->b); }
        else if (arm == ARM_RAND) for (int o = 0; o < GYM_NACT; o++) l->act[o] = (float)(2 * rng_next(&l->r) - 1);
#ifdef GYM_WITH_V3
        else { Brain *b = &l->v3.b; memset(b->a, 0, sizeof(float) * NI); memcpy(b->a, l->g.obs, sizeof(float) * GYM_NOBS); brain_predict(b, 0.5); brain_learn_td(b, (double)l->rew, 0.1, 0.1, &l->v3.R); brain_think(b, &l->r, noise, &l->v3.R); for (int o = 0; o < GYM_NACT; o++) l->act[o] = b->a[NI + o]; }
#endif
      }
      if (gpu) b4_gpu_run(list, nL);
      for (int i = 0; i < nL; i++) { Life *l = &L[i]; if (arm == ARM_V4) { for (int o = 0; o < GYM_NACT; o++) l->act[o] = b4_out(l->b)[o]; if (l->e) b4e_wrote(l->e, l->act); if (l->y) { if (RBODY >= 0) b4y_map_gated(l->y, l->g.obs, l->act, body_gate(&l->rt, l->y, b4_out(l->b), l->b->k.s.no), l->act); else b4y_map(l->y, l->g.obs, l->act, l->act); } } const int trWas = l->g.nTr; float tp[9] = {0}, tq[8] = {0}; /* tq: the other senses' part by sense: the constant one, where it is (and touch), the lever's direction, the rest */ // (--segtrace, tool) what the two moving acts' means are made of at this thought: the direct links from the food's direction, from every other sense, the core's part (with the biases); then the act that would move it toward the food
        if (SEGTRACE && i == 0 && arm == ARM_V4 && !gpu && (l->g.fam == GF_TOOL || l->g.fam == GF_TOOLW)) { const B4K *k = &l->b->k; const int ex = (int)k->hdr[B4H_EXCUR], NO_ = k->s.no, nS = k->s.ni * NO_, H = k->s.H; const float *x = l->g.obs;
          if ((t + 1) % 2000 == 0) { printf("SDV %d", t + 1); for (int q = 0; q < GYM_NOBS; q++) printf(" %.5f", k->sdv[q]); printf("\n"); } // each sense's usual squared change (what B4Set fvar goes by)
          for (int o = 0; o < 2; o++) { for (int q = 0; q < GYM_NOBS; q++) { const float w = k->th[k->oSmu + ex * nS + q * NO_ + o] + k->th[k->oFmu + ex * nS + q * NO_ + o]; tp[(q == GO_FX || q == GO_FY ? 0 : 2) + o] += w * x[q]; if (q != GO_FX && q != GO_FY) tq[(q == GO_BIAS ? 0 : q == GO_PX || q == GO_PY || q == GO_TOUCH ? 2 : q == GO_LX || q == GO_LY ? 4 : 6) + o] += w * x[q]; } tp[4 + o] = k->th[k->oBmu + ex * NO_ + o]; for (int c = 0; c < H; c++) tp[4 + o] += k->th[k->oWmu + (ex * NO_ + o) * H + c] * k->h[c]; }
          { float fx = x[GO_FX], fy = x[GO_FY]; for (int q = 0; q < l->g.rot; q++) { const float t = fx; fx = fy; fy = -t; } tp[6] = fx; tp[7] = fy; } tp[8] = k->hdr[B4H_AROUSAL]; }
        l->rew = gym_step(&l->g, l->act);
        if (TRACE && i == 0 && arm == ARM_V4 && !gpu && l->g.nTr != trWas) { const B4K *k = &l->b->k; printf("TR t %d trial %d problem %d ok %d ex %d n %d Dn %.2f %.2f |", t, l->g.nTr, l->g.problem, l->g.ok[l->g.nTr - 1], (int)k->hdr[B4H_EXCUR], (int)k->hdr[B4H_EXN], k->hdr[B4H_RECDN], k->hdr[B4H_RECDS]); // --trace: life 0, a line a trial: each pattern's evidence, recent error and last error
          if (k->s.rec > 0 && k->E > 1) for (int q = 0; q < k->E; q++) if (k->exS[q * B4_EXS] != 0) printf(" %d: D %.2f F %.2f e %.2f |", q, k->recS[q * B4_RCS], k->recS[q * B4_RCS + 1], k->recS[q * B4_RCS + 2]); printf("\n"); }
        if (SEGTRACE && i == 0 && arm == ARM_V4 && !gpu) { const B4K *k = &l->b->k; const Gym *g = &l->g; const int sub = g->fam == GF_TOOL ? g->open : g->fam == GF_MAZE ? g->j : g->fam == GF_SEQ ? g->f : g->fam == GF_DETOUR ? g->touch : g->problem; float top = 0;
          if (k->s.rec > 0 && k->E > 1) for (int q = 0; q < k->E; q++) if (k->exS[q * B4_EXS] != 0 && k->recS[q * B4_RCS] > top) top = k->recS[q * B4_RCS];
          printf("SG %d %d %d %d %.3f %.3f %.3f %.3f %s %d\n", t, sub, g->nTr, (int)k->hdr[B4H_EXCUR], k->hdr[B4H_RECDN], k->hdr[B4H_RECDS], top, l->rew, GYM_FAMS[g->fam].name, (int)k->hdr[B4H_EXN]);
          if (g->fam == GF_TOOL || g->fam == GF_TOOLW) printf("TL %d %d %d %.3f %.3f %.3f %.3f %.3f %d | %.3f %.3f %.3f %.3f %.3f %.3f %.2f %.2f %.2f | %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f\n", t, g->open, g->nTr, hypotf(g->x - g->lx, g->y - g->ly), hypotf(g->x - g->tx, g->y - g->ty), l->act[0], l->act[1], l->act[2], g->steps, tp[0], tp[1], tp[2], tp[3], tp[4], tp[5], tp[6], tp[7], tp[8], tq[0], tq[1], tq[2], tq[3], tq[4], tq[5], tq[6], tq[7]); } // tool: lever pressed, trials, how far the lever and the food are, the three acts, thoughts into the trial
        if (K == 0) { const int ex = arm == ARM_V4 ? (int)b4_out(l->b)[l->b->k.s.no + 15] /* B4O_EXCUR */ : 0, fam = l->ai * GF_N + l->g.fam;
          if (l->wait && ex != l->exAt) { sw_tts(fam, l->g.nTr - l->pst[l->prob]); l->wait = 0; }
          if (l->g.problem != l->prob && l->g.problem < GYM_MAXP) { l->pex[l->prob] = (int8_t)ex; l->prob = l->g.problem; l->pst[l->prob] = (uint16_t)l->g.nTr; l->wait = 1; l->exAt = ex; SW[fam].changes++; } } }
      if (SHARE > 0 && arm == ARM_V4 && t % SHARE == SHARE - 1) for (int g = 0; g < G; g++) b4_blend(list + g * N, N);
      if (t % 1000 == 999 && !has(argc, argv, "--quiet")) fprintf(stderr, "\rstretch %d/%d thought %d/%d (%.0f s)  ", seg + 1, nSeg, t + 1, LIFE, now_s() - t0);
    }
    if (K == 0) for (int i = 0; i < nL; i++) { Life *l = &L[i]; const Gym *g = &l->g; Sw *w = &SW[l->ai * GF_N + g->fam]; const int turns = g->fam == GF_REVERSAL || g->fam == GF_PROBREV || g->fam == GF_CONTEXT; w->lives++;
      for (int p = 1; p <= l->prob; p++) { const int a = l->pst[p], end = p < l->prob ? l->pst[p + 1] : g->nTr; if (end - a < 10) continue; int ok = 0; for (int q = a; q < a + 10; q++) ok += g->ok[q];
        w->f10n += 10; w->f10r += ok; if (turns && p >= 2) { w->r10n += 10; w->r10r += ok; }
        if (turns && p >= 2 && p < l->prob) { w->exN++; w->exOk += l->pex[p] == l->pex[p - 2] && l->pex[p] != l->pex[p - 1]; } }
      if (arm == ARM_V4) { b4_host(l->b); const float *hd = l->b->k.hdr; w->exEnd += l->b->k.E > 1 ? hd[B4H_EXN] : 1; w->exSpawn += hd[B4H_EXSPAWN]; w->recSw += hd[B4H_RECSW]; w->recNew += hd[B4H_RECNEW]; w->recLow += hd[B4H_RECLOW]; w->recDir += hd[B4H_RECDIR]; w->exLost += hd[B4H_EXLOST]; w->exSw += hd[B4H_EXSW]; w->recMerge += hd[B4H_RECMERGE]; w->recPrune += hd[B4H_RECPRUNE]; w->seqHit += hd[B4H_RECSEQHIT]; } }
    if (K > 0 && arm == ARM_V4) for (int g = 0; g < G; g++) { if (L[g * N].b->k.E <= 1) continue; /* (a group of plain brains has no experts to report) */ const int nL = N; Life *const L0 = L; Life *const L = L0 + g * N; int n = 0, same = 0; double exn = 0, sw = 0; // a mind through many families: is the expert in charge at a stretch's end the one that ended this family's last stretch?
      for (int i = 0; i < nL; i++) { Life *l = &L[i]; b4_host(l->b); const float *hd = l->b->k.hdr; const int ex = (int)hd[B4H_EXCUR], fam = l->g.fam; if (l->famSeen[fam]) { n++; same += ex == l->famEx[fam]; } l->famSeen[fam] = 1; l->famEx[fam] = (int8_t)ex; exn += l->b->k.E > 1 ? hd[B4H_EXN] : 1; sw += hd[B4H_EXSW]; }
      double sgn = 0, sgs = 0, c5[5] = {0}; for (int i = 0; i < nL; i++) { const float *hd = L[i].b->k.hdr; sgn += hd[B4H_SGN]; sgs += hd[B4H_SGSUM]; c5[0] += hd[B4H_RECNEW]; c5[1] += hd[B4H_RECMERGE]; c5[2] += hd[B4H_RECPRUNE]; c5[3] += hd[B4H_RECDIR]; c5[4] += hd[B4H_RECLOW]; }
      if (G > 1) printf("G %d ", g); printf("RFEX %d same_expert_as_this_family_last_time %.3f of %d experts %.2f expert_changes_so_far %.1f subgoal_updates %.1f subgoal_felt %.2f registered %.1f merged %.1f pruned %.1f direct %.1f by_low_reward %.1f\n", seg, n ? (double)same / n : -1., n, exn / nL, sw / nL, sgn / nL, sgs / nL, c5[0] / nL, c5[1] / nL, c5[2] / nL, c5[3] / nL, c5[4] / nL); }
    { double cs[8] = {0}; int cn[8] = {0}, any = 0; // compose: this stretch's lives
      for (int i = 0; i < nL; i++) { if (L[i].g.fam != GF_COMPOSE) continue; GymRes r; gym_result(&L[i].g, &r); any = 1; for (int q = 0; q < 8; q++) if (r.cmp[q] >= 0) { cs[q] += (double)r.cmp[q]; cn[q]++; CS[q] += (double)r.cmp[q]; CS2[q] += (double)r.cmp[q] * (double)r.cmp[q]; CN[q]++; } }
      if (any && K > 0) { printf("COMPOSE %d", seg); for (int q = 0; q < 8; q++) printf(" %s %.2f", CNAME[q], cn[q] ? cs[q] / cn[q] : -1.); printf("\n"); } }
    for (int i = 0; i < nL; i++) { Life *l = &L[i]; GymRes r; gym_result(&l->g, &r); acc_add(l->ai * GF_N + l->g.fam, &r); l->lastEff += (double)r.eff; l->lastAcc += (double)r.accLast; l->lastH2 += (double)(r.h2[0] + r.h2[1] + r.h2[2] + r.h2[3]) / 4; l->lastN++; { const int gf = (K > 0 ? i / N : 0) * GF_N + l->g.fam; rfE[gf] += (double)r.eff; rfA[gf] += (double)r.accLast; rfN[gf]++; cumP[gf] += r.problems; cumT[gf] += r.trials; rfH[gf] += l->g.fam == GF_PAIRS ? (double)r.h2[0] : (double)(r.h2[0] + r.h2[1] + r.h2[2] + r.h2[3]) / 4; } gym_free(&l->g); }
    if (K > 0) for (int g = 0; g < G; g++) { const int nF = gnF[g]; if (!(seg % nF == nF - 1 || seg == nSeg - 1)) continue; double e = 0, hi = 0, ac = 0, h2 = 0; char gp[16] = ""; if (G > 1) snprintf(gp, sizeof gp, "G %d ", g); double *cP = cumP + g * GF_N, *cT = cumT + g * GF_N, *fH = rfH + g * GF_N, *fE = rfE + g * GF_N, *fA = rfA + g * GF_N; int *fN = rfN + g * GF_N;
      for (int i = g * N; i < (g + 1) * N; i++) { const double m = L[i].lastN ? L[i].lastN : 1, v = L[i].lastEff / m; e += v; if (v > hi) hi = v; ac += L[i].lastAcc / m; h2 += L[i].lastH2 / m; } printf("%sROUND %d stretches %d mean_eff %.4f best_mind %.4f seconds %.0f right_at_end %.4f harlow_trial2 %.4f\n", gp, seg / nF, seg + 1, e / N, hi, now_s() - t0, ac / N, h2 / N);
      printf("%sRCUM %d", gp, seg / nF); for (int f = 0; f < GF_N; f++) if (cT[f] > 0) printf(" %s %.0f %.0f", GYM_FAMS[f].name, cP[f], cT[f]); printf("\n"); // problems and trials lived so far, all the group's minds together
      for (int f = 0; f < GF_N; f++) if ((f == GF_PAIRS || f == GF_HARLOW) && fN[f]) printf("%sRTRIAL2 %d %s %.4f problems_so_far %.0f\n", gp, seg / nF, GYM_FAMS[f].name, fH[f] / fN[f], cP[f]);
      for (int f = 0; f < GF_N; f++) fH[f] = 0;
      printf("%sRFAM %d", gp, seg / nF); for (int f = 0; f < GF_N; f++) if (fN[f]) { printf(" %s %.3f %.3f", GYM_FAMS[f].name, fE[f] / fN[f], fA[f] / fN[f]); fE[f] = 0; fA[f] = 0; fN[f] = 0; } printf("\n"); fflush(stdout);
      if (save && SHARE > 0 && arm == ARM_V4) { char sp[1100]; if (G > 1) snprintf(sp, sizeof sp, "%s.g%d", save, g); else snprintf(sp, sizeof sp, "%s", save); FILE *f = fopen(sp, "wb"); if (f) { b4_save(L[g * N].b, f); fclose(f); } if (RV2 && getenv("B4_ROUTE_V2FILE")) b4r_gates_save(&ROUTE, getenv("B4_ROUTE_V2FILE")); } } // the shared mind so far (a life that starts from it starts with empty fast links)
  }
  if (!has(argc, argv, "--quiet")) fprintf(stderr, "\n");
  for (int ai = 0; ai < nA; ai++) { double sc[3] = {0, 0, 0}; int ns[3] = {0, 0, 0}; if (armsS) printf("ARM %d %s@%s\n", ai, aLoad[ai] ? aLoad[ai] : "", aSet[ai]);
  for (int q = 0; q < nF; q++) { const int f = fams[q]; int dup = 0; for (int p = 0; p < q; p++) dup |= fams[p] == f; if (dup) continue; const Acc *a = &ACC[ai * GF_N + f]; const GymFam *F = &GYM_FAMS[f]; if (!a->n) continue; double *v = malloc(sizeof(double) * (size_t)a->n), *w = malloc(sizeof(double) * (size_t)a->n);
    int reached = 0, nl = 0; double mean = 0, later = 0, acc = 0, eff = 0, eff2 = 0, h2[4] = {0};
    for (int i = 0; i < a->n; i++) { const GymRes *r = &a->r[i]; const int hit = r->first > 0 && r->first <= F->cap; reached += hit; v[i] = hit ? r->first : F->cap; w[i] = r->first > 0 ? r->firstAt : LIFE; mean += v[i]; if (r->laterN) { later += (double)r->later; nl++; } acc += (double)r->accLast; eff += (double)r->eff; eff2 += (double)r->eff * (double)r->eff; for (int k = 0; k < 4; k++) h2[k] += (double)r->h2[k]; }
    const double n = a->n, m = eff / n, se = a->n > 1 ? sqrt((eff2 / n - m * m > 0 ? eff2 / n - m * m : 0) / (n - 1)) : 0;
    printf("GYM %s %d %d %d %.1f %.1f %.0f %.1f %.3f %.3f %.3f\n", F->name, F->heldout, a->n, reached, median(v, a->n), mean / n, median(w, a->n), nl ? later / nl : -1., acc / n, m, se);
    if (f == GF_TOOLW || f == GF_TOOL) { double c[8] = {0}, e[8] = {0}; for (int i = 0; i < a->n; i++) for (int k = 0; k < 8; k++) { c[k] += (double)a->r[i].cmp[k]; e[k] += (double)a->r[i].cmp[k] * (double)a->r[i].cmp[k]; } for (int k = 0; k < 8; k++) { c[k] /= n; const double v = e[k] / n - c[k] * c[k]; e[k] = a->n > 1 ? sqrt((v > 0 ? v : 0) / (n - 1)) : 0; } // means over lives (standard errors)
      printf("TOOLW %s: toward the food at the warm-up's end %.3f (%.3f); the shut food early %.3f (%.3f) late %.3f (%.3f); at the shut food (share of shut thoughts) early %.3f (%.3f) late %.3f (%.3f); the food once open %.3f (%.3f); opens a 1000 thoughts late %.2f (%.2f) feeds %.2f (%.2f)\n", F->name, c[0], e[0], c[1], e[1], c[2], e[2], c[3], e[3], c[4], e[4], c[5], e[5], c[6], e[6], c[7], e[7]); }
    if (f == GF_HARLOW) printf("HARLOW second-trial accuracy by quarter of the problems: %.3f %.3f %.3f %.3f\n", h2[0] / n, h2[1] / n, h2[2] / n, h2[3] / n);
    { Sw *sw = &SW[ai * GF_N + f]; if (sw->changes) { int in10 = 0; for (int i = 0; i < sw->nT; i++) in10 += sw->tts[i] <= 10; const double md = median(sw->tts, sw->nT), lv = sw->lives ? sw->lives : 1;
        printf("SWITCH %s changes %d expert_changed %.3f within10 %.3f median_trials_to_switch %.1f first10_right %.3f first10_right_seen_rule %.3f right_expert %.3f of %d experts_end %.2f added %.2f recognised %.2f registered %.2f direct %.2f by_low_reward %.2f lost %.2f expert_changes %.2f merged %.2f pruned %.2f by_known_order %.2f\n", F->name, sw->changes, (double)sw->nT / sw->changes, (double)in10 / sw->changes, sw->nT ? md : -1., sw->f10n ? (double)sw->f10r / sw->f10n : -1., sw->r10n ? (double)sw->r10r / sw->r10n : -1., sw->exN ? (double)sw->exOk / sw->exN : -1., sw->exN, sw->exEnd / lv, sw->exSpawn / lv, sw->recSw / lv, sw->recNew / lv, sw->recDir / lv, sw->recLow / lv, sw->exLost / lv, sw->exSw / lv, sw->recMerge / lv, sw->recPrune / lv, sw->seqHit / lv); } }
    if (F->heldout < 2) { sc[F->heldout] += m; ns[F->heldout]++; } free(v); free(w); }
    printf("GYMSCORE train %.4f heldout %.4f\n", ns[0] ? sc[0] / ns[0] : -1., ns[1] ? sc[1] / ns[1] : -1.); }
  if (CN[0]) { printf("COMPOSE all"); for (int q = 0; q < 8; q++) { const double n = CN[q], m = n ? CS[q] / n : -1.; printf(" %s %.2f (%.2f)", CNAME[q], m, n > 1 ? sqrt((CS2[q] / n - m * m > 0 ? CS2[q] / n - m * m : 0) / (n - 1)) : 0.); } printf("\n"); } // means over lives (se)
  fprintf(stderr, "%d lives x %d thoughts in %.0f s (%s)\n", nL, LIFE * nSeg, now_s() - t0, arm != ARM_V4 ? "cpu" : gpu ? "gpu" : "cpu, no gpu");
  if (save && arm == ARM_V4) for (int g = 0; g < G; g++) { const int lo = K > 0 ? g * N : 0, hi = K > 0 ? (g + 1) * N : nL; int best = lo; for (int i = lo + 1; i < hi; i++) if (L[i].lastEff / (L[i].lastN ? L[i].lastN : 1) > L[best].lastEff / (L[best].lastN ? L[best].lastN : 1)) best = i;
    if (SHARE > 0) b4_fast_clear(L[best].b);
    char sp[1100]; if (G > 1) snprintf(sp, sizeof sp, "%s.g%d", save, g); else snprintf(sp, sizeof sp, "%s", save);
    FILE *f = fopen(sp, "wb"); if (!f || !b4_save(L[best].b, f)) { fprintf(stderr, "b4_gym: could not write %s\n", sp); return 1; } fclose(f); fprintf(stderr, "saved mind %d (efficiency %.3f over its last round) to %s\n", best, L[best].lastEff / (L[best].lastN ? L[best].lastN : 1), sp); }
  return 0;
}
