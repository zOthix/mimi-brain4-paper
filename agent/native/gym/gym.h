// Brain Gym (native/findings/brain_gym.md): procedurally generated task families that measure how fast a learner learns. Nothing here
// knows the game or any brain: a task gives GYM_NOBS numbers a thought (what is sensed), takes GYM_NACT numbers back (what is done, each
// -1 to 1) and gives the reward that act brought. Every life of a family draws its own problem (which cues, which side, delays, sizes,
// how its acts move it), so nothing but learning within the life (or having learned how to learn) solves it.
// A family is made of trials, each right or wrong. The measure is sample efficiency: trials until C of the last W trials were right
// (the criterion animal and human studies use), for the first problem and for each later one where the problem changes.
// Families are split into training families (a learner may be tuned, evolved or pretrained on them) and held-out families (never).
#ifndef GOD_GYM_H
#define GOD_GYM_H
#include <stdint.h>
#include "rng.h"
#define GYM_NOBS 24
#define GYM_NACT 3
#define GYM_MAXTR 8192
#define GYM_TOOLW_WARM 4000 // toolwarm: so many thoughts of plain nav before the lever
#define GYM_TOOLW_LATE 8000 // toolwarm: its counts are kept apart before and after this thought
#define GYM_MAXP 1024
#define GYM_PEND 32
#define GYM_G 10 // the grid families' cells a side (wallgrid, gridmaze, walldis: the live demo's world, <demo-src, not released>/field.c FM_GRID)
// Failure and success statistics (FS_*; brain_v4_failmem.md): counted in every life, read nowhere by a learner; gym_result gives them in GymRes fs.
enum { FS_TRIALS, FS_FAIL, FS_BUMP, FS_REBUMP_TR, FS_REBUMP_LIFE, FS_TOUCH, FS_FAILN, FS_FAILEND_REP, FS_JFF, FS_JFF_N, FS_JSS, FS_JSS_N, FS_OK_OK, FS_AFTER_OK, FS_OK_FAIL, FS_AFTER_FAIL, FS_MZ_FOLLOW, FS_MZ_REPEAT, FS_MZ_KNOWN, FS_MZ_ERR, FS_DIS_BEFORE, FS_DIS_AFTER, FS_DIS_N, FS_REACHSTEPS, FS_RC1_STEPS, FS_RC1_FAIL, FS_RC2_STEPS, FS_RC2_FAIL, FS_RC3_STEPS, FS_RC3_FAIL, FS_RC_N1, FS_RC_N2, FS_RC_N3, FS_RC1_TOUCH, FS_RC2_TOUCH, FS_RC3_TOUCH, FS_RC1_BUMP, FS_RC2_BUMP, FS_RC3_BUMP, FS_MR1_ERR, FS_MR2_ERR, FS_MR3_ERR, FS_MR_N1, FS_MR_N2, FS_MR_N3, FS_MRL_ERR, FS_MRL_N, FS_MR1_FIRST, FS_MR3_FIRST, FS_MR_F1, FS_MR_F3, FS_PRE_FAIL, FS_PRE_N, FS_POST_FAIL, FS_POST_N, FS_LATE_FAIL, FS_LATE_N, FS_N }; // FS_RC*: wallrecall, the first 10 trials of each phase (wall A, wall B, wall A again); FS_RC*_TOUCH, _BUMP: wallrecall2, held thoughts and bumps in those trials; FS_MR*: mazerecall (errors and runs in the first 5 runs of maze A, of the mazes between, of maze A again; MRL: A's later runs at its first meeting; MR*_FIRST, MR_F*: first answers that were wrong, and first answers, in the first run of A and of its return); FS_PRE_*, FS_POST_*, FS_LATE_*: walladd, watermove: failed trials and trials in the 1500 thoughts before the change, the 1500 after it, and from thought 9000
// What is sensed. BIAS: always 1. GO: answer now. C0..C3: cues (or the left object's features). RP, RN: what was just felt (the reward's
// good and bad parts). FX, FY: the way to food. PX, PY: where it is. TOUCH: it ran into something. DX, DY: the way to danger, stronger
// when near. AUX: a gate is open. D0..D3: the right object's features. LX, LY: the way to a lever. DEMO, DEMO_R: the side another chose,
// and whether it was fed.
enum { GO_BIAS, GO_GO, GO_C0, GO_C1, GO_C2, GO_C3, GO_RP, GO_RN, GO_FX, GO_FY, GO_PX, GO_PY, GO_TOUCH, GO_DX, GO_DY, GO_AUX, GO_D0, GO_D1, GO_D2, GO_D3, GO_LX, GO_LY, GO_DEMO, GO_DEMO_R };
// What is done. act[0]: left (under 0) or right, or its move's first axis; act[1]: strike (over 0), or its move's second axis; act[2]: press (over 0), or the second half of a 4-way choice.
enum { GF_BANDIT, GF_REVERSAL, GF_DELAY, GF_MEMORY, GF_SEQ, GF_NAV, GF_FORAGE, GF_CUEREW, GF_HARLOW, GF_MAZE, GF_PROBREV, GF_DISTRACT, GF_TOOL, GF_DETOUR, GF_WATER, GF_OBSERVE, GF_BANDIT4, GF_CONTEXT, GF_MATCH, GF_GONOGO, GF_PAIRS, GF_COMPOSE, GF_GEN, GF_TOOLW, GF_MEMLONG, GF_FLICK, GF_PLACE, GF_NAVTURN, GF_WALLGRID, GF_GRIDMAZE, GF_WALLDIS, GF_WALLRECALL, GF_WALLRECALL2, GF_MAZERECALL, GF_WALLADD, GF_WATERMOVE, GF_BANDIT3, GF_CUEMAP5, GF_RELEVANTFEATURE, GF_DELAYMATCH, GF_HIDDENGOAL, GF_CUECORNER, GF_SEQUENCE4, GF_LINEARRULE, GF_N }; // MATCH, GONOGO: training families (added after the first table; they come last so the others keep their numbers)
typedef struct GymFam { const char *name, *what; int heldout /* 0 training, 1 held-out, 2 in neither score, only when named: a near neighbour of a held-out family (pairs) or a probe (compose) */, cont; int W, C; int cap; } GymFam; // cont: a body moving in a field (else cued trials); the criterion: C right of the last W trials; cap: the trials a problem's efficiency is scored against
extern const GymFam GYM_FAMS[GF_N];
// The form of outcomes (native/findings/brain_v4_meta3.md). 0: every family as it is defined (how every table is measured). 1: for
// meta-training only: in every family that is not held out, each life, and each new problem within it, draws its own form of
// outcome: how large a reward is (0.5 to 1.5 times), what a wrong answer costs (nothing for half of them, else 0.1 to 0.5; where the
// answer is a strike, always a cost), and for cued trials how many thoughts late the outcome comes (0 to 2). A held-out family never varies.
extern int GYM_VARY;
// A generated task (family "gen": in neither score; native/findings/brain_v4_meta5.md): a point of a procedural task space made of the
// training families' mechanisms with their numbers free, and of compositions of them. One to three leaves; with more than one, each
// trial is one of them drawn by chance (mode 0: a mix) or all of them in a row, right only when every one was right and paid only at
// its end (mode 1: a chain). A leaf: GL_CUE: nC one-hot cues (2-4), each with its answer among opt options (2: act[0]'s side; 4: with
// act[2]), shown gap thoughts before the answer (0: with it); strike: striking (act[1]) on the one cue that pays. GL_ARM: no cue, opt
// arms paying by chance. GL_PAIR: two new objects every L trials (4-18) side by side, one of them right (strike: one at a time).
// GL_MATCH: matching to sample, gap thoughts between. GL_SEQ: two of three cues, their order. GL_FORK: a maze of L forks (2-8).
// GL_FIELD (alone only): the nav family (strike: forage). The task: late: the outcome comes so many thoughts after the answer (0-12);
// prob: a right answer pays 100%, 90%, 80% of the time and a wrong one the rest (arms: 90/10, 80/20, 70/30); sw: the rule changes
// never, once learned (1), or every B trials (2).
enum { GL_CUE, GL_ARM, GL_PAIR, GL_MATCH, GL_SEQ, GL_FORK, GL_FIELD, GL_N };
typedef struct GymLeaf { uint8_t kind, nC, opt, gap, strike, L; } GymLeaf;
typedef struct GymGen { uint8_t n, mode, late, prob, sw, B; GymLeaf leaf[3]; } GymGen;
typedef struct GymLeafS { int8_t ch[4], map[4]; float objs[2][4], p[4]; int good, pos, best, cue, cue2, side, j, errs, bits; } GymLeafS;
typedef struct Gym {
  int fam; Rng r; int t; float obs[GYM_NOBS]; float pend[GYM_PEND];
  int vary, vD; float kR, kC; Rng rv;              // GYM_VARY's draws for this life (its own stream: the problems drawn are the same with it on or off)
  int nTr; uint8_t *ok, *aux; int *at;            // every trial: right or not, its place in its problem (Harlow), the thought it ended at
  int problem, pTr, hit, extra, block, firstAt; uint8_t ring[32]; uint16_t ttc[GYM_MAXP], pn[GYM_MAXP]; // the problem it is in, its trials so far, the trial its criterion was met (0: not yet); every problem's trials to criterion and trials
  int f, F, iti, D, d, perm[4], map[4], cue, cue2, side, rev, best, pos, errs, j, L; float p[4], objs[2][4]; int good;
  int cblk, cpart, cset[3], cn, cord[8]; uint8_t pk[GYM_MAXP]; // compose: the block it is in, this trial's part, the parts mixed in this block, the order of the round in hand; every problem's kind (a part 0-3, or 16 + a mix)
  float x, y, tx, ty, qx, qy, lx, ly, gx, gy, sp, wc, wm; int rot, steps, lim, tmo, hurt, open, wallV, touch;
  int warm; int cw[24];                            // toolwarm (a probe): whether the trial in hand is a warm-up one, and its counts (gym.c c_step)
  uint8_t wall[GYM_G * GYM_G]; float sx, sy;      // the grid families: walls, the start
  float fs[FS_N]; uint64_t vis[2], bumpT[2], bumpL[2], failEnd[2], lastFail[2], lastOk[2]; int haveFail, haveOk, prevRes, wasTouch, mzLast, dTr, dSteps, rcPh, rcK, rcP4, mrK; uint32_t mzT, mzL; // FS_* counts and their state
  GymGen gen; GymLeafS gl[3]; int gst, gcur, gbad; // a generated task: its point, each leaf's state, the stage of the trial in hand, the leaf in hand, whether a stage of this trial was wrong
  void *bst; // the 8 sealed blind families (gym_blind.c, blind/INTEGRATION.md): the family's own state (NULL for every other family)
} Gym;
typedef struct GymRes { int trials, problems, first, firstAt, laterN; float later, accLast, eff, h2[4], cmp[8], fs[FS_N]; } GymRes; // cmp (compose; -1: none): trials to criterion (the cap where never met) at a part's first block, its second, its third and later; at each mix's first meeting, the share of those met, how many there were; at mixes met again; the share right in a mix's first 10 trials // first: trials to the first problem's criterion (0: never met); firstAt: the thought it was met at; later: mean trials to criterion over the later problems (one never met counts as the cap); accLast: share right over the last quarter of its trials; eff: 0 to 1; h2: Harlow's second-trial accuracy by quarter of its problems
int gym_fam(const char *name); // -1: none of that name
void gym_init(Gym *g, int fam, uint32_t seed);
void gym_init_parts(Gym *g, int fam, uint32_t seed, uint32_t partSeed); // compose: the parts (their cues and rules) drawn from partSeed, so that lives given the same one meet the same parts; all else from seed (gym_init: partSeed = seed)
#define GYM_COMPOSE_PURE 20 // compose: so many blocks of one part each (5 rounds of the 4 parts) before the mixes
void gym_blind_init(Gym *g, int fam, uint32_t seed); // gym_blind.c: a life of one of the sealed blind families (fam GF_BANDIT3 on)
float gym_blind_step(Gym *g, const float *act);
void gym_gen_fix(GymGen *s); // into the space: every number in its range, what a leaf does not use at 0, leaves that cannot be told apart or share cue places changed to arms
float gym_gen_size(const GymGen *s); // how big a generated task is: its cues, options, waits, changes, chance, forks and stages added up
void gym_init_gen(Gym *g, const GymGen *s, uint32_t seed); // a life of a generated task (s is fixed first); a field leaf is a life of nav or forage (g->fam says which)
float gym_step(Gym *g, const float *act); // act answers g->obs; returns what is felt now, and g->obs is what is sensed next
void gym_result(const Gym *g, GymRes *res);
void gym_free(Gym *g);
#endif
