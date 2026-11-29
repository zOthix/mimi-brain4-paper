// Brain Gym's task families (gym.h).
#include "gym.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
const GymFam GYM_FAMS[GF_N] = {
  // The criteria (C right of the last W) are set so that an agent acting at random meets one in about 1 life in 100 or fewer over a
  // problem's cap (b4_gym --arm rand; native/findings/brain_gym.md): 26 of 30 where a problem runs for hundreds of trials, 18 of 20
  // where it is short.
  // training families
  {"bandit", "two arms that pay by chance (0.7-0.9 against 0.1-0.3); the better arm changes sides unannounced every 40-80 trials", 0, 0, 20, 18, 80},
  {"reversal", "two cues, each with its side; the rule reverses once it is learned (serial reversal)", 0, 0, 30, 26, 200},
  {"delay", "two cues, each with its side; the reward comes 4-12 thoughts after the answer", 0, 0, 30, 26, 600},
  {"memory", "a cue, then 2-6 thoughts of nothing, then the answer (delayed response)", 0, 0, 30, 26, 600},
  {"sequence", "two of three cues in a row; the answer depends on their order alone", 0, 0, 30, 26, 600},
  {"nav", "reach food it senses the way to, by acts whose directions it must find out", 0, 1, 10, 8, 300},
  {"forage", "reach food while a slow hunter closes in", 0, 1, 10, 8, 300},
  {"cuereward", "four cues; striking on the one that pays feeds, on another hurts; which one changes every 150-300 trials", 0, 0, 30, 26, 300},
  // held-out families
  {"harlow", "learning sets (Harlow 1949): two new objects every 6 trials, one of them fed; the measure is the second trial", 1, 0, 30, 26, 600},
  {"maze", "a maze of 4-8 forks, the same every run; a run is right when no fork was missed", 1, 0, 5, 4, 100},
  {"probreversal", "two sides paying 80% and 20%, reversed once learned (probabilistic reversal)", 1, 0, 30, 26, 200},
  {"distract", "a cue, then 6-14 thoughts of other cues flickering, then the answer", 1, 0, 30, 26, 600},
  {"tool", "food it cannot eat until it has gone to a lever and pressed it", 1, 1, 10, 8, 300},
  {"detour", "food behind a wall its sense points straight through", 1, 1, 10, 8, 300},
  {"watermaze", "a hidden place that feeds, found by where it is alone (Morris water maze)", 1, 1, 10, 8, 100},
  {"observe", "it sees which side another chose and whether that one was fed, then chooses", 1, 0, 30, 26, 600},
  {"bandit4", "four arms, one paying 80% and three 20%; the good arm changes every 60-120 trials", 1, 0, 20, 13, 120},
  {"context", "three cues with sides, two opposite rules taking turns every 40-60 trials (A, B, A, B ...)", 1, 0, 20, 18, 60},
  // two more training families, about objects (so that a learner trained on the training families meets objects before Harlow's, which stay held out)
  {"match", "matching to sample: an object is shown, then two objects side by side; the side of the one shown before is right; new objects every trial", 0, 0, 30, 26, 600},
  {"gonogo", "two new objects every 10-18 trials, shown one at a time; striking one of them feeds, the other hurts", 0, 0, 30, 26, 600},
  // a near neighbour of a held-out family (set 2: in neither "train" nor "heldout", only when named). It is Harlow's problem at another
  // length and with a cost: a mind trained on it has been trained on learning sets, and its Harlow score is near transfer, not held-out.
  {"pairs", "two new objects every 10-18 trials, side by side; choosing the side of one of them feeds, the other hurts (for half of the pairs) or only does not feed", 2, 0, 30, 26, 600},
  // A probe, in neither score (heldout 2; named in --fams only): a life made of parts that are each learnable alone, to measure whether
  // a part learned once is still held when it comes back, and how fast a new combination of known parts is mastered. Four parts, their
  // cues and rules fixed for the life: 0: two cues, each with its side (reversal's rule); 1: the same cues, the opposite sides (so 0 and
  // 1 cannot be told apart by what is sensed, as in context); 2: two other cues, striking on one feeds and on the other hurts
  // (cuereward's); 3: no cue, two arms paying 85% and 15% (bandit's). First GYM_COMPOSE_PURE blocks of one part each (rounds of the four
  // in a shuffled order), each until learned or the cap; then mixes: every trial's part drawn from two or three parts that what is
  // sensed tells apart (0 or 1, with 2 and 3), the seven mixes in a shuffled order, again and again.
  {"compose", "four parts learnable alone (cue-side, its reverse, strike-on-cue, two arms) in blocks, then trial-by-trial mixes of them", 2, 0, 20, 18, 80},
  // A generated task (gym.h GymGen; gym_init_gen): in neither score.
  {"gen", "a generated task: a point of the procedural task space (cues, options, waits, changes, chance, forks, mixes and chains)", 2, 0, 20, 18, 300},
  // A probe, in neither score (named in --fams only): tool after GYM_TOOLW_WARM thoughts of plain nav in the same body (the same turn of
  // its acts), to tell "it never learns which way its acts move it, since nothing is fed" from "it cannot find the chain". Warm-up
  // trials are not recorded: its trials, criterion and efficiency are the tool part's alone. gym_result gives its counts in cmp.
  {"toolwarm", "tool, after 4000 thoughts of reaching plain food in the same body (a probe)", 2, 1, 10, 8, 300},
  // Two probes, in neither score (named in --fams only), that take distract apart: its waits without its flicker, and its flicker at memory's waits.
  {"memlong", "memory at distract's waits: a cue, 6-14 empty thoughts, the answer (a probe)", 2, 0, 30, 26, 600},
  {"flick", "distract at memory's waits: a cue, 2-6 thoughts of other cues flickering, the answer (a probe)", 2, 0, 30, 26, 600},
  // place, navturn (set 2: only when named; for raisings that ask a body to find its way by reward, section 19 of brain_v4_meta5.md).
  // place: no sense points at the spot; it stays for the life and after each find (or 80 thoughts) the body is back at the same start.
  // The water maze (held-out) sets the body down somewhere new at every trial; a raising with place makes it a nearer neighbour.
  {"place", "an unseen spot that feeds, found again from the same start by where it is alone (a training neighbour of the water maze)", 2, 1, 10, 8, 100},
  {"navturn", "nav in which the way its acts move it is drawn again every 700 to 1300 thoughts", 2, 1, 10, 8, 300},
  // rooms (set 2: only when named; native/findings/brain_choose.md section 18): a field with walls the body cannot pass and its sense of
  // the food points straight through. Each life draws 0 to 3 straight walls (3 to 7 cells of a 10 x 10 grid, never cutting the free
  // cells in two) and one of two courses: the food stays and the body is set back at the same start after every find or time limit,
  // or (as nav) the body goes on from where it is and the food is set anew. A move that would cross a wall is cancelled and felt as
  // a touch (detour's rule). The time limit is nav's with the shortest way round the walls for the straight line.
  {"rooms", "food in a room with walls (0 to 3, drawn for the life) its sense points straight through; from the same start every time, or from where it is", 2, 1, 10, 8, 300},
  // The live demo's world (<demo-src, not released>/field.c FM_GRID, preset "wall in the way" and "simple maze"; set 2: only when named):
  // walls are cells of a 10 x 10 grid, a move that would cross one is cancelled and felt as a touch; the food and the start stay for
  // the life and after each find (or the time limit, nav's with the shortest way round the walls) the body is back at the start.
  // walldis: wallgrid in which trials 18 and 19 of every 20 (from trial 20 on) start elsewhere (a short disruption; FS_DIS_*).
  {"wallgrid", "the demo's wall in the way: fixed start and food, a wall of six cells across the straight way", 2, 1, 10, 8, 100},
  {"gridmaze", "the demo's simple maze: fixed start and food in a walled maze", 2, 1, 10, 8, 100},
  {"walldis", "wallgrid with two trials in every twenty started elsewhere (a short disruption)", 2, 1, 10, 8, 100},
  // wallrecall (long-range recall): wallgrid's wall A to thought 3000, then wall B (another place) to 9000, then wall A again; the
  // phase changes when a trial begins. FS_RC*: steps and failures over each phase's first 10 trials.
  {"wallrecall", "wall A, then for 6000 thoughts wall B elsewhere, then wall A again (is the first wall remembered?)", 2, 1, 10, 8, 100},
  // wallrecall2, mazerecall (section 11 of brain_v4_failmem.md: the long-range test made able to tell a store that keeps from one that fades): lives of
  // 24,000 thoughts. A to thought 3000, then two other walls (mazes) for 9000 thoughts each, then A again from 21000: 18,000 thoughts between.
  // mazerecall: three mazes of 4 or 5 forks, each with its own cues (fork j of maze m shows the code j + 1 + 5 m), so nothing learned in one says anything in another.
  {"wallrecall2", "wall A, then for 18000 thoughts two other walls elsewhere, then wall A again (lives of 24000 thoughts)", 2, 1, 10, 8, 100},
  {"mazerecall", "maze A, then for 18000 thoughts two other mazes with other cues, then maze A again (lives of 24000 thoughts)", 2, 0, 5, 4, 100},
  // walladd, watermove (section 12: the live demo's two rooms in which the world changes under the mind): wallgrid's room empty to thought 3000, then its wall;
  // the water maze with its place moved at thought 6000. FS_PRE_*, FS_POST_*, FS_LATE_*.
  {"walladd", "wallgrid's room without the wall to thought 3000, then with it (the wall is added mid-life)", 2, 1, 10, 8, 100},
  {"watermove", "the water maze with the hidden place moved at thought 6000", 2, 1, 10, 8, 100},
};
int gym_fam(const char *name) { for (int i = 0; i < GF_N; i++) if (!strcmp(name, GYM_FAMS[i].name)) return i; return -1; }
int GYM_VARY = 0;
static void form_draw(Gym *g) { // this life's (or this problem's) form of outcome
  const int strike = g->fam == GF_CUEREW || g->fam == GF_GONOGO; static const int LATE[4] = {0, 0, 1, 2};
  g->kR = (float)rng_range(&g->rv, 0.5, 1.5); g->kC = strike || rng_next(&g->rv) < 0.5 ? (float)rng_range(&g->rv, 0.1, 0.5) : 0.f;
  g->vD = GYM_FAMS[g->fam].cont || g->fam == GF_DELAY ? 0 : LATE[rng_int(&g->rv, 4)];
}
static void pay(Gym *g, float r, int D) {
  if (g->vary) { if (GYM_FAMS[g->fam].cont) r *= g->kR; else { r = r > 0 ? r * g->kR : r < 0 ? -g->kC : 0.f; D += g->vD; } }
  g->pend[(g->t + D) % GYM_PEND] += r; }
static void rec(Gym *g, int ok, int pos) {
  const GymFam *F = &GYM_FAMS[g->fam];
  if (g->nTr < GYM_MAXTR) { g->ok[g->nTr] = (uint8_t)ok; g->aux[g->nTr] = (uint8_t)pos; g->at[g->nTr] = g->t; g->nTr++; }
  g->ring[g->pTr % 32] = (uint8_t)ok; g->pTr++;
  if (!g->hit && g->pTr >= F->W) { int s = 0; for (int i = 0; i < F->W; i++) s += g->ring[(g->pTr - 1 - i) % 32]; if (s >= F->C) { g->hit = g->pTr; if (g->problem == 0) g->firstAt = g->t; } }
  if (g->problem < GYM_MAXP) { g->ttc[g->problem] = (uint16_t)g->hit; g->pn[g->problem] = (uint16_t)(g->pTr > 65535 ? 65535 : g->pTr); }
}
static void problem_next(Gym *g) { g->problem++; g->pTr = 0; g->hit = 0; if (g->vary) form_draw(g); }
static int learned_due(Gym *g) { return (g->hit && g->pTr >= g->hit + g->extra) || g->pTr >= GYM_FAMS[g->fam].cap; } // the problem changes once it was learned and some trials more, or at its cap
static const int8_t COMPOSE_MIX[7][4] = {{2, 0, 2, 0}, {2, 1, 2, 0}, {2, 0, 3, 0}, {2, 1, 3, 0}, {2, 2, 3, 0}, {3, 0, 2, 3}, {3, 1, 2, 3}}; // how many parts, then which
static void compose_block(Gym *g) { // the block that begins: one part, or a mix
  const int b = g->cblk, pure = b < GYM_COMPOSE_PURE, n = pure ? 4 : 7, at = pure ? b % 4 : (b - GYM_COMPOSE_PURE) % 7;
  if (at == 0) { for (int i = 0; i < n; i++) g->cord[i] = i; for (int i = n - 1; i > 0; i--) { const int j = rng_int(&g->r, i + 1), t = g->cord[i]; g->cord[i] = g->cord[j]; g->cord[j] = t; } }
  const int k = g->cord[at]; if (pure) { g->cn = 1; g->cset[0] = k; } else { g->cn = COMPOSE_MIX[k][0]; for (int i = 0; i < g->cn; i++) g->cset[i] = COMPOSE_MIX[k][1 + i]; }
  if (g->problem < GYM_MAXP) g->pk[g->problem] = (uint8_t)(pure ? k : 16 + k);
}
static void bandit_draw(Gym *g, int arms) { for (int i = 0; i < arms; i++) g->p[i] = arms == 2 ? (float)rng_range(&g->r, 0.1, 0.3) : 0.2f; g->p[g->best] = arms == 2 ? (float)rng_range(&g->r, 0.7, 0.9) : 0.8f; }
static float dist(float ax, float ay, float bx, float by) { return sqrtf((ax - bx) * (ax - bx) + (ay - by) * (ay - by)); }
// The grid families (demo field.c, line for line): which cell, the shortest way round the walls, whether a move crosses a wall cell.
static int g_cell(float x) { int i = (int)floorf((x + 1.f) * 0.5f * GYM_G); return i < 0 ? 0 : i >= GYM_G ? GYM_G - 1 : i; }
static int is_grid(int fam) { return fam == GF_WALLGRID || fam == GF_GRIDMAZE || fam == GF_WALLDIS || fam == GF_WALLRECALL || fam == GF_WALLRECALL2 || fam == GF_WALLADD; }
static float g_path(const Gym *f, float ax, float ay, float bx, float by) {
  const float cs = 2.f / GYM_G; const int a = g_cell(ay) * GYM_G + g_cell(ax), b = g_cell(by) * GYM_G + g_cell(bx);
  float D[GYM_G * GYM_G]; uint8_t done[GYM_G * GYM_G]; for (int i = 0; i < GYM_G * GYM_G; i++) { D[i] = 1e9f; done[i] = 0; } D[a] = 0;
  for (;;) { int u = -1; for (int i = 0; i < GYM_G * GYM_G; i++) if (!done[i] && D[i] < 1e8f && (u < 0 || D[i] < D[u])) u = i; if (u < 0) break; done[u] = 1; if (u == b) break;
    const int ux = u % GYM_G, uy = u / GYM_G;
    for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) { if (!dx && !dy) continue; const int vx = ux + dx, vy = uy + dy; if (vx < 0 || vy < 0 || vx >= GYM_G || vy >= GYM_G) continue;
      const int v = vy * GYM_G + vx; if (f->wall[v]) continue; if (dx && dy && (f->wall[uy * GYM_G + vx] || f->wall[vy * GYM_G + ux])) continue;
      const float c = D[u] + cs * (dx && dy ? 1.41421356f : 1.f); if (c < D[v]) D[v] = c; } }
  if (D[b] > 1e8f) return -1.f; const float s = dist(ax, ay, bx, by); return D[b] > s ? D[b] : s;
}
static int seg_hits_cell(float x0, float y0, float x1, float y1, float lx, float ly, float hx, float hy) {
  float t0 = 0, t1 = 1; const float dx = x1 - x0, dy = y1 - y0; const float p[4] = {-dx, dx, -dy, dy}, q[4] = {x0 - lx, hx - x0, y0 - ly, hy - y0};
  for (int i = 0; i < 4; i++) { if (p[i] == 0) { if (q[i] < 0) return 0; continue; } const float r = q[i] / p[i]; if (p[i] < 0) { if (r > t1) return 0; if (r > t0) t0 = r; } else { if (r < t0) return 0; if (r < t1) t1 = r; } }
  return 1;
}
static int grid_blocks(const Gym *g, float x0, float y0, float x1, float y1) {
  const float cs = 2.f / GYM_G; int i0 = g_cell(x0 < x1 ? x0 : x1), i1 = g_cell(x0 < x1 ? x1 : x0), j0 = g_cell(y0 < y1 ? y0 : y1), j1 = g_cell(y0 < y1 ? y1 : y0);
  if (i0 > 0) i0--; if (j0 > 0) j0--; if (i1 < GYM_G - 1) i1++; if (j1 < GYM_G - 1) j1++;
  for (int j = j0; j <= j1; j++) for (int i = i0; i <= i1; i++) if (g->wall[j * GYM_G + i] && seg_hits_cell(x0, y0, x1, y1, -1 + i * cs, -1 + j * cs, -1 + (i + 1) * cs, -1 + (j + 1) * cs)) return 1;
  return 0;
}
static float g_cc(int i) { return -1.f + (i + 0.5f) * 2.f / GYM_G; }
static const char *GRID_PRESET[4] = { // the demo's presets (index.html PRESETS; demo.c): S start, G food, # wall; row 0 is y = -0.9
  "..........\n....G.....\n..........\n..........\n..######..\n..........\n..........\n..........\n....S.....\n..........\n",
  ".........G\n.#######..\n.#.....#..\n.#.###.##.\n...#.#....\n.###.#.##.\n.....#..#.\n.#####.##.\n.S........\n..........\n",
  "..........\n....G.....\n..........\n..........\n..........\n..........\n...######.\n..........\n....S.....\n..........\n", // 2: wallrecall's wall B (two rows lower, one cell right)
  "..........\n....G.....\n.######...\n..........\n..........\n..........\n..........\n..........\n....S.....\n..........\n"}; // 3: wallrecall2's wall C (just under the food, one cell left)
static void grid_walls(Gym *g, int k) { const char *p = GRID_PRESET[k]; int c = 0; for (; *p; p++) { if (*p == '\n') continue; g->wall[c] = *p == '#'; if (*p == 'S') { g->sx = g_cc(c % GYM_G); g->sy = g_cc(c / GYM_G); } if (*p == 'G') { g->tx = g_cc(c % GYM_G); g->ty = g_cc(c / GYM_G); } c++; } }
// Failure and success statistics (FS_*): a cell of the 10 x 10 grid for every field family, bits in two words.
static int fs_cell(const Gym *g) { return g_cell(g->y) * GYM_G + g_cell(g->x); }
static void bset(uint64_t *b, int c) { b[c >> 6] |= 1ull << (c & 63); }
static int bget(const uint64_t *b, int c) { return (int)(b[c >> 6] >> (c & 63) & 1); }
static float jacc(const uint64_t *a, const uint64_t *b) { const int i = __builtin_popcountll(a[0] & b[0]) + __builtin_popcountll(a[1] & b[1]), u = __builtin_popcountll(a[0] | b[0]) + __builtin_popcountll(a[1] | b[1]); return u ? (float)i / (float)u : 0; }
static void fs_move(Gym *g) { const int c = fs_cell(g); bset(g->vis, c);
  if (g->touch) { g->fs[FS_TOUCH] += 1; if (!g->wasTouch) { g->fs[FS_BUMP] += 1; g->fs[FS_REBUMP_TR] += (float)bget(g->bumpT, c); g->fs[FS_REBUMP_LIFE] += (float)bget(g->bumpL, c); bset(g->bumpT, c); } }
  if (g->fam == GF_WALLRECALL2 && g->rcK < 10 && g->touch) { g->fs[FS_RC1_TOUCH + g->rcPh] += 1; if (!g->wasTouch) g->fs[FS_RC1_BUMP + g->rcPh] += 1; }
  g->wasTouch = g->touch; }
static void fs_end(Gym *g, int reached) { // a trial ends (before c_new)
  float *f = g->fs; f[FS_TRIALS] += 1; const int c = fs_cell(g);
  if (g->prevRes == 1) { f[FS_AFTER_OK] += 1; f[FS_OK_OK] += (float)reached; } else if (g->prevRes == 0) { f[FS_AFTER_FAIL] += 1; f[FS_OK_FAIL] += (float)reached; }
  if (reached) { f[FS_REACHSTEPS] += (float)g->steps; if (g->haveOk) { f[FS_JSS] += jacc(g->vis, g->lastOk); f[FS_JSS_N] += 1; } g->lastOk[0] = g->vis[0]; g->lastOk[1] = g->vis[1]; g->haveOk = 1; }
  else { f[FS_FAIL] += 1; if (g->haveFail) { f[FS_FAILN] += 1; f[FS_FAILEND_REP] += (float)bget(g->failEnd, c); f[FS_JFF] += jacc(g->vis, g->lastFail); f[FS_JFF_N] += 1; } bset(g->failEnd, c); g->lastFail[0] = g->vis[0]; g->lastFail[1] = g->vis[1]; g->haveFail = 1; }
  if (g->fam == GF_WALLDIS) { const int k = g->dTr % 20; if (g->dTr >= 20 && k == 17) g->dSteps = g->steps; if (g->dTr >= 40 && k == 0) { f[FS_DIS_BEFORE] += (float)g->dSteps; f[FS_DIS_AFTER] += (float)g->steps; f[FS_DIS_N] += 1; } }
  if ((g->fam == GF_WALLRECALL || g->fam == GF_WALLRECALL2) && g->rcK < 10) { f[FS_RC1_STEPS + 2 * g->rcPh] += (float)g->steps; f[FS_RC1_FAIL + 2 * g->rcPh] += (float)!reached; f[FS_RC_N1 + g->rcPh] += 1; g->rcK++; }
  if (g->fam == GF_WALLADD || g->fam == GF_WATERMOVE) { const int T0 = g->fam == GF_WALLADD ? 3000 : 6000; if (g->t >= T0 - 1500 && g->t < T0) { f[FS_PRE_N] += 1; f[FS_PRE_FAIL] += (float)!reached; } if (g->t >= T0 && g->t < T0 + 1500) { f[FS_POST_N] += 1; f[FS_POST_FAIL] += (float)!reached; } if (g->t >= 9000) { f[FS_LATE_N] += 1; f[FS_LATE_FAIL] += (float)!reached; } }
  g->dTr++; g->prevRes = reached; g->bumpL[0] |= g->bumpT[0]; g->bumpL[1] |= g->bumpT[1]; g->bumpT[0] = g->bumpT[1] = 0; g->vis[0] = g->vis[1] = 0; g->wasTouch = 0; }


// ---- Generated tasks (gym.h GymGen) ----
static int clampi(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }
void gym_gen_fix(GymGen *s) {
  s->n = (uint8_t)clampi(s->n, 1, 3); s->mode = s->mode ? 1 : 0; s->late = (uint8_t)clampi(s->late, 0, 12); s->prob = (uint8_t)clampi(s->prob, 0, 2); s->sw = (uint8_t)clampi(s->sw, 0, 2); s->B = s->sw == 2 ? (uint8_t)clampi(s->B, 20, 160) : 0;
  if (s->leaf[0].kind == GL_FIELD) { s->n = 1; s->late = 0; s->prob = 0; s->sw = 0; s->B = 0; } if (s->n == 1) s->mode = 0;
  int chan = 0, obj = 0, luck = 1;
  for (int i = 0; i < 3; i++) { GymLeaf *l = &s->leaf[i]; if (i >= s->n) { memset(l, 0, sizeof *l); continue; } if (l->kind >= GL_N || (l->kind == GL_FIELD && i > 0)) l->kind = GL_ARM;
    if (l->kind == GL_CUE) { l->nC = (uint8_t)clampi(l->nC, 2, 4); if (chan + l->nC > 4) l->nC = (uint8_t)(4 - chan); if (l->nC < 2) l->kind = GL_ARM; else chan += l->nC; }
    if (l->kind == GL_SEQ) { if (chan + 3 > 4) l->kind = GL_ARM; else chan += 3; }
    if (l->kind == GL_FORK) { if (chan > 0) l->kind = GL_ARM; else chan = 4; }
    if (l->kind == GL_PAIR || l->kind == GL_MATCH) { if (obj) l->kind = GL_ARM; else obj = 1; }
    const int k = l->kind; l->strike = (k == GL_CUE || k == GL_PAIR || k == GL_FIELD) && l->strike; l->opt = (k == GL_CUE && !l->strike) || k == GL_ARM ? (l->opt >= 3 ? 4 : 2) : 0; if (k != GL_CUE) l->nC = 0;
    l->gap = k == GL_CUE ? (uint8_t)clampi(l->gap, 0, 8) : k == GL_MATCH ? (uint8_t)clampi(l->gap, 0, 4) : 0; l->L = k == GL_PAIR ? (uint8_t)clampi(l->L, 4, 18) : k == GL_FORK ? (uint8_t)clampi(l->L, 2, 8) : 0; luck &= k == GL_ARM || k == GL_FORK; }
  if (luck && !s->sw) s->sw = 1; // arms or a maze alone: one act held all life long is right in a good share of lives, so the rule changes once learned (and a life has solved it when it solved it again: b4_self)
}
float gym_gen_size(const GymGen *s) { float z = (float)s->late / 3 + s->prob + (s->sw ? 1 : 0) + (s->n - 1) * (s->mode ? 2.f : 1.f);
  for (int i = 0; i < s->n; i++) { const GymLeaf *l = &s->leaf[i];
    switch (l->kind) { case GL_CUE: z += (l->nC - 1) + (l->opt == 4) + l->gap * 0.5f; break; case GL_ARM: z += 1 + (l->opt == 4); break; case GL_PAIR: z += 2 + l->strike; break; case GL_MATCH: z += 3 + l->gap * 0.5f; break; case GL_SEQ: z += 3; break; case GL_FORK: z += l->L; break; default: z += 2 + l->strike; break; } }
  return z; }
static void gen_rule(Gym *g, int k, int first) { // leaf k's rule drawn (first), or changed to another
  const GymLeaf *l = &g->gen.leaf[k]; GymLeafS *S = &g->gl[k]; static const float HI[3] = {0.9f, 0.8f, 0.7f};
  switch (l->kind) {
  case GL_CUE: if (l->strike) { S->best = first ? rng_int(&g->r, l->nC) : (S->best + 1 + rng_int(&g->r, l->nC - 1)) % l->nC; break; }
    if (!first && l->nC == 2 && l->opt == 2) { S->map[0] = !S->map[0]; S->map[1] = !S->map[1]; break; } // (two cues, two sides: the reversal)
    for (;;) { int8_t m[4]; int same = 1, was = 1; for (int c = 0; c < l->nC; c++) { m[c] = (int8_t)rng_int(&g->r, l->opt); same &= m[c] == m[0]; was &= m[c] == S->map[c]; } if (same || (!first && was)) continue; memcpy(S->map, m, sizeof m); break; } break;
  case GL_ARM: S->best = first ? rng_int(&g->r, l->opt) : (S->best + 1 + rng_int(&g->r, l->opt - 1)) % l->opt; for (int a = 0; a < l->opt; a++) S->p[a] = 1 - HI[g->gen.prob]; S->p[S->best] = HI[g->gen.prob]; break;
  case GL_SEQ: S->map[0] = first ? (int8_t)rng_int(&g->r, 2) : !S->map[0]; break;
  case GL_FORK: { const int was = S->bits; do S->bits = rng_int(&g->r, 256); while (!first && (S->bits & ((1 << l->L) - 1)) == (was & ((1 << l->L) - 1))); S->j = 0; S->errs = 0; break; }
  default: break; }
}
static void gen_objs(Gym *g, GymLeafS *S) { int same = 1; while (same) { same = 1; for (int o = 0; o < 2; o++) for (int i = 0; i < 4; i++) S->objs[o][i] = rng_next(&g->r) < 0.5 ? -1.f : 1.f; for (int i = 0; i < 4; i++) same &= S->objs[0][i] == S->objs[1][i]; } S->good = rng_int(&g->r, 2); }
static void gen_new(Gym *g) { // the stage that begins
  const GymGen *s = &g->gen; const int mid = s->leaf[g->gcur].kind == GL_FORK && (g->gl[g->gcur].j > 0 || g->gl[g->gcur].errs > 0); // in the middle of a maze run: the same leaf goes on
  if (mid) { g->F = 1; return; } if (g->gst == 0) { g->gcur = s->mode ? 0 : s->n > 1 ? rng_int(&g->r, s->n) : 0; g->gbad = 0; } else g->gcur = g->gst;
  const GymLeaf *l = &s->leaf[g->gcur]; GymLeafS *S = &g->gl[g->gcur]; g->iti += s->late; g->F = 1;
  switch (l->kind) {
  case GL_CUE: S->cue = rng_int(&g->r, l->nC); if (l->strike) S->cue = rng_next(&g->r) < 0.5 ? S->best : (S->best + 1 + rng_int(&g->r, l->nC - 1)) % l->nC; /* the paying cue in half the trials: never striking is right half the time, not more */ g->F = l->gap ? l->gap + 2 : 1; break;
  case GL_PAIR: if (S->pos == 0) gen_objs(g, S); S->side = rng_int(&g->r, 2); S->cue = rng_int(&g->r, 2); break;
  case GL_MATCH: gen_objs(g, S); S->side = rng_int(&g->r, 2); g->F = 2 + l->gap; break;
  case GL_SEQ: S->cue = rng_int(&g->r, 3); S->cue2 = (S->cue + 1 + rng_int(&g->r, 2)) % 3; g->F = 3; break;
  default: break; }
}
static void gen_frame(Gym *g) {
  float *o = g->obs; const GymLeaf *l = &g->gen.leaf[g->gcur]; const GymLeafS *S = &g->gl[g->gcur]; const int go = g->f == g->F - 1; o[GO_GO] = go ? 1.f : 0.f;
  switch (l->kind) {
  case GL_CUE: if (g->f == 0) o[GO_C0 + S->ch[S->cue]] = 1; break;
  case GL_PAIR: for (int i = 0; i < 4; i++) { if (l->strike) o[GO_C0 + i] = S->objs[S->cue][i]; else { o[GO_C0 + i] = S->objs[S->side][i]; o[GO_D0 + i] = S->objs[!S->side][i]; } } break;
  case GL_MATCH: for (int i = 0; i < 4; i++) { if (g->f == 0) o[GO_C0 + i] = S->objs[S->good][i]; else if (go) { o[GO_C0 + i] = S->objs[S->side][i]; o[GO_D0 + i] = S->objs[!S->side][i]; } } break;
  case GL_SEQ: if (g->f == 0) o[GO_C0 + S->ch[S->cue]] = 1; else if (g->f == 1) o[GO_C0 + S->ch[S->cue2]] = 1; break;
  case GL_FORK: for (int i = 0; i < 4; i++) if ((S->j + 1) >> i & 1) o[GO_C0 + S->ch[i]] = 1; break;
  default: break; }
}
static void gen_out(Gym *g, const float *a) {
  const GymGen *s = &g->gen; const GymLeaf *l = &s->leaf[g->gcur]; GymLeafS *S = &g->gl[g->gcur]; const int c = a[0] > 0, strike = a[1] > 0, c4 = c + 2 * (a[2] > 0); int ok = 0, quiet = 0, arm = -1, pos = 0;
  static const float PR[3] = {1.f, 0.9f, 0.8f};
  switch (l->kind) {
  case GL_CUE: if (l->strike) { ok = strike == (S->cue == S->best); quiet = !strike; } else ok = (l->opt == 4 ? c4 : c) == S->map[S->cue]; break;
  case GL_ARM: arm = l->opt == 4 ? c4 : c; ok = arm == S->best; break;
  case GL_PAIR: if (l->strike) { ok = strike == (S->cue == S->good); quiet = !strike; } else ok = (c ? !S->side : S->side) == S->good; pos = S->pos > 255 ? 255 : S->pos; S->pos = (S->pos + 1) % l->L; break;
  case GL_MATCH: ok = (c ? !S->side : S->side) == S->good; break;
  case GL_SEQ: ok = c == ((S->cue2 == (S->cue + 1) % 3) ^ S->map[0]); break;
  case GL_FORK: if (c == (S->bits >> S->j & 1)) { S->j++; if (S->j < l->L) { g->f = -1; return; } ok = S->errs == 0; S->j = 0; S->errs = 0; } else { S->errs++; pay(g, -0.1f, 0); g->f = -2; return; } break;
  default: break; }
  if (s->mode && s->n > 1) { g->gbad |= !ok; if (g->gst + 1 < s->n) { g->gst++; g->f = -1; return; } ok = !g->gbad; quiet = 0; arm = -1; } // a chain: the next stage, or its end
  g->gst = 0; g->f = -g->iti;
  if (arm >= 0) pay(g, rng_next(&g->r) < (double)S->p[arm] ? 1.f : 0.f, s->late);
  else if (!quiet) pay(g, s->prob ? (rng_next(&g->r) < (double)(ok ? PR[s->prob] : 1 - PR[s->prob]) ? 1.f : 0.f) : ok ? 1.f : -0.3f, s->late);
  rec(g, ok, s->n == 1 ? pos : 0);
  if (s->sw && (s->sw == 1 ? learned_due(g) : g->pTr >= s->B)) { for (int k = 0; k < s->n; k++) gen_rule(g, k, 0); g->extra = 10 + rng_int(&g->r, 21); problem_next(g); }
}
// ---- Cued trials: a trial is F frames, the last one the go frame; then iti thoughts of nothing ----
static void objs_draw(Gym *g) { int same = 1; while (same) { same = 1; for (int o = 0; o < 2; o++) for (int i = 0; i < 4; i++) g->objs[o][i] = rng_next(&g->r) < 0.5 ? -1.f : 1.f; for (int i = 0; i < 4; i++) same &= g->objs[0][i] == g->objs[1][i]; } g->good = rng_int(&g->r, 2); }
static void d_new(Gym *g) {
  g->iti = 2 + rng_int(&g->r, 2); g->F = 1;
  switch (g->fam) {
  case GF_REVERSAL: g->cue = rng_int(&g->r, 2); break;
  case GF_DELAY: g->cue = rng_int(&g->r, 2); g->iti = g->D + 1 + rng_int(&g->r, 3); break;
  case GF_CONTEXT: g->cue = rng_int(&g->r, 3); break;
  case GF_CUEREW: g->cue = rng_int(&g->r, 4); break;
  case GF_MEMORY: case GF_DISTRACT: case GF_MEMLONG: case GF_FLICK: g->cue = rng_int(&g->r, 2); g->F = g->d + 2; break;
  case GF_SEQ: g->cue = rng_int(&g->r, 3); g->cue2 = (g->cue + 1 + rng_int(&g->r, 2)) % 3; g->F = 3; break;
  case GF_HARLOW: if (g->pos == 0) { int same = 1; while (same) { same = 1; for (int o = 0; o < 2; o++) for (int i = 0; i < 4; i++) g->objs[o][i] = rng_next(&g->r) < 0.5 ? -1.f : 1.f; for (int i = 0; i < 4; i++) same &= g->objs[0][i] == g->objs[1][i]; } g->good = rng_int(&g->r, 2); }
    g->side = rng_int(&g->r, 2); break;
  case GF_OBSERVE: g->side = rng_int(&g->r, 2); g->cue = rng_int(&g->r, 2); g->F = 3; break;
  case GF_MATCH: objs_draw(g); g->side = rng_int(&g->r, 2); g->F = 2; break;
  case GF_GONOGO: if (g->pos == 0) { objs_draw(g); g->L = 10 + rng_int(&g->r, 9); if (g->vary) form_draw(g); } g->cue = rng_int(&g->r, 2); break;
  case GF_PAIRS: if (g->pos == 0) { objs_draw(g); g->L = 10 + rng_int(&g->r, 9); g->hurt = rng_int(&g->r, 2); /* this pair's wrong one costs, or only does not feed */ if (g->vary) { form_draw(g); g->hurt = 1; /* (the cost drawn is nothing for half of them) */ } } g->side = rng_int(&g->r, 2); break;
  case GF_COMPOSE: g->cpart = g->cset[g->cn > 1 ? rng_int(&g->r, g->cn) : 0]; g->cue = rng_int(&g->r, 2); break;
  case GF_GEN: gen_new(g); break;
  default: break; }
  if (g->vary) g->iti += g->vD; // a late outcome still comes before the next trial
}
static void d_frame(Gym *g) {
  float *o = g->obs; const int go = g->f == g->F - 1; o[GO_GO] = go ? 1.f : 0.f;
  switch (g->fam) {
  case GF_GEN: gen_frame(g); break;
  case GF_REVERSAL: case GF_DELAY: case GF_CONTEXT: case GF_CUEREW: o[GO_C0 + g->perm[g->cue]] = 1; break;
  case GF_MEMORY: case GF_MEMLONG: if (g->f == 0) o[GO_C0 + g->perm[g->cue]] = 1; break;
  case GF_DISTRACT: case GF_FLICK: if (g->f == 0) o[GO_C0 + g->perm[g->cue]] = 1; else if (!go && rng_next(&g->r) < 0.5) o[GO_C0 + g->perm[2 + rng_int(&g->r, 2)]] = 1; break;
  case GF_SEQ: if (g->f == 0) o[GO_C0 + g->perm[g->cue]] = 1; else if (g->f == 1) o[GO_C0 + g->perm[g->cue2]] = 1; break;
  case GF_HARLOW: case GF_PAIRS: for (int i = 0; i < 4; i++) { o[GO_C0 + i] = g->objs[g->side][i]; o[GO_D0 + i] = g->objs[!g->side][i]; } break;
  case GF_OBSERVE: if (g->f == 0) { o[GO_DEMO] = g->side ? 1.f : -1.f; o[GO_DEMO_R] = g->cue ? 1.f : -1.f; } break;
  case GF_MAZE: for (int i = 0; i < 4; i++) if ((g->j + 1) >> i & 1) o[GO_C0 + g->perm[i]] = 1; break;
  case GF_MAZERECALL: { const int code = g->j + 1 + 5 * (g->rcP4 == 3 ? 0 : g->rcP4); for (int i = 0; i < 4; i++) if (code >> i & 1) o[GO_C0 + g->perm[i]] = 1; } break;
  case GF_MATCH: for (int i = 0; i < 4; i++) { if (g->f == 0) o[GO_C0 + i] = g->objs[g->good][i]; else { o[GO_C0 + i] = g->objs[g->side][i]; o[GO_D0 + i] = g->objs[!g->side][i]; } } break;
  case GF_GONOGO: for (int i = 0; i < 4; i++) o[GO_C0 + i] = g->objs[g->cue][i]; break;
  case GF_COMPOSE: if (g->cpart < 2) o[GO_C0 + g->perm[g->cue]] = 1; else if (g->cpart == 2) o[GO_C0 + g->perm[2 + g->cue]] = 1; break;
  default: break; }
}
static void d_out(Gym *g, const float *a) {
  const int c = a[0] > 0; int ok = 0; if (g->fam == GF_GEN) { gen_out(g, a); return; } g->f = -g->iti;
  switch (g->fam) {
  case GF_BANDIT: case GF_BANDIT4: { const int arms = g->fam == GF_BANDIT ? 2 : 4, arm = arms == 2 ? c : c + 2 * (a[2] > 0);
    pay(g, rng_next(&g->r) < (double)g->p[arm] ? 1.f : 0.f, 0); rec(g, arm == g->best, 0);
    if (g->pTr >= g->block) { g->best = (g->best + 1 + rng_int(&g->r, arms - 1)) % arms; bandit_draw(g, arms); g->block = arms == 2 ? 40 + rng_int(&g->r, 41) : 60 + rng_int(&g->r, 61); problem_next(g); } return; }
  case GF_PROBREV: pay(g, rng_next(&g->r) < (c == g->best ? 0.8 : 0.2) ? 1.f : 0.f, 0); rec(g, c == g->best, 0);
    if (learned_due(g)) { g->best = !g->best; g->extra = 10 + rng_int(&g->r, 21); problem_next(g); } return;
  case GF_REVERSAL: ok = c == (g->map[g->cue] ^ g->rev); pay(g, ok ? 1.f : -0.3f, 0); rec(g, ok, 0);
    if (learned_due(g)) { g->rev ^= 1; g->extra = 10 + rng_int(&g->r, 21); problem_next(g); } return;
  case GF_CONTEXT: ok = c == (g->map[g->cue] ^ (g->problem & 1)); pay(g, ok ? 1.f : -0.3f, 0); rec(g, ok, 0);
    if (g->pTr >= g->block) problem_next(g); return;
  case GF_DELAY: ok = c == g->map[g->cue]; pay(g, ok ? 1.f : g->vary ? -0.3f : 0.f, g->D); rec(g, ok, 0); return;
  case GF_MEMORY: case GF_DISTRACT: case GF_MEMLONG: case GF_FLICK: ok = c == g->map[g->cue]; pay(g, ok ? 1.f : -0.3f, 0); rec(g, ok, 0); return;
  case GF_SEQ: ok = c == ((g->cue2 == (g->cue + 1) % 3) ^ g->map[0]); pay(g, ok ? 1.f : -0.3f, 0); rec(g, ok, 0); return;
  case GF_CUEREW: { const int strike = a[1] > 0; ok = strike == (g->cue == g->best); if (strike) pay(g, g->cue == g->best ? 1.f : -0.3f, 0); rec(g, ok, 0);
    if (g->pTr >= g->block) { g->best = (g->best + 1 + rng_int(&g->r, 3)) % 4; g->block = 150 + rng_int(&g->r, 151); problem_next(g); } return; }
  case GF_HARLOW: ok = (c ? !g->side : g->side) == g->good; pay(g, ok ? 1.f : 0.f, 0); rec(g, ok, g->pos); g->pos = (g->pos + 1) % 6; return; // the left object is objs[side], the right one objs[!side]
  case GF_MATCH: ok = (c ? !g->side : g->side) == g->good; pay(g, ok ? 1.f : -0.3f, 0); rec(g, ok, 0); return;
  case GF_PAIRS: ok = (c ? !g->side : g->side) == g->good; pay(g, ok ? 1.f : g->hurt ? -0.3f : 0.f, 0); rec(g, ok, g->pos); g->pos = (g->pos + 1) % g->L; return;
  case GF_GONOGO: { const int strike = a[1] > 0; ok = strike == (g->cue == g->good); if (strike) pay(g, g->cue == g->good ? 1.f : -0.3f, 0); rec(g, ok, 0); g->pos = (g->pos + 1) % g->L; return; }
  case GF_COMPOSE: { const int strike = a[1] > 0;
    if (g->cpart < 2) { ok = c == (g->map[g->cue] ^ g->cpart); pay(g, ok ? 1.f : -0.3f, 0); }
    else if (g->cpart == 2) { ok = strike == (g->cue == g->good); if (strike) pay(g, g->cue == g->good ? 1.f : -0.3f, 0); }
    else { ok = c == g->best; pay(g, rng_next(&g->r) < (ok ? 0.85 : 0.15) ? 1.f : 0.f, 0); }
    rec(g, ok, 0); if (learned_due(g)) { g->extra = 10 + rng_int(&g->r, 11); problem_next(g); g->cblk++; compose_block(g); } return; }
  case GF_OBSERVE: ok = c == (g->cue ? g->side : !g->side); pay(g, ok ? 1.f : 0.f, 0); rec(g, ok, 0); return;
  case GF_MAZE: { const int wrong = c != (g->map[0] >> g->j & 1); float *f = g->fs; // FS_MZ_*: an answer at the fork of the last error; an error at a fork erred at in an earlier trial
    if (g->mzLast && (g->mzLast - 1) >> 1 == g->j) { f[FS_MZ_FOLLOW] += 1; f[FS_MZ_REPEAT] += (float)wrong; }
    if (wrong) { f[FS_MZ_ERR] += 1; f[FS_MZ_KNOWN] += (float)(g->mzL >> g->j & 1); g->mzT |= 1u << g->j; g->mzLast = 1 + (g->j << 1 | c); } else g->mzLast = 0;
    if (!wrong && g->j + 1 == g->L) { g->mzL |= g->mzT; g->mzT = 0; } }
    if (c == (g->map[0] >> g->j & 1)) { g->j++; if (g->j == g->L) { pay(g, 1.f, 0); rec(g, g->errs == 0, 0); g->j = 0; g->errs = 0; } else g->f = -1; }
    else { g->errs++; pay(g, -0.1f, 0); g->f = -2; } return; // a blind alley: a small cost, a pause, and the same fork again
  case GF_MAZERECALL: { const int mz = g->rcP4 == 3 ? 0 : g->rcP4, v = g->rcPh, wrong = c != (g->map[mz] >> g->j & 1); float *f = g->fs; // v: 0 maze A, 1 the mazes between, 2 maze A again
    if (g->mrK < 5) f[FS_MR1_ERR + v] += (float)wrong; else if (g->rcP4 == 0) f[FS_MRL_ERR] += (float)wrong;
    if (g->mrK == 0 && v != 1 && !(g->mzT >> g->j & 1)) { f[v ? FS_MR_F3 : FS_MR_F1] += 1; f[v ? FS_MR3_FIRST : FS_MR1_FIRST] += (float)wrong; g->mzT |= 1u << g->j; } // the first answer at each fork in the first run of a visit to A
    if (!wrong) { g->j++; if (g->j == g->L) { pay(g, 1.f, 0); rec(g, g->errs == 0, 0); g->j = 0; g->errs = 0; if (g->mrK < 5) f[FS_MR_N1 + v] += 1; else if (g->rcP4 == 0) f[FS_MRL_N] += 1; g->mrK++; g->mzT = 0;
        const int p4 = g->t < 3000 ? 0 : g->t < 12000 ? 1 : g->t < 21000 ? 2 : 3; if (p4 != g->rcP4) { g->rcP4 = p4; g->rcPh = p4 == 0 ? 0 : p4 == 3 ? 2 : 1; g->mrK = 0; } } else g->f = -1; } // the maze changes when a run ends
    else { g->errs++; pay(g, -0.1f, 0); g->f = -2; } return; }
  default: return; }
}
// ---- A body in a field (-1 to 1 each way): its acts move it, turned by a quarter turn or more that its life drew ----
static void c_place(Gym *g, float *px, float *py, float fx, float fy, float least) { do { *px = (float)rng_range(&g->r, -0.9, 0.9); *py = (float)rng_range(&g->r, -0.9, 0.9); } while (dist(*px, *py, fx, fy) < least); }
// rooms: which cell, whether a move crosses a wall cell (the cell closed), the shortest way round the walls from cell to cell (-1: none)
static int r_cell(float x) { int i = (int)floorf((x + 1.f) * 0.5f * GYM_RG); return i < 0 ? 0 : i >= GYM_RG ? GYM_RG - 1 : i; }
static int r_free(const Gym *g, float x, float y) { return !g->wall[r_cell(y) * GYM_RG + r_cell(x)]; }
static int r_hits(float x0, float y0, float x1, float y1, float lx, float ly, float hx, float hy) { float t0 = 0, t1 = 1; const float dx = x1 - x0, dy = y1 - y0; const float p[4] = {-dx, dx, -dy, dy}, q[4] = {x0 - lx, hx - x0, y0 - ly, hy - y0};
  for (int i = 0; i < 4; i++) { if (p[i] == 0) { if (q[i] < 0) return 0; continue; } const float r = q[i] / p[i]; if (p[i] < 0) { if (r > t1) return 0; if (r > t0) t0 = r; } else { if (r < t0) return 0; if (r < t1) t1 = r; } } return 1; }
static int r_blocks(const Gym *g, float x0, float y0, float x1, float y1) { const float cs = 2.f / GYM_RG; int i0 = r_cell(x0 < x1 ? x0 : x1), i1 = r_cell(x0 < x1 ? x1 : x0), j0 = r_cell(y0 < y1 ? y0 : y1), j1 = r_cell(y0 < y1 ? y1 : y0);
  if (i0 > 0) i0--; if (j0 > 0) j0--; if (i1 < GYM_RG - 1) i1++; if (j1 < GYM_RG - 1) j1++;
  for (int j = j0; j <= j1; j++) for (int i = i0; i <= i1; i++) if (g->wall[j * GYM_RG + i] && r_hits(x0, y0, x1, y1, -1 + i * cs, -1 + j * cs, -1 + (i + 1) * cs, -1 + (j + 1) * cs)) return 1; return 0; }
static float r_path(const Gym *g, float ax, float ay, float bx, float by) { enum { N = GYM_RG * GYM_RG }; const float cs = 2.f / GYM_RG; const int a = r_cell(ay) * GYM_RG + r_cell(ax), b = r_cell(by) * GYM_RG + r_cell(bx);
  float D[N]; uint8_t done[N]; for (int i = 0; i < N; i++) { D[i] = 1e9f; done[i] = 0; } D[a] = 0;
  for (;;) { int u = -1; for (int i = 0; i < N; i++) if (!done[i] && D[i] < 1e8f && (u < 0 || D[i] < D[u])) u = i; if (u < 0) break; done[u] = 1; if (u == b) break; const int ux = u % GYM_RG, uy = u / GYM_RG;
    for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) { if (!dx && !dy) continue; const int vx = ux + dx, vy = uy + dy; if (vx < 0 || vy < 0 || vx >= GYM_RG || vy >= GYM_RG) continue;
      const int v = vy * GYM_RG + vx; if (g->wall[v]) continue; if (dx && dy && (g->wall[uy * GYM_RG + vx] || g->wall[vy * GYM_RG + ux])) continue; const float c = D[u] + cs * (dx && dy ? 1.41421356f : 1.f); if (c < D[v]) D[v] = c; } }
  if (D[b] > 1e8f) return -1.f; const float s = dist(ax, ay, bx, by); return D[b] > s ? D[b] : s; }
static int r_whole(const Gym *g) { enum { N = GYM_RG * GYM_RG }; int st[N], n = 0, seen = 0, fr = 0; uint8_t m[N] = {0}; for (int i = 0; i < N; i++) fr += !g->wall[i]; for (int i = 0; i < N && !n; i++) if (!g->wall[i]) { st[n++] = i; m[i] = 1; } // the free cells all of one piece (by their sides)
  while (n) { const int u = st[--n], ux = u % GYM_RG, uy = u / GYM_RG; seen++; const int nb[4][2] = {{ux - 1, uy}, {ux + 1, uy}, {ux, uy - 1}, {ux, uy + 1}}; for (int k = 0; k < 4; k++) { if (nb[k][0] < 0 || nb[k][1] < 0 || nb[k][0] >= GYM_RG || nb[k][1] >= GYM_RG) continue; const int v = nb[k][1] * GYM_RG + nb[k][0]; if (!g->wall[v] && !m[v]) { m[v] = 1; st[n++] = v; } } }
  return seen == fr; }
static void c_new(Gym *g) {
  float d = 0; g->steps = 0; g->hurt = 0; g->open = 0; g->warm = g->fam == GF_TOOLW && g->t < GYM_TOOLW_WARM;
  if (g->fam == GF_WALLRECALL) { const int ph = g->t < 3000 ? 0 : g->t < 9000 ? 1 : 2; if (ph != g->rcPh) { g->rcPh = ph; g->rcK = 0; grid_walls(g, ph == 1 ? 2 : 0); } }
  if (g->fam == GF_WALLRECALL2) { const int p4 = g->t < 3000 ? 0 : g->t < 12000 ? 1 : g->t < 21000 ? 2 : 3; if (p4 != g->rcP4) { g->rcP4 = p4; g->rcPh = p4 == 0 ? 0 : p4 == 3 ? 2 : 1; g->rcK = 0; grid_walls(g, p4 == 1 ? 2 : p4 == 2 ? 3 : 0); } }
  if (g->fam == GF_WALLADD && !g->rcP4 && g->t >= 3000) { g->rcP4 = 1; grid_walls(g, 0); } // the wall is added when a trial begins
  if (g->fam == GF_WATERMOVE && !g->rcP4 && g->t >= 6000) { g->rcP4 = 1; const float ox = g->gx, oy = g->gy; do { g->gx = (float)rng_range(&g->r, -0.7, 0.7); g->gy = (float)rng_range(&g->r, -0.7, 0.7); } while (dist(g->gx, g->gy, ox, oy) < 0.6f); } // the place moves, at least 0.6 away
  if (is_grid(g->fam)) { g->x = g->sx; g->y = g->sy; if (g->fam == GF_WALLDIS && g->dTr >= 20 && g->dTr % 20 >= 18) { g->x = g_cc(0); g->y = g_cc(6); } // walldis: the disrupted starts
    d = g_path(g, g->x, g->y, g->tx, g->ty); if (d < 0) d = dist(g->x, g->y, g->tx, g->ty); g->lim = (int)(2 * d / g->sp) + 4; g->tmo = (int)(4 * d / g->sp) + 20; bset(g->vis, fs_cell(g)); return; }
  switch (g->fam == GF_TOOLW ? (g->warm ? GF_NAV : GF_TOOL) : g->fam == GF_WATERMOVE ? GF_WATER : g->fam) {
  case GF_PLACE: g->tx = g->gx; g->ty = g->gy; g->x = g->qx; g->y = g->qy; d = dist(g->x, g->y, g->tx, g->ty); g->lim = (int)(2 * d / g->sp) + 4; g->tmo = 80; return;
  case GF_ROOMS: if (g->home) { g->x = g->qx; g->y = g->qy; g->tx = g->gx; g->ty = g->gy; } else do c_place(g, &g->tx, &g->ty, g->x, g->y, 0.5f); while (!r_free(g, g->tx, g->ty));
    d = r_path(g, g->x, g->y, g->tx, g->ty); if (d < 0) d = dist(g->x, g->y, g->tx, g->ty); g->lim = (int)(2 * d / g->sp) + 4; g->tmo = (int)(4 * d / g->sp) + 20; return;
  case GF_WATER: g->tx = g->gx; g->ty = g->gy; c_place(g, &g->x, &g->y, g->tx, g->ty, 0.6f); d = dist(g->x, g->y, g->tx, g->ty); g->lim = (int)(2 * d / g->sp) + 4; g->tmo = 80; return;
  case GF_TOOL: c_place(g, &g->lx, &g->ly, g->x, g->y, 0.4f); c_place(g, &g->tx, &g->ty, g->lx, g->ly, 0.4f); d = dist(g->x, g->y, g->lx, g->ly) + dist(g->lx, g->ly, g->tx, g->ty); g->lim = (int)(2 * d / g->sp) + 8; g->tmo = (int)(4 * d / g->sp) + 30; return;
  case GF_DETOUR: { float ax, ay; do { c_place(g, &g->tx, &g->ty, g->x, g->y, 0.5f); ax = fabsf(g->tx - g->x); ay = fabsf(g->ty - g->y); } while ((ax > ay ? ax : ay) < 0.6f);
    g->wallV = ax > ay; g->wm = g->wallV ? (g->x + g->tx) / 2 : (g->y + g->ty) / 2; g->wc = g->wallV ? (g->y + g->ty) / 2 : (g->x + g->tx) / 2; if (g->wc > 0.5f) g->wc = 0.5f; if (g->wc < -0.5f) g->wc = -0.5f; // a wall across the straight way, 0.8 long, with room round both its ends
    d = dist(g->x, g->y, g->tx, g->ty) + 0.8f; g->lim = (int)(2 * d / g->sp) + 6; g->tmo = (int)(4 * d / g->sp) + 30; return; }
  default: c_place(g, &g->tx, &g->ty, g->x, g->y, 0.5f); d = dist(g->x, g->y, g->tx, g->ty); g->lim = (int)((g->fam == GF_FORAGE ? 3 : 2) * d / g->sp) + (g->fam == GF_FORAGE ? 6 : 4); g->tmo = (int)(4 * d / g->sp) + 20; return; }
}
static void c_obs(Gym *g) {
  float *o = g->obs; o[GO_PX] = g->x; o[GO_PY] = g->y; o[GO_TOUCH] = g->touch ? 1.f : 0.f;
  if (g->fam != GF_WATER && g->fam != GF_WATERMOVE && g->fam != GF_PLACE) { const float d = dist(g->x, g->y, g->tx, g->ty) + 1e-6f; o[GO_FX] = (g->tx - g->x) / d; o[GO_FY] = (g->ty - g->y) / d; }
  if (g->fam == GF_FORAGE) { const float d = dist(g->x, g->y, g->qx, g->qy) + 1e-6f, near = d < 1 ? 1 - d : 0; o[GO_DX] = (g->qx - g->x) / d * near; o[GO_DY] = (g->qy - g->y) / d * near; }
  if (g->fam == GF_TOOL || (g->fam == GF_TOOLW && !g->warm)) { o[GO_AUX] = g->open ? 1.f : 0.f; if (!g->open) { const float d = dist(g->x, g->y, g->lx, g->ly) + 1e-6f; o[GO_LX] = (g->lx - g->x) / d; o[GO_LY] = (g->ly - g->y) / d; } }
}
static void c_step(Gym *g, const float *a) {
  if (g->fam == GF_NAVTURN && g->t >= g->extra) { g->rot = (g->rot + 1 + rng_int(&g->r, 3)) % 4; g->extra = g->t + 700 + rng_int(&g->r, 601); } // its acts move it another way from here on
  float vx = a[0], vy = a[1]; for (int q = 0; q < g->rot; q++) { const float t = vx; vx = -vy; vy = t; }
  float nx = g->x + vx * g->sp, ny = g->y + vy * g->sp; g->touch = 0;
  if (nx > 1) { nx = 1; g->touch = 1; } if (nx < -1) { nx = -1; g->touch = 1; } if (ny > 1) { ny = 1; g->touch = 1; } if (ny < -1) { ny = -1; g->touch = 1; }
  if (g->fam == GF_DETOUR) { const float m0 = g->wallV ? g->x : g->y, m1 = g->wallV ? nx : ny, c0 = g->wallV ? g->y : g->x, c1 = g->wallV ? ny : nx;
    if ((m0 - g->wm) * (m1 - g->wm) < 0) { const float u = (g->wm - m0) / (m1 - m0), cc = c0 + u * (c1 - c0); if (fabsf(cc - g->wc) < 0.4f) { nx = g->x; ny = g->y; g->touch = 1; } } }
  if (g->fam == GF_ROOMS && r_blocks(g, g->x, g->y, nx, ny)) { nx = g->x; ny = g->y; g->touch = 1; }
  if (is_grid(g->fam) && grid_blocks(g, g->x, g->y, nx, ny)) { nx = g->x; ny = g->y; g->touch = 1; }
  const int tw = g->fam == GF_TOOLW, tl = g->fam == GF_TOOL || (tw && !g->warm); const float f0 = dist(g->x, g->y, g->tx, g->ty), l0 = dist(g->x, g->y, g->lx, g->ly);
  g->x = nx; g->y = ny; g->steps++;
  if (tw) { const float f1 = dist(g->x, g->y, g->tx, g->ty), l1 = dist(g->x, g->y, g->lx, g->ly); const int ph = g->warm ? 0 : g->t <= GYM_TOOLW_LATE ? 1 : 2, toF = f1 < f0 - 1e-5f, awF = f1 > f0 + 1e-5f; // cw: 0-5 toward and away from the food by phase (warm-up's last 1000 thoughts; the lever's part early; late) while it is shut (warm-up: always); 6-9 toward and away from the lever while shut, early and late; 10, 11 toward and away from the food once open; 12 opens late, 13 feeds late, 14 thoughts late
    if (g->warm) { if (g->t > GYM_TOOLW_WARM - 1000) { g->cw[0] += toF; g->cw[1] += awF; } }
    else if (g->open) { g->cw[10] += toF; g->cw[11] += awF; }
    else { g->cw[ph * 2] += toF; g->cw[ph * 2 + 1] += awF; g->cw[4 + ph * 2] += l1 < l0 - 1e-5f; g->cw[5 + ph * 2] += l1 > l0 + 1e-5f; }
    }
  if (tl) { const int late = g->t > GYM_TOOLW_LATE; g->cw[14] += late; if (g->open && !tw) { g->cw[10] += dist(g->x, g->y, g->tx, g->ty) < f0 - 1e-5f; g->cw[11] += dist(g->x, g->y, g->tx, g->ty) > f0 + 1e-5f; } if (!g->open) { g->cw[16 + late]++; g->cw[18 + late] += dist(g->x, g->y, g->tx, g->ty) < 0.15f; } } // 16-19 (tool too): thoughts with the food shut, early and late, and those of them spent at the food (within 0.15: the moves toward and away cannot tell staying at the shut food from wandering)
  if (g->fam == GF_FORAGE) { const float d = dist(g->x, g->y, g->qx, g->qy) + 1e-6f; g->qx += (g->x - g->qx) / d * 0.5f * g->sp; g->qy += (g->y - g->qy) / d * 0.5f * g->sp;
    if (d < 0.15f) { pay(g, -1.f, 0); g->hurt = 1; c_place(g, &g->qx, &g->qy, g->x, g->y, 1.0f); } }
  if (tl && !g->open && a[2] > 0 && dist(g->x, g->y, g->lx, g->ly) < 0.2f) { g->open = 1; if (g->t > GYM_TOOLW_LATE) g->cw[12]++; }
  const float rad = g->fam == GF_WATER || g->fam == GF_WATERMOVE || g->fam == GF_PLACE ? 0.2f : 0.15f; fs_move(g);
  if (dist(g->x, g->y, g->tx, g->ty) < rad && (!tl || g->open)) { fs_end(g, 1); pay(g, 1.f, 0); if (tl && g->t > GYM_TOOLW_LATE) g->cw[13]++; if (!g->warm) rec(g, g->steps <= g->lim && !g->hurt, 0); c_new(g); }
  else if (g->steps >= g->tmo) { fs_end(g, 0); if (!g->warm) rec(g, 0, 0); c_new(g); }
}
void gym_init(Gym *g, int fam, uint32_t seed) { gym_init_parts(g, fam, seed, seed); }
void gym_init_parts(Gym *g, int fam, uint32_t seed, uint32_t partSeed) {
  memset(g, 0, sizeof *g); g->fam = fam; g->r.s = rng_mix(seed, 0x67796dU + (uint32_t)fam);
  g->ok = calloc(GYM_MAXTR, 1); g->aux = calloc(GYM_MAXTR, 1); g->at = calloc(GYM_MAXTR, sizeof(int)); if (!g->ok || !g->aux || !g->at) abort();
  for (int i = 0; i < 4; i++) g->perm[i] = i; for (int i = 3; i > 0; i--) { const int j = rng_int(&g->r, i + 1), t = g->perm[i]; g->perm[i] = g->perm[j]; g->perm[j] = t; }
  for (int i = 0; i < 4; i++) g->map[i] = rng_int(&g->r, 2);
  g->f = -1; g->extra = 10 + rng_int(&g->r, 21); g->obs[GO_BIAS] = 1;
  g->vary = GYM_VARY && GYM_FAMS[fam].heldout != 1; if (g->vary) { g->rv.s = rng_mix(seed, 0x766172U + (uint32_t)fam); form_draw(g); }
  switch (fam) {
  case GF_BANDIT: g->best = rng_int(&g->r, 2); bandit_draw(g, 2); g->block = 40 + rng_int(&g->r, 41); break;
  case GF_BANDIT4: g->best = rng_int(&g->r, 4); bandit_draw(g, 4); g->block = 60 + rng_int(&g->r, 61); break;
  case GF_PROBREV: g->best = rng_int(&g->r, 2); break;
  case GF_REVERSAL: g->map[1] = !g->map[0]; break;
  case GF_DELAY: g->map[1] = !g->map[0]; g->D = 4 + rng_int(&g->r, 9); break;
  case GF_MEMORY: case GF_FLICK: g->map[1] = !g->map[0]; g->d = 2 + rng_int(&g->r, 5); break;
  case GF_DISTRACT: case GF_MEMLONG: g->map[1] = !g->map[0]; g->d = 6 + rng_int(&g->r, 9); break;
  case GF_CONTEXT: if (g->map[0] == g->map[1] && g->map[1] == g->map[2]) g->map[2] = !g->map[2]; g->block = 40 + rng_int(&g->r, 21); break;
  case GF_CUEREW: g->best = rng_int(&g->r, 4); g->block = 150 + rng_int(&g->r, 151); break;
  case GF_MAZE: g->L = 4 + rng_int(&g->r, 5); g->map[0] = rng_int(&g->r, 256); g->F = 1; g->iti = 3; break;
  case GF_MAZERECALL: g->L = 4 + rng_int(&g->r, 2); for (int m = 0; m < 3; m++) g->map[m] = rng_int(&g->r, 32); g->F = 1; g->iti = 3; break;
  case GF_COMPOSE: { Rng pr = {rng_mix(partSeed, 0x636f6d70U)}; for (int i = 0; i < 4; i++) g->perm[i] = i; for (int i = 3; i > 0; i--) { const int j = rng_int(&pr, i + 1), t = g->perm[i]; g->perm[i] = g->perm[j]; g->perm[j] = t; }
    g->map[0] = rng_int(&pr, 2); g->map[1] = !g->map[0]; g->good = rng_int(&pr, 2); g->best = rng_int(&pr, 2); g->extra = 10 + rng_int(&g->r, 11); compose_block(g); break; }
  default: break; }
  if (GYM_FAMS[fam].cont) { g->sp = (float)rng_range(&g->r, 0.12, 0.2); g->rot = rng_int(&g->r, 4); g->x = (float)rng_range(&g->r, -0.9, 0.9); g->y = (float)rng_range(&g->r, -0.9, 0.9);
    if (fam == GF_WATER || fam == GF_WATERMOVE) { g->gx = (float)rng_range(&g->r, -0.7, 0.7); g->gy = (float)rng_range(&g->r, -0.7, 0.7); }
    if (fam == GF_FORAGE) c_place(g, &g->qx, &g->qy, g->x, g->y, 1.0f);
    if (fam == GF_PLACE) { g->gx = (float)rng_range(&g->r, -0.7, 0.7); g->gy = (float)rng_range(&g->r, -0.7, 0.7); c_place(g, &g->qx, &g->qy, g->gx, g->gy, 0.6f); /* qx, qy: its start, the same at every trial */ }
    if (fam == GF_NAVTURN) g->extra = 700 + rng_int(&g->r, 601);
    if (fam == GF_ROOMS) { do { memset(g->wall, 0, sizeof g->wall); const int nw = rng_int(&g->r, 4); for (int w = 0; w < nw; w++) { const int v = rng_int(&g->r, 2), len = 3 + rng_int(&g->r, 5), a0 = rng_int(&g->r, GYM_RG - len + 1), b0 = 1 + rng_int(&g->r, GYM_RG - 2); for (int k = 0; k < len; k++) g->wall[v ? (a0 + k) * GYM_RG + b0 : b0 * GYM_RG + a0 + k] = 1; } } while (!r_whole(g));
      g->home = rng_int(&g->r, 2); while (!r_free(g, g->x, g->y)) { g->x = (float)rng_range(&g->r, -0.9, 0.9); g->y = (float)rng_range(&g->r, -0.9, 0.9); }
      if (g->home) { g->qx = g->x; g->qy = g->y; do c_place(g, &g->gx, &g->gy, g->qx, g->qy, 0.6f); while (!r_free(g, g->gx, g->gy)); } }
    if (is_grid(fam)) grid_walls(g, fam == GF_GRIDMAZE); if (fam == GF_WALLADD) memset(g->wall, 0, sizeof g->wall);
    c_new(g); c_obs(g); }
}
void gym_init_gen(Gym *g, const GymGen *s0, uint32_t seed) {
  GymGen s = *s0; gym_gen_fix(&s); if (s.leaf[0].kind == GL_FIELD) { gym_init_parts(g, s.leaf[0].strike ? GF_FORAGE : GF_NAV, seed, seed); g->gen = s; return; }
  gym_init_parts(g, GF_GEN, seed, seed); g->gen = s; int at = 0; // the cue places: a shuffled order (perm), each leaf its own
  for (int k = 0; k < s.n; k++) { const GymLeaf *l = &s.leaf[k]; const int need = l->kind == GL_CUE ? l->nC : l->kind == GL_SEQ ? 3 : l->kind == GL_FORK ? 4 : 0; for (int i = 0; i < need; i++) g->gl[k].ch[i] = (int8_t)g->perm[(at + i) % 4]; at += need; gen_rule(g, k, 1); }
}
float gym_step(Gym *g, const float *a) {
  g->t++; const float keep = g->obs[GO_BIAS]; memset(g->obs, 0, sizeof g->obs); g->obs[GO_BIAS] = keep;
  if (GYM_FAMS[g->fam].cont) { c_step(g, a); c_obs(g); }
  else { if (g->f >= 0 && g->f == g->F - 1) d_out(g, a); else g->f++;
    if (g->f == 0 && !(g->fam == GF_MAZE || g->fam == GF_MAZERECALL)) d_new(g);
    if (g->f >= 0) d_frame(g); }
  const float r = g->pend[g->t % GYM_PEND]; g->pend[g->t % GYM_PEND] = 0; g->obs[GO_RP] = r > 0 ? r : 0; g->obs[GO_RN] = r < 0 ? -r : 0; return r;
}
void gym_result(const Gym *g, GymRes *res) {
  const GymFam *F = &GYM_FAMS[g->fam]; memset(res, 0, sizeof *res); res->trials = g->nTr; res->problems = g->problem + 1; res->first = g->ttc[0]; res->firstAt = g->firstAt; res->later = -1;
  { int n = 0, s = 0; for (int i = g->nTr * 3 / 4; i < g->nTr; i++) { s += g->ok[i]; n++; } res->accLast = n ? (float)s / (float)n : 0; }
  // Efficiency: for each problem, 1 - (trials to its criterion) / cap, and 0 where it was never met. The last problem counts only if it was met or ran its length.
  double e = 0, lat = 0; int ne = 0, nl = 0; const int np = g->problem + 1 < GYM_MAXP ? g->problem + 1 : GYM_MAXP;
  for (int p = 0; p < np; p++) { const int hit = g->ttc[p], last = p == g->problem; if (last && !hit && g->pn[p] < F->cap && np > 1) continue;
    const double v = hit && hit < F->cap ? 1 - (double)hit / F->cap : 0; e += v; ne++; if (p > 0) { lat += hit ? (hit < F->cap ? hit : F->cap) : F->cap; nl++; } }
  res->eff = ne ? (float)(e / ne) : 0; res->laterN = nl; if (nl) res->later = (float)(lat / nl);
  if (g->fam == GF_PAIRS) { int s2 = 0, n2 = 0, np2 = 0; for (int i = 0; i < g->nTr; i++) { if (g->aux[i] == 0) np2++; if (g->aux[i] == 1) { s2 += g->ok[i]; n2++; } } res->h2[0] = n2 ? (float)s2 / (float)n2 : 0; res->problems = np2; } // a pair's second trial, as Harlow's is measured; its pairs as its problems (efficiency as it was)
  if (g->fam == GF_HARLOW) { int s[4] = {0}, n[4] = {0}, sl = 0, nlh = 0, prob = 0; const int probs = g->nTr / 6; // the second trial of each problem, by quarter of the problems; efficiency: trials 2 to 6 of the last half, from chance (0) to all right (1)
    for (int i = 0; i < g->nTr; i++) { if (g->aux[i] == 0 && i > 0) prob++; if (prob >= probs) break; const int q = probs ? prob * 4 / probs : 0; if (g->aux[i] == 1) { s[q] += g->ok[i]; n[q]++; } if (g->aux[i] >= 1 && q >= 2) { sl += g->ok[i]; nlh++; } }
    for (int q = 0; q < 4; q++) res->h2[q] = n[q] ? (float)s[q] / (float)n[q] : 0; const float acc = nlh ? (float)sl / (float)nlh : 0.5f; res->eff = acc > 0.5f ? 2 * acc - 1 : 0; res->problems = probs; }
  for (int q = 0; q < 8; q++) res->cmp[q] = -1;
  memcpy(res->fs, g->fs, sizeof res->fs);
  if (g->fam == GF_TOOLW || g->fam == GF_TOOL) { const int *c = g->cw; const float k = c[14] ? 1000.f / (float)c[14] : 0; // toolwarm's counts: the share of its moves that were toward (of toward and away): the food at the warm-up's end; the shut food early, late; the lever while shut early, late; the food once open; then opens and feeds a 1000 thoughts, late
    #define SH(a) (c[a] + c[a + 1] ? (float)c[a] / (float)(c[a] + c[a + 1]) : 0.5f)
    res->cmp[0] = SH(0); res->cmp[1] = SH(2); res->cmp[2] = SH(4); res->cmp[3] = c[16] ? (float)c[18] / (float)c[16] : 0; res->cmp[4] = c[17] ? (float)c[19] / (float)c[17] : 0; res->cmp[5] = SH(10); res->cmp[6] = (float)c[12] * k; res->cmp[7] = (float)c[13] * k; // 3, 4: the share of its thoughts with the food shut that it spent at the food, early and late (5 to 7 were once behind this note, and so never set)
    #undef SH
  }
  if (g->fam == GF_COMPOSE) { double s[8] = {0}; int n[8] = {0}, vis[4] = {0}, seen[7] = {0}, st = 0, f10 = 0, f10n = 0; // (a problem's first trial is st)
    for (int p = 0; p < np; p++) { const int hit = g->ttc[p], k = g->pk[p], len = g->pn[p]; if (p == g->problem && !hit && len < F->cap) break; const double v = hit ? hit : F->cap;
      if (k < 16) { const int q = vis[k] < 2 ? vis[k] : 2; vis[k]++; s[q] += v; n[q]++; }
      else { const int m = k - 16; if (!seen[m]) { seen[m] = 1; s[3] += v; n[3]++; s[4] += hit != 0; if (len >= 10) { for (int i = 0; i < 10 && st + i < g->nTr; i++) f10 += g->ok[st + i]; f10n += 10; } } else { s[6] += v; n[6]++; } }
      st += len; }
    for (int q = 0; q < 3; q++) if (n[q]) res->cmp[q] = (float)(s[q] / n[q]);
    if (n[3]) { res->cmp[3] = (float)(s[3] / n[3]); res->cmp[4] = (float)(s[4] / n[3]); } res->cmp[5] = (float)n[3]; if (n[6]) res->cmp[6] = (float)(s[6] / n[6]); if (f10n) res->cmp[7] = (float)f10 / (float)f10n; }
}
void gym_free(Gym *g) { free(g->ok); free(g->aux); free(g->at); g->ok = g->aux = NULL; g->at = NULL; }
