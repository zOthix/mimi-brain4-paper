// Self-curriculum meta-training (native/findings/brain_v4_meta5.md): one learner (N lives blended, as b4_gym --curric --share) that
// makes its own problems, solves them, and is paid as a maker for problems it can learn but has not yet mastered, and more for ones
// bigger than any it has solved. The problems are points of the gym's generated task space (gym.h GymGen).
// usage: b4_self --groups "self|rand|mix|fixed" [--fams list] --curric K --share E --life T --n N --seed0 S --set "..." --save path
//                [--props P] [--snap K] [--cpu] [--noise 0.25] [--load mind.b4: every group starts from this mind]
//   A group is one learner of N lives; every group has the same seeds. Its kind:
//   fixed: the fixed curriculum, as b4_gym --curric (the same bits as its group 0).
//   self:  P lives a stretch are the maker (the same mind: its senses show a solved problem and the role, its three acts choose how
//          to change it, what it feels is the learnability of what it made); the other lives each solve one of the problems the
//          makers made in the stretch before.
//   rand:  every life solves a generated problem drawn without a maker (a random walk from the simplest ones).
//   mix:   half the lives live the fixed curriculum, the other half are a self group (P / 2 makers).
// Lines: "G g SELF ..." every 10 stretches (the problems lived, how many were solved, their size, the frontier, the makers' pay),
// "G g RFAM ..." for the fixed lives (as b4_gym), "G g GPAIR ..." (object pairs: second-trial accuracy and pairs lived so far),
// "G g TASK ..." (the biggest solved problems). The mind is saved to <save>.g<g> every 10 stretches, and to <save>.g<g>.s<k> every --snap.
#include "brain4.h"
#include "gym.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
enum { GK_FIXED, GK_SELF, GK_RAND, GK_MIX };
enum { LM_FIXED, LM_GEN, LM_PROP };
#define MAXF 96
#define MAXG 8
#define NCELL (1 << 15)
// What is known of a problem (a cell: one point of the space): s: the share of lives that solved it (a moving mean over the
// stretches it was lived in); fast, slow: two moving means of its efficiency (fast over slow: it is being learned now).
typedef struct Cell { GymGen spec; int used, visits, lives, cnt, nNow; float size, s, fast, slow; double okNow, effNow; } Cell;
typedef struct Arch { Cell *c; int n; float frontier; int *par, nPar; GymGen *next, *made; int nNext, nMade, capMade; double payNow; int payN, bigN; } Arch;
static const GymGen SEEDS[4] = {{1, 0, 0, 0, 0, 0, {{GL_CUE, 2, 2, 0, 0, 0}}}, {1, 0, 0, 0, 0, 0, {{GL_ARM, 0, 2, 0, 0, 0}}}, {1, 0, 0, 0, 0, 0, {{GL_PAIR, 0, 0, 0, 0, 10}}}, {1, 0, 0, 0, 0, 0, {{GL_FIELD, 0, 0, 0, 0, 0}}}};
static Cell *cell(Arch *A, const GymGen *s, int make) { uint32_t h = 2166136261u; const uint8_t *b = (const uint8_t *)s; for (size_t i = 0; i < sizeof *s; i++) h = (h ^ b[i]) * 16777619u;
  for (int i = (int)(h & (NCELL - 1));; i = (i + 1) & (NCELL - 1)) { Cell *c = &A->c[i]; if (c->used && !memcmp(&c->spec, s, sizeof *s)) return c;
    if (!c->used) { if (!make || A->n > NCELL / 2) return NULL; c->used = 1; c->spec = *s; c->size = gym_gen_size(s); A->n++; return c; } } }
static int lvl(int v, const int *L, int n, int dir) { int at = 0; for (int i = 0; i < n; i++) if (abs(L[i] - v) < abs(L[at] - v)) at = i; at += dir; return L[at < 0 ? 0 : at >= n ? n - 1 : at]; }
// A problem changed in one way. group: 0 its cues, options or kind; 1 its waits; 2 its changes and chance; 3 its length and stages.
// dir: toward bigger (1) or smaller (-1). sub: which of the group's two. A stage added is the first leaf of a problem already solved.
static GymGen mutate(const Arch *A, GymGen p, int group, int dir, int sub, Rng *r) {
  static const int GAP[6] = {0, 1, 2, 4, 6, 8}, LATE[6] = {0, 1, 2, 4, 8, 12}, PL[5] = {18, 14, 10, 6, 4}, BL[4] = {160, 80, 40, 20}; const int k = rng_int(r, p.n); GymLeaf *l = &p.leaf[k];
  if (group == 0 && !sub) { if (l->kind == GL_CUE && !l->strike && rng_next(r) < 0.5) l->opt = dir > 0 ? 4 : 2; else if (l->kind == GL_CUE) l->nC = (uint8_t)(l->nC + dir); else if (l->kind == GL_ARM) l->opt = dir > 0 ? 4 : 2; else if (l->kind == GL_PAIR) l->strike = dir > 0; }
  else if (group == 0) { static const int UP[5] = {GL_CUE, GL_PAIR, GL_MATCH, GL_SEQ, GL_FORK}, DN[3] = {GL_ARM, GL_CUE, GL_FIELD}; const int kind = dir > 0 ? UP[rng_int(r, 5)] : DN[rng_int(r, 3)]; const int st = rng_next(r) < 0.25;
    memset(l, 0, sizeof *l); l->kind = (uint8_t)kind; l->nC = 2; l->opt = 2; l->L = kind == GL_PAIR ? 10 : 3; l->strike = st; }
  else if (group == 1 && !sub) { for (int i = 0; i < p.n; i++) { GymLeaf *q = &p.leaf[(k + i) % p.n]; if (q->kind == GL_CUE || q->kind == GL_MATCH) { q->gap = (uint8_t)lvl(q->gap, GAP, 6, dir); break; } } }
  else if (group == 1) p.late = (uint8_t)lvl(p.late, LATE, 6, dir);
  else if (group == 2 && !sub) { if (p.sw == 2 && dir > 0) p.B = (uint8_t)lvl(p.B, BL, 4, 1); else { const int sw = p.sw + dir; p.sw = (uint8_t)(sw < 0 ? 0 : sw > 2 ? 2 : sw); if (p.sw == 2 && !p.B) p.B = 80; } }
  else if (group == 2) { const int pr = p.prob + dir; p.prob = (uint8_t)(pr < 0 ? 0 : pr > 2 ? 2 : pr); }
  else { int done = 0; if (!sub) for (int i = 0; i < p.n && !done; i++) { GymLeaf *q = &p.leaf[(k + i) % p.n]; if (q->kind == GL_FORK) { q->L = (uint8_t)(q->L + dir); done = 1; } else if (q->kind == GL_PAIR) { q->L = (uint8_t)lvl(q->L, PL, 5, dir); done = 1; } }
    if (!done) { if (dir < 0) { if (p.n > 1) p.n--; } else if (p.n < 3) { const GymGen *o = A && A->nPar ? &A->c[A->par[rng_int(r, A->nPar)]].spec : &SEEDS[rng_int(r, 3)]; if (p.n == 1) p.mode = rng_next(r) < 0.5; p.leaf[p.n] = o->leaf[0]; p.n++; } } }
  gym_gen_fix(&p); return p; }
// What a maker is paid for a problem: nothing if it is known to be always solved or never solved; most where about half the lives
// solve it and where it is being learned now; something for one never tried (it is one change away from a solved one); more if it is
// bigger than every problem solved so far. A problem made again and again in one stretch pays less each time.
static float worth(Arch *A, const GymGen *ch, int count) { Cell *c = cell(A, ch, 1); if (!c) return 0; float r;
  if (!c->visits) r = 0.3f; else { const float prog = c->fast > c->slow ? c->fast - c->slow : 0; r = 0.6f * 4 * c->s * (1 - c->s) + 2 * prog; if (r > 1) r = 1; if (c->visits >= 2 && (c->s < 0.02f || c->s > 0.98f) && prog < 0.01f) r = 0; }
  if (r > 0 && c->size > A->frontier) r += 0.3f;
  r /= 1 + (float)c->cnt / 8; if (count) c->cnt++; return r; }
typedef struct Life { Gym g; int mode, hasG; uint32_t seed; Rng r, tr; B4 *b; float rew, act[GYM_NACT], obs[GYM_NOBS]; GymGen task, parent; int phase; double lastEff; int lastN; } Life;
static void prop_show(Arch *A, Life *l) { // the maker's senses: its role, and the solved problem it is to change
  float *o = l->obs; memset(o, 0, sizeof l->obs); o[GO_BIAS] = 1; o[GO_DEMO] = 1; o[GO_DEMO_R] = -1; if (l->phase) return;
  l->parent = A->nPar && rng_next(&l->tr) > 0.2 ? A->c[A->par[rng_int(&l->tr, A->nPar)]].spec : SEEDS[rng_int(&l->tr, 4)]; const GymGen *p = &l->parent; const Cell *c = cell(A, p, 0);
  o[GO_GO] = 1; o[GO_C0] = p->leaf[0].kind / 3.f - 1; o[GO_C1] = p->leaf[0].opt == 4 ? 1.f : -1.f; o[GO_C2] = p->leaf[0].gap / 4.f - 1; o[GO_C3] = p->leaf[0].strike ? 1.f : -1.f; o[GO_D0] = p->late / 6.f - 1; o[GO_D1] = p->prob - 1.f; o[GO_D2] = p->sw - 1.f; o[GO_D3] = p->n - 2.f;
  const float z = gym_gen_size(p) / 10 - 1; o[GO_PX] = z > 1 ? 1 : z; o[GO_PY] = c && c->visits ? 2 * c->s - 1 : 0; o[GO_FX] = A->frontier / 10 - 1 > 1 ? 1 : A->frontier / 10 - 1; o[GO_FY] = p->mode ? 1.f : -1.f; o[GO_LX] = p->n > 1 ? p->leaf[1].kind / 3.f - 1 : 0; o[GO_LY] = p->n > 2 ? p->leaf[2].kind / 3.f - 1 : 0; }
static float prop_step(Arch *A, Life *l, int keep) { float r = 0;
  if (!l->phase) { const float *a = l->act; const int group = a[0] < -0.5f ? 0 : a[0] < 0 ? 1 : a[0] < 0.5f ? 2 : 3; const GymGen ch = mutate(A, l->parent, group, a[1] > 0 ? 1 : -1, a[2] > 0, &l->tr);
    r = worth(A, &ch, 1); A->payNow += (double)r; A->payN++; A->bigN += gym_gen_size(&ch) > A->frontier;
    if (keep) { if (A->nMade == A->capMade) { A->capMade = A->capMade ? A->capMade * 2 : 4096; A->made = realloc(A->made, sizeof(GymGen) * (size_t)A->capMade); if (!A->made) abort(); } A->made[A->nMade++] = ch; } }
  l->phase = !l->phase; prop_show(A, l); l->obs[GO_RP] = r; return r; }
static double now_s(void) { struct timespec a; clock_gettime(CLOCK_MONOTONIC, &a); return (double)a.tv_sec + (double)a.tv_nsec / 1e9; }
static const char *arg(int argc, char **argv, const char *k, const char *d) { for (int i = 1; i < argc - 1; i++) if (!strcmp(argv[i], k)) return argv[i + 1]; return d; }
static int has(int argc, char **argv, const char *k) { for (int i = 1; i < argc; i++) if (!strcmp(argv[i], k)) return 1; return 0; }
static void spec_print(const GymGen *s) { static const char *KN[GL_N] = {"cue", "arm", "pair", "match", "seq", "fork", "field"};
  for (int i = 0; i < s->n; i++) { const GymLeaf *l = &s->leaf[i]; printf("%s%s", i ? (s->mode ? ">" : "+") : "", KN[l->kind]); if (l->nC) printf(" c%d", l->nC); if (l->opt == 4) printf(" o4"); if (l->gap) printf(" gap%d", l->gap); if (l->strike) printf(" strike"); if (l->L) printf(" L%d", l->L); }
  if (s->late) printf(" late%d", s->late); if (s->prob) printf(" prob%d", s->prob); if (s->sw) printf(" sw%d", s->sw); if (s->B) printf(" B%d", s->B); }
int main(int argc, char **argv) {
  const int N = atoi(arg(argc, argv, "--n", "128")), LIFE = atoi(arg(argc, argv, "--life", "3000")), K = atoi(arg(argc, argv, "--curric", "200")), SHARE = atoi(arg(argc, argv, "--share", "4")), P = atoi(arg(argc, argv, "--props", "16")), SNAP = atoi(arg(argc, argv, "--snap", "50"));
  const uint32_t seed0 = (uint32_t)strtoul(arg(argc, argv, "--seed0", "400000"), NULL, 10); const double noise = atof(arg(argc, argv, "--noise", "0.25")); const char *save = arg(argc, argv, "--save", NULL);
  B4Set set = b4_set_for(GYM_NOBS, GYM_NACT); if (!b4_set_parse(&set, arg(argc, argv, "--set", ""))) { fprintf(stderr, "b4_self: a setting in --set is not known\n"); return 2; }
  // B4_CHOICE=bin|four (as in b4_gym.c): the minds' acts are choices (brain4.h B4Spec; with --set "cat=1" drawn from a softmax): three choices of two, or one of four (the first and third acts) and one of two. Six outputs; a mind given by --load must have been raised the same way.
  static const int ch_bin[3] = {2, 2, 2}, ch_four[2] = {4, 2}; const char *ce = getenv("B4_CHOICE"); const int CHOICE = ce && !strcmp(ce, "bin") ? 1 : ce && !strcmp(ce, "four") ? 2 : 0; if (CHOICE) set.no = 6;
  int fams[MAXF], nF = 0; { char buf[1024]; snprintf(buf, sizeof buf, "%s", arg(argc, argv, "--fams", "bandit,reversal,delay,memory,sequence,nav,forage,cuereward,match,gonogo,pairs*3")); char *sv = NULL;
    for (char *p = strtok_r(buf, ",", &sv); p; p = strtok_r(NULL, ",", &sv)) { int w = 1; char *st = strchr(p, '*'); if (st) { *st = 0; w = atoi(st + 1); } const int f = gym_fam(p); if (f < 0 || w < 1) { fprintf(stderr, "b4_self: no family %s\n", p); return 2; } for (int q = 0; q < w && nF < MAXF; q++) fams[nF++] = f; } }
  int kind[MAXG], G = 0; { char buf[256]; snprintf(buf, sizeof buf, "%s", arg(argc, argv, "--groups", "self")); char *sv = NULL;
    for (char *p = strtok_r(buf, "|", &sv); p && G < MAXG; p = strtok_r(NULL, "|", &sv)) kind[G++] = !strcmp(p, "fixed") ? GK_FIXED : !strcmp(p, "rand") ? GK_RAND : !strcmp(p, "mix") ? GK_MIX : GK_SELF; }
  const int gpu = !has(argc, argv, "--cpu") && b4_gpu_load(NULL), nL = N * G; Life *L = calloc((size_t)nL, sizeof(Life)); B4 **list = malloc(sizeof(B4 *) * (size_t)nL); Arch *AR = calloc((size_t)G, sizeof(Arch)); if (!L || !list || !AR) abort();
  for (int g = 0; g < G; g++) { Arch *A = &AR[g]; A->c = calloc(NCELL, sizeof(Cell)); A->par = malloc(sizeof(int) * NCELL); A->next = malloc(sizeof(GymGen) * 4096); if (!A->c || !A->par || !A->next) abort(); }
  B4 *start = NULL; { const char *lp = arg(argc, argv, "--load", NULL); if (lp) { start = b4_load_path(lp); if (!start) { fprintf(stderr, "b4_self: %s is not a mind this build can load\n", lp); return 2; } b4_retune(start, arg(argc, argv, "--set", "")); } }
  for (int i = 0; i < nL; i++) { Life *l = &L[i]; l->seed = seed0 + (uint32_t)(i % N); l->r.s = rng_mix(l->seed, 77u); l->b = b4_new(set, NULL, &l->r); if (CHOICE) b4_set_spec(l->b, 0, CHOICE == 2 ? 2 : 3, CHOICE == 2 ? ch_four : ch_bin); list[i] = l->b; if (start) b4_copy(l->b, start); /* --load: every life starts as this mind (made with the same --set sizes), then lives on with --set's learning */
    const int gk = kind[i / N], j = i % N; l->mode = gk == GK_FIXED ? LM_FIXED : gk == GK_RAND ? LM_GEN : gk == GK_SELF ? (j < P ? LM_PROP : LM_GEN) : j < N / 2 ? LM_FIXED : j < N / 2 + P / 2 ? LM_PROP : LM_GEN; }
  const double t0 = now_s(); static double rfE[MAXG * GF_N], rfA[MAXG * GF_N], rfH[MAXG * GF_N], cumP[MAXG * GF_N]; static int rfN[MAXG * GF_N];
  static double sE[MAXG], sOk[MAXG], sZ[MAXG], sTriv[MAXG], sNever[MAXG], sNew[MAXG], gp2[MAXG], gpProb[MAXG]; static int sN[MAXG], gp2n[MAXG];
  for (int seg = 0; seg < K; seg++) {
    for (int g = 0; g < G; g++) { Arch *A = &AR[g]; // the problems made in the last stretch become this one's; the solved problems makers start from
      A->nNext = 0; for (int q = 0; q < 4096 && A->nMade; q++) { Rng r = {rng_mix(seed0, 90000u + (uint32_t)seg * 4096u + (uint32_t)q)}; A->next[A->nNext++] = A->made[rng_int(&r, A->nMade)]; } A->nMade = 0;
      A->nPar = 0; A->frontier = 0; for (int i = 0; i < NCELL; i++) { Cell *c = &A->c[i]; if (!c->used) continue; c->cnt = 0; if (c->visits >= 1 && c->s >= 0.3f) A->par[A->nPar++] = i; if (c->visits >= 2 && c->s >= 0.5f && c->size > A->frontier) A->frontier = c->size; } }
    for (int i = 0; i < nL; i++) { Life *l = &L[i]; const int g = i / N; Arch *A = &AR[g]; l->tr.s = rng_mix(l->seed, 5000u + (uint32_t)seg); l->hasG = 0;
      if (l->mode == LM_FIXED) { Rng q = {rng_mix(l->seed, 1000u + (uint32_t)(seg / nF))}; int ord[MAXF]; for (int k = 0; k < nF; k++) ord[k] = k; for (int k = nF - 1; k > 0; k--) { const int j = rng_int(&q, k + 1), t = ord[k]; ord[k] = ord[j]; ord[j] = t; }
        if (seg % nF == 0) { l->lastEff = 0; l->lastN = 0; } gym_init_parts(&l->g, fams[ord[seg % nF]], rng_mix(l->seed, (uint32_t)seg), rng_mix(l->seed, (uint32_t)seg)); l->hasG = 1; }
      else if (l->mode == LM_GEN) { if (kind[g] == GK_RAND) { l->task = SEEDS[rng_int(&l->tr, 4)]; const int m = rng_int(&l->tr, 9); for (int q = 0; q < m; q++) l->task = mutate(NULL, l->task, rng_int(&l->tr, 4), rng_next(&l->tr) < 0.7 ? 1 : -1, rng_int(&l->tr, 2), &l->tr); }
        else l->task = A->nNext ? A->next[(i % N) / 4] : SEEDS[(i % N) / 4 % 4]; // four lives a problem (next is a sample already)
        gym_gen_fix(&l->task); gym_init_gen(&l->g, &l->task, rng_mix(l->seed, (uint32_t)seg)); l->hasG = 1; }
      else { l->phase = 1; prop_step(A, l, 0); l->obs[GO_RP] = 0; }
      b4_fast_clear(l->b); l->rew = 0; }
    if (seg == 0) for (int g = 0; g < G; g++) b4_blend(list + g * N, N);
    for (int t = 0; t < LIFE; t++) {
      // (on the CPU: the lives' thoughts side by side in OMP_NUM_THREADS threads; the same bits)
      #pragma omp parallel for schedule(static) if (!gpu)
      for (int i = 0; i < nL; i++) { Life *l = &L[i]; b4_feed(l->b, l->hasG ? l->g.obs : l->obs, (double)l->rew, 0, 0, noise, &l->r, 0, NULL); if (!gpu) b4_run(l->b); }
      if (gpu) b4_gpu_run(list, nL);
      for (int i = 0; i < nL; i++) { Life *l = &L[i]; if (CHOICE == 2) { const int c = b4_act_choice(l->b, 0); l->act[0] = c & 1 ? 1.f : -1.f; l->act[2] = c & 2 ? 1.f : -1.f; l->act[1] = b4_act_choice(l->b, 1) ? 1.f : -1.f; } else if (CHOICE) for (int o = 0; o < GYM_NACT; o++) l->act[o] = b4_act_choice(l->b, o) ? 1.f : -1.f; else
        for (int o = 0; o < GYM_NACT; o++) l->act[o] = b4_out(l->b)[o]; l->rew = l->hasG ? gym_step(&l->g, l->act) : prop_step(&AR[i / N], l, t >= LIFE * 2 / 3); }
      if (t % SHARE == SHARE - 1) {
        #pragma omp parallel for schedule(static) if (!gpu)
        for (int g = 0; g < G; g++) b4_blend(list + g * N, N); }
    }
    for (int i = 0; i < nL; i++) { Life *l = &L[i]; const int g = i / N; Arch *A = &AR[g]; if (!l->hasG) continue; GymRes r; gym_result(&l->g, &r); const int fam = l->g.fam, gf = g * GF_N + fam;
      if (l->mode == LM_FIXED) { l->lastEff += (double)r.eff; l->lastN++; rfE[gf] += (double)r.eff; rfA[gf] += (double)r.accLast; rfN[gf]++; cumP[gf] += r.problems; rfH[gf] += fam == GF_PAIRS ? (double)r.h2[0] : 0; }
      else { const int cap = GYM_FAMS[fam].cap, ok = r.first > 0 && r.first <= cap && (fam != GF_GEN || !l->task.sw || (r.laterN >= 1 && r.later <= 0.75f * cap)); /* solved: its criterion met, and where the rule changes, met again after changes (a mean over the later problems under 3/4 of the cap) */ Cell *c = cell(A, &l->task, 1); sN[g]++; sE[g] += (double)r.eff; sOk[g] += ok; sZ[g] += (double)gym_gen_size(&l->task);
        if (c) { sTriv[g] += c->visits >= 2 && c->s > 0.98f; sNever[g] += c->visits >= 2 && c->s < 0.02f; sNew[g] += c->visits == 0; c->nNow++; c->okNow += ok; c->effNow += (double)r.eff; c->lives++; }
        if (fam == GF_GEN && l->task.n == 1 && l->task.leaf[0].kind == GL_PAIR && !l->task.leaf[0].strike) { int s2 = 0, n2 = 0, np = 0; for (int q = 0; q < l->g.nTr; q++) { np += l->g.aux[q] == 0; if (l->g.aux[q] == 1) { s2 += l->g.ok[q]; n2++; } } if (n2) { gp2[g] += (double)s2 / n2; gp2n[g]++; } gpProb[g] += np; } }
      gym_free(&l->g); }
    for (int g = 0; g < G; g++) { Arch *A = &AR[g]; for (int i = 0; i < NCELL; i++) { Cell *c = &A->c[i]; if (!c->used || !c->nNow) continue; const float x = (float)(c->okNow / c->nNow), e = (float)(c->effNow / c->nNow);
        if (!c->visits) { c->s = x; c->fast = c->slow = e; } else { c->s += 0.4f * (x - c->s); c->fast += 0.5f * (e - c->fast); c->slow += 0.1f * (e - c->slow); } c->visits++; c->nNow = 0; c->okNow = 0; c->effNow = 0; } }
    const int last = seg == K - 1;
    for (int g = 0; g < G; g++) { Arch *A = &AR[g]; const int hasFixed = kind[g] == GK_FIXED || kind[g] == GK_MIX;
      if (hasFixed && (seg % nF == nF - 1 || last)) { double e = 0; int n = 0; for (int i = g * N; i < (g + 1) * N; i++) if (L[i].mode == LM_FIXED) { e += L[i].lastEff / (L[i].lastN ? L[i].lastN : 1); n++; }
        printf("G %d ROUND %d stretches %d mean_eff %.4f seconds %.0f\n", g, seg / nF, seg + 1, e / n, now_s() - t0);
        if (rfN[g * GF_N + GF_PAIRS]) printf("G %d RTRIAL2 %d pairs %.4f problems_so_far %.0f\n", g, seg / nF, rfH[g * GF_N + GF_PAIRS] / rfN[g * GF_N + GF_PAIRS], cumP[g * GF_N + GF_PAIRS]);
        printf("G %d RFAM %d", g, seg / nF); for (int f = 0; f < GF_N; f++) { const int gf = g * GF_N + f; if (rfN[gf]) printf(" %s %.3f %.3f", GYM_FAMS[f].name, rfE[gf] / rfN[gf], rfA[gf] / rfN[gf]); rfE[gf] = 0; rfA[gf] = 0; rfN[gf] = 0; rfH[gf] = 0; } printf("\n"); }
      if (kind[g] != GK_FIXED && (seg % 10 == 9 || last)) { int known = 0, solved = 0; for (int i = 0; i < NCELL; i++) if (A->c[i].used && A->c[i].visits) { known++; solved += A->c[i].s >= 0.5f; } const double n = sN[g] ? sN[g] : 1;
        printf("G %d SELF %d lived %d eff %.4f solved %.3f size %.2f frontier %.2f cells %d cells_solved %d known_trivial %.3f known_never %.3f new %.3f maker_pay %.3f maker_bigger %.3f seconds %.0f\n", g, seg + 1, sN[g], sE[g] / n, sOk[g] / n, sZ[g] / n, A->frontier, known, solved, sTriv[g] / n, sNever[g] / n, sNew[g] / n, A->payN ? A->payNow / A->payN : 0., A->payN ? (double)A->bigN / A->payN : 0., now_s() - t0);
        if (gp2n[g]) printf("G %d GPAIR %d trial2 %.4f pairs_so_far %.0f\n", g, seg + 1, gp2[g] / gp2n[g], gpProb[g]);
        sN[g] = 0; sE[g] = 0; sOk[g] = 0; sZ[g] = 0; sTriv[g] = 0; sNever[g] = 0; sNew[g] = 0; gp2[g] = 0; gp2n[g] = 0; A->payNow = 0; A->payN = 0; A->bigN = 0;
        if (seg % 50 == 49 || last) { int top[6], nt = 0; // the six biggest problems solved by half the lives or more
          for (int q = 0; q < 6; q++) { int best = -1; for (int i = 0; i < NCELL; i++) { const Cell *c = &A->c[i]; if (!c->used || c->visits < 2 || c->s < 0.5f) continue; int in = 0; for (int w = 0; w < nt; w++) in |= top[w] == i; if (!in && (best < 0 || c->size > A->c[best].size)) best = i; } if (best < 0) break; top[nt++] = best; }
          for (int q = 0; q < nt; q++) { const Cell *c = &A->c[top[q]]; printf("G %d TASK %d size %.1f solved %.2f eff %.2f lives %d: ", g, seg + 1, c->size, c->s, c->fast, c->lives); spec_print(&c->spec); printf("\n"); } } }
      fflush(stdout);
      if (save && (seg % 10 == 9 || last || (SNAP > 0 && seg % SNAP == SNAP - 1))) { Life *l = &L[(g + 1) * N - 1]; char sp[1100]; if (last) b4_fast_clear(l->b); snprintf(sp, sizeof sp, "%s.g%d", save, g); FILE *f = fopen(sp, "wb"); if (f) { b4_save(l->b, f); fclose(f); }
        if (SNAP > 0 && seg % SNAP == SNAP - 1 && !last) { snprintf(sp, sizeof sp, "%s.g%d.s%d", save, g, seg + 1); f = fopen(sp, "wb"); if (f) { b4_save(l->b, f); fclose(f); } } } }
  }
  fprintf(stderr, "%d lives x %d thoughts in %.0f s (%s)\n", nL, LIFE * K, now_s() - t0, gpu ? "gpu" : "cpu, no gpu"); return 0;
}
