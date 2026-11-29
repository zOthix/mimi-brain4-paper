// One mind over more than one domain (native/findings/brain_v4_allround.md): the gym's task families and the image line's one-hot
// binding life, lived by the lives of ONE learner through one common frame of senses and acts. libbrain4 and the gym alone.
// The common frame (nothing in it says which domain a life is in):
//   senses: [0 .. GYM_NOBS-1] the gym's places as they are (GO_BIAS always 1; GO_RP, GO_RN what was just felt, in every domain);
//           [GYM_NOBS .. +P-1] what is shown (the one-hot life: the place of the item shown is 1);
//           [GYM_NOBS+P .. +WAY-1] the last trial's right label (one place at 1). A place a domain does not use is 0.
//   acts:   [0 .. GYM_NACT-1] the gym's three; [GYM_NACT .. +WAY-1] a choice: the largest is the answer.
// The binding life is b4_omni's `--onehot 2 --study 1 --with 0` (brain_v4_image.md s.6c): a problem is PROB trials; W items (the
// first W places) each get one of the first W label places by chance; the first W trials show each item once (study), the rest
// show one by chance (queries). With the next thought come the last trial's right label and what it felt (GO_RP 1 for right,
// GO_RN 1 for wrong; the reward is 1 for right). --curf F: W begins at 2 and takes one more, up to WAY, when a stretch's queries
// are 1/W + F (1 - 1/W) or more right.
// --raise S: N lives are one learner (blended every --share thoughts), S stretches of --life thoughts. In a stretch --gym G of the
// N lives are in the gym (a family of --fams by chance, a new problem draw) and the others in the binding life; which lives, turns
// by one a stretch, so every life changes domain as the raising goes. Fast links are emptied at every stretch. G = N: the gym's
// twin; G = 0: the binding twin; both with the same mind shape as the mixed one.
// --read: a mind (--load; none: a newborn of --set) lived as --live says on fresh draws: --lives lives of every family of --fams,
// and --lives binding lives at WAY items. Lines: READ gym <family> eff se acc; READ gym_all eff se; READ bind queries se.
// usage: b4_mix --raise S [--n 32] [--gym 16] [--fams a,b] [--vary 1] [--way 3] [--curf 0.3] [--life 3000] [--share 4] [--prob 50]
//               [--seed 1] [--skill 1|0|mem=0|SETTINGS] [--set "fastF=0,slowK=0,lr=0.003"] [--save mind.b4]
//        b4_mix --read 1 [--load mind.b4] [--live "frz=1,lr=0.0003,fastF=3"] [--lives 64] [--fams a,b] [--way 3] [--life 3000] [--seed 9]
#include "brain4.h"
#include "brain4_skill.h"
#include "gym.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#define MAXW 16
#define MAXF 32
static int P = 5, WAY = 3, PROB = 50;
// The memory defaults, ON (user, 2026-11-19): a skill library beside every gym life (brain4_skill.h) that grows by need (need=1, kinds=64) and
// sleeps by pressure (slpN=256, slp=20, imitating its sure skills into the mind at the end of a stretch), and in a raising is kept across
// stretches and domains (nothing reset). --skill 0: none (the same bits as before there was one); --skill mem=0: the old fixed library; --skill SETTINGS.
// The binding life answers by a choice the library does not drive, so only gym lives use it. Twins and the mixed raising take the same default.
static const char *SKILL = "1";
static B4S *skill_make(uint32_t seed) { if (!SKILL || (SKILL[0] == '0' && !SKILL[1])) return NULL; B4SSet s = b4s_set_default(); s.skip = 1u << GO_RP | 1u << GO_RN; if (!(SKILL[0] == '1' && !SKILL[1]) && !b4s_set_parse(&s, SKILL)) { fprintf(stderr, "--skill: a setting is not known\n"); exit(2); } return b4s_new(GYM_NOBS + P + WAY, s, rng_mix(seed, 0x5C1u)); }
#define NS (GYM_NOBS + P + WAY)
#define NA (GYM_NACT + WAY)
typedef struct { int lab[MAXW], ord[MAXW], tr, prevLab, prevOk; } Bind;
typedef struct { B4 *b; Rng r; int dom; Gym g; int gOn; float rew; Bind bd; float *x; double qOk, qN; B4S *sk; int fin; } Life;

// the binding life's next thought: senses into x, the reward for the last trial returned
static float bind_sense(Bind *d, Rng *r, int W, float *x, int *item, int *study) {
  const int pt = d->tr % PROB;
  if (pt == 0) { for (int j = 0; j < W; j++) d->lab[j] = d->ord[j] = j;
    for (int j = W - 1; j > 0; j--) { const int q = rng_int(r, j + 1), u = d->lab[j]; d->lab[j] = d->lab[q]; d->lab[q] = u; }
    for (int j = W - 1; j > 0; j--) { const int q = rng_int(r, j + 1), u = d->ord[j]; d->ord[j] = d->ord[q]; d->ord[q] = u; } }
  *study = pt < W; *item = *study ? d->ord[pt] : rng_int(r, W);
  memset(x, 0, sizeof(float) * (size_t)NS); x[GO_BIAS] = 1; x[GYM_NOBS + *item] = 1;
  if (d->prevLab >= 0) { x[GYM_NOBS + P + d->prevLab] = 1; x[d->prevOk ? GO_RP : GO_RN] = 1; }
  return d->prevLab >= 0 && d->prevOk ? 1.f : 0.f;
}
static int bind_answer(Bind *d, const float *out, int item) {
  int pick = 0; for (int j = 1; j < WAY; j++) if (out[GYM_NACT + j] > out[GYM_NACT + pick]) pick = j;
  const int hit = pick == d->lab[item]; d->prevLab = d->lab[item]; d->prevOk = hit; d->tr++; return hit;
}
static void life_think(Life *l, int W) {
  if (l->dom == 0) { memset(l->x, 0, sizeof(float) * (size_t)NS); memcpy(l->x, l->g.obs, sizeof(float) * GYM_NOBS);
    float act[GYM_NACT]; const float *o = l->sk ? b4s_step(l->sk, l->b, l->x, l->rew, l->fin) : b4_step(l->b, l->x, l->rew, 0); if (!o) o = l->b->k.out; /* (a stretch's last thought ends the episode: b4_step gives none then) */ for (int q = 0; q < GYM_NACT; q++) act[q] = o[q]; l->rew = gym_step(&l->g, act); }
  else { int item, study; const float rw = bind_sense(&l->bd, &l->r, W, l->x, &item, &study); const int hit = bind_answer(&l->bd, b4_step(l->b, l->x, rw, 0), item);
    if (!study) { l->qOk += hit; l->qN += 1; } }
}
// b4_blend's own sums with the places shared out among threads (b4_omni.c blend_par; plain minds on the CPU): the same bits
static void blend_par(B4 **list, int n) {
  const B4K *k0 = &list[0]->k; if (n < 2) return; if (k0->s.rec > 0 && k0->E > 1) { b4_blend(list, n); return; }
  const int cnt = k0->oFmu; const long off[3] = {k0->th - list[0]->blk, k0->am - list[0]->blk, k0->av - list[0]->blk};
  for (int q = 0; q < 3; q++) {
    #pragma omp parallel for schedule(static)
    for (int j = 0; j < cnt; j++) { float s = 0; for (int i = 0; i < n; i++) s += list[i]->blk[off[q] + j]; s = s / (float)n; for (int i = 0; i < n; i++) list[i]->blk[off[q] + j] = s; }
  }
}
static int fams_parse(const char *s, int *fams) { int n = 0; char buf[1024]; snprintf(buf, sizeof buf, "%s", s);
  for (char *t = strtok(buf, ","); t && n < MAXF; t = strtok(NULL, ",")) { const int f = gym_fam(t); if (f < 0) { fprintf(stderr, "no family %s\n", t); exit(2); } fams[n++] = f; } return n; }

static int do_raise(int S, int N, int NG, const int *fams, int nF, int LIFE, int SHARE, float curf, uint32_t seed, const char *set, const char *save) {
  Life *L = calloc((size_t)N, sizeof *L); B4 **list = malloc(sizeof(B4 *) * (size_t)N); int W = curf > 0 ? 2 : WAY;
  for (int i = 0; i < N; i++) { Life *l = &L[i]; l->r.s = rng_mix(seed, 77u + (uint32_t)i); l->x = malloc(sizeof(float) * (size_t)NS); l->b = b4_create(NS, NA, set, rng_mix(seed, 5000u + (uint32_t)i)); list[i] = l->b; l->sk = skill_make(rng_mix(seed, 6000u + (uint32_t)i)); }
  blend_par(list, N);
  printf("raise stretches %d lives %d gym %d life %d share %d prob %d way %d senses %d acts %d seed %u set %s floats %d\n", S, N, NG, LIFE, SHARE, PROB, WAY, NS, NA, seed, set ? set : "-", L[0].b->nF); fflush(stdout);
  for (int s = 0; s < S; s++) {
    for (int i = 0; i < N; i++) { Life *l = &L[i]; l->dom = NG >= N ? 0 : NG <= 0 ? 1 : (i + s) % N < NG ? 0 : 1; b4_fast_clear(l->b); l->qOk = l->qN = 0;
      if (l->dom == 0) { gym_init(&l->g, fams[rng_int(&l->r, nF)], rng_mix(seed, 900000u + (uint32_t)(s * N + i))); l->gOn = 1; l->rew = 0; } else { l->bd.tr = 0; l->bd.prevLab = -1; } }
    for (int t = 0; t < LIFE; t++) {
      #pragma omp parallel for schedule(static)
      for (int i = 0; i < N; i++) { L[i].fin = t == LIFE - 1; life_think(&L[i], W); }
      if (t % SHARE == SHARE - 1) blend_par(list, N);
    }
    double eff = 0, acc = 0, qOk = 0, qN = 0; int nG = 0;
    for (int i = 0; i < N; i++) { Life *l = &L[i]; if (l->dom == 0) { GymRes r; gym_result(&l->g, &r); eff += r.eff; acc += r.accLast; nG++; gym_free(&l->g); l->gOn = 0; } else { qOk += l->qOk; qN += l->qN; } }
    const double q = qN > 0 ? qOk / qN : 0; if (s == S - 1 || s % 8 == 0) { long sl = 0, kd = 0; for (int i = 0; i < N; i++) if (L[i].sk) { sl += b4s_count(L[i].sk, 24); kd += b4s_count(L[i].sk, 12); } if (L[0].sk) printf("SKILL %d sleeps %ld kinds %ld\n", s, sl, kd); }
    printf("RAISE %d gym_lives %d eff %.4f acc %.4f bind_queries %.4f ways %d\n", s, nG, nG ? eff / nG : 0, nG ? acc / nG : 0, q, W); fflush(stdout);
    if (curf > 0 && W < WAY && qN > 0 && q >= 1.0 / W + curf * (1 - 1.0 / W)) W++;
    if (!b4_finite(L[0].b)) { fprintf(stderr, "stretch %d: not finite\n", s); return 1; }
  }
  if (save && !b4_save_path(L[0].b, save)) { fprintf(stderr, "cannot save %s\n", save); return 1; }
  return 0;
}
static B4 *rd_mind(const char *load, const char *set, const char *live, uint32_t seed) {
  B4 *b = load ? b4_load_path(load) : b4_create(NS, NA, set, seed); if (!b || b4_obs_dim(b) != NS || b4_act_dim(b) != NA) { fprintf(stderr, "not a mind of %d senses and %d acts\n", NS, NA); exit(2); }
  if (!b4_retune(b, live)) { fprintf(stderr, "settings not read: %s\n", live); exit(2); } b4_fast_clear(b); return b;
}
static int do_read(int lives, const int *fams, int nF, int LIFE, uint32_t seed, const char *set, const char *load, const char *live) {
  const int nJ = (nF + 1) * lives; double *val = calloc((size_t)nJ, sizeof(double)), *acc = calloc((size_t)nJ, sizeof(double));
  #pragma omp parallel
  { B4 *master = rd_mind(load, set, live, rng_mix(seed, 9u)), *b = rd_mind(load, set, live, rng_mix(seed, 9u)); Life l; memset(&l, 0, sizeof l); l.b = b; l.x = malloc(sizeof(float) * (size_t)NS);
    #pragma omp for schedule(dynamic)
    for (int j = 0; j < nJ; j++) { const int f = j / lives, i = j % lives; b4_copy(b, master); b4_fast_clear(b); b->rng.s = rng_mix(seed, 70000u + (uint32_t)j); l.r.s = rng_mix(seed, 31u + (uint32_t)j); l.qOk = l.qN = 0;
      if (f < nF) { l.dom = 0; gym_init(&l.g, fams[f], rng_mix(seed, 100u + (uint32_t)i)); l.rew = 0; } else { l.dom = 1; l.bd.tr = 0; l.bd.prevLab = -1; }
      l.sk = l.dom == 0 ? skill_make(rng_mix(seed, 8000u + (uint32_t)j)) : NULL; /* (a read life: a new library, as a newborn has one) */
      for (int t = 0; t < LIFE; t++) { l.fin = 0; life_think(&l, WAY); } if (l.sk) { b4s_free(l.sk); l.sk = NULL; }
      if (f < nF) { GymRes r; gym_result(&l.g, &r); val[j] = r.eff; acc[j] = r.accLast; gym_free(&l.g); } else val[j] = l.qN > 0 ? l.qOk / l.qN : 0; }
    b4_free(b); b4_free(master); free(l.x); }
  double all = 0, all2 = 0;
  for (int f = 0; f <= nF; f++) { double s = 0, s2 = 0, a = 0; for (int i = 0; i < lives; i++) { const double v = val[f * lives + i]; s += v; s2 += v * v; a += acc[f * lives + i]; }
    const double m = s / lives, se = sqrt(fmax(0, s2 / lives - m * m) / lives);
    if (f < nF) { printf("READ gym %s eff %.4f se %.4f acc %.4f\n", GYM_FAMS[fams[f]].name, m, se, a / lives); all += s; all2 += s2; }
    else { if (nF) { const int n = nF * lives; const double am = all / n; printf("READ gym_all eff %.4f se %.4f lives %d\n", am, sqrt(fmax(0, all2 / n - am * am) / n), n); } printf("READ bind queries %.4f se %.4f lives %d chance %.4f\n", m, se, lives, 1.0 / WAY); } }
  return 0;
}
int main(int argc, char **argv) {
  int raise = 0, read = 0, N = 32, NG = 16, LIFE = 3000, SHARE = 4, lives = 64, fams[MAXF], nF, vary = 1; float curf = 0.3f; uint32_t seed = 1;
  const char *set = "fastF=0,slowK=0,lr=0.003", *save = NULL, *load = NULL, *live = "frz=1,lr=0.0003,fastF=3", *famS = "bandit,delay,cuereward,match";
  for (int i = 1; i + 1 < argc; i += 2) { const char *a = argv[i], *v = argv[i + 1];
    if (!strcmp(a, "--raise")) raise = atoi(v); else if (!strcmp(a, "--read")) read = atoi(v); else if (!strcmp(a, "--n")) N = atoi(v); else if (!strcmp(a, "--gym")) NG = atoi(v);
    else if (!strcmp(a, "--fams")) famS = v; else if (!strcmp(a, "--vary")) vary = atoi(v); else if (!strcmp(a, "--way")) WAY = atoi(v); else if (!strcmp(a, "--places")) P = atoi(v);
    else if (!strcmp(a, "--curf")) curf = (float)atof(v); else if (!strcmp(a, "--life")) LIFE = atoi(v); else if (!strcmp(a, "--share")) SHARE = atoi(v); else if (!strcmp(a, "--prob")) PROB = atoi(v);
    else if (!strcmp(a, "--seed")) seed = (uint32_t)atol(v); else if (!strcmp(a, "--set")) set = v; else if (!strcmp(a, "--save")) save = v; else if (!strcmp(a, "--load")) load = v;
    else if (!strcmp(a, "--live")) live = v; else if (!strcmp(a, "--skill")) SKILL = v; else if (!strcmp(a, "--lives")) lives = atoi(v); else { fprintf(stderr, "unknown %s\n", a); return 2; } }
  if (WAY < 2 || WAY > MAXW || WAY > P || PROB <= WAY || (!raise && !read)) { fprintf(stderr, "usage: b4_mix --raise S | --read 1 (see the file's head); --way 2..%d within --places, --prob over --way\n", MAXW); return 2; }
  nF = fams_parse(famS, fams); if (raise && NG > 0 && nF < 1) return 2;
  if (raise) { GYM_VARY = vary; return do_raise(raise, N, NG, fams, nF, LIFE, SHARE, curf, seed, set, save); }
  GYM_VARY = 0; return do_read(lives, fams, nF, LIFE, seed, set, load, live);
}
