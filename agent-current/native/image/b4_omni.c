// Brain v4 on images (native/findings/brain_v4_image.md): Omniglot characters as a life. libbrain4 alone; nothing of the game or the gym.
// A life: WAY characters it has never met, each given one of WAY label places by chance. One thought a trial: it is shown one image
// of one of them and answers with the largest of its WAY outputs. With the next thought (the next trial's image) come the last
// trial's right label (one place of WAY at 1) and what it felt: 1 for right (RP), nothing for wrong (RN is 1). Nothing else is given.
// Senses: [0] 1; [1 .. P] the image, SIDE x SIDE grey levels 0..1 (the 28 x 28 file, or its 2 x 2 means at SIDE 14); [P+1 .. P+WAY]
// the last trial's label; [P+WAY+1] RP; [P+WAY+2] RN. No features come from anywhere but the brain's own weights.
// The first POOL examples of a character (of its 20) are shown by chance for TRIALS trials; then each of the others is shown once
// (the same feedback after each): examples it has never seen, of characters it has learned in this life.
// --ctl 1: the image places are blank (labels and feelings as always): it must stay at chance (nothing leaks). --ctl 2: the label
// and the feeling are those of a character drawn by chance, not of the one shown: it must stay at chance (it learns from the feedback).
// --raise S (the raising; s.6 of the findings): --n lives are one learner (b4_blend every --share thoughts), S stretches of --life
// thoughts. A stretch: each life's fast links are emptied, and it meets one problem after another, each --prob trials long: WAY new
// characters with new label places, any of their 20 drawings by chance. Nothing is reset between problems (as in the gym): the
// feedback for a problem's last trial comes with the next one's first image. Characters come only from alphabets --alo .. --ahi.
// --fewshot K (the read; s.5): each life loads the mind (--load, lived as b4_load_pretrained does: frz=1,lr=0.0003,fastF=3, or
// --live "..."; without --load a newborn of --set with those living settings), studies WAY x K trials (each character K times,
// shuffled, answered and fed back), then is asked one new drawing of each character: each query is answered by a copy of the mind
// as it stood after study, exploration 0, nothing fed back. Beside it, on the same lives: the nearest study drawing by raw pixels.
// --qsame 1: the queries are study drawings again (the nearest drawing must then be right every time: the read's own check).
// usage: b4_omni FILE.bin [--way 5] [--side 14] [--trials 2000] [--pool 15] [--lives 4] [--seed 1] [--set "H=64,..."] [--ctl 0] [--within 0] [--load mind.b4] [--explore 0.25]
#include "brain4.h"
#include "brain4_skill.h"
#include <unistd.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#else
static int omp_get_thread_num(void) { return 0; }
#endif
typedef struct { int nA, nC, per, side; int *alph; unsigned char *px; } Omni;
static int omni_load(Omni *o, const char *path) {
  FILE *f = fopen(path, "rb"); if (!f) return 0; char m[4]; int h[4];
  if (fread(m, 1, 4, f) != 4 || memcmp(m, "OMG1", 4) || fread(h, 4, 4, f) != 4) { fclose(f); return 0; }
  o->nA = h[0]; o->nC = h[1]; o->per = h[2]; o->side = h[3]; const size_t n = (size_t)o->nC * (size_t)o->per * (size_t)(o->side * o->side);
  o->alph = malloc(sizeof(int) * (size_t)o->nC); o->px = malloc(n);
  const int ok = fread(o->alph, 4, (size_t)o->nC, f) == (size_t)o->nC && fread(o->px, 1, n, f) == n; fclose(f); return ok;
}
// one image into senses: side 28 as it is, 14 the 2 x 2 means, 7 the 4 x 4 means
static void omni_show(const Omni *o, int ch, int ex, int side, float *x) {
  const unsigned char *p = o->px + ((size_t)ch * (size_t)o->per + (size_t)ex) * (size_t)(o->side * o->side); const int k = o->side / side;
  for (int y = 0; y < side; y++) for (int xx = 0; xx < side; xx++) { int s = 0; for (int a = 0; a < k; a++) for (int b = 0; b < k; b++) s += p[(y * k + a) * o->side + xx * k + b]; x[y * side + xx] = (float)s / (255.f * (float)(k * k)); }
}

static int DIAG_FIXED = 0, DIAG_ONEHOT = 0;
static float CURF = 0; static int CURMAX = 0; // --curf F: the bar as a share of the way from chance to all right (queries >= 1/W + F x (1 - 1/W)), in place of --cur's one number; --curmax M: one more character after M stretches at a number whatever the queries (0: never)
static float CUR = 0; static int CURANY = 0; // --cur X (with --study): a curriculum: problems begin with 2 characters on the first 2 label places (--onehot 2: the first 2 image places) and take one more each time a stretch's queries are X or more right, up to WAY. --curany 1: any W of the WAY places and any W of the WAY label places (harder: one-3's probe)
static int DRAWCUR = 0; // --drawcur 1 (with a curriculum): problems begin with 1 drawing a character (the query is the image studied); once all WAY characters are in, each bar passed doubles the drawings, up to all 20
static int DRAW = 0; // --draw D (the raising and the read): within a problem a character is shown in only D of its drawings (0: any of its 20; 1: the query is the very image studied)
static int STUDY = 0, WITH = 0; // --study K: a problem begins with WAY x K study trials, each character K times in shuffled order; the trials after are queries. --with 1 (the usual few-shot form): at a study trial the right label is among the senses WITH the image, at a query no label is shown at all; what it felt still comes a thought late
typedef struct { int ch[64], lab[64], seen[64]; } Prob;
// a problem: WAY different characters from alphabets alo..ahi (within: of one alphabet), each with its label place
static void prob_draw(Prob *p, const Omni *o, Rng *r, int way, int alo, int ahi, int within) {
  for (;;) { const int a = alo + rng_int(r, ahi - alo + 1); int n = 0;
    for (int tries = 0; n < way && tries < 200000; tries++) { const int c = rng_int(r, o->nC); if (o->alph[c] < alo || o->alph[c] > ahi || (within && o->alph[c] != a)) continue; int dup = 0; for (int j = 0; j < n; j++) dup |= p->ch[j] == c; if (!dup) p->ch[n++] = c; }
    if (n == way) break; }
  for (int j = 0; j < way; j++) { p->lab[j] = j; p->seen[j] = 0; }
  for (int j = way - 1; j > 0; j--) { const int q = rng_int(r, j + 1), t = p->lab[j]; p->lab[j] = p->lab[q]; p->lab[q] = t; }
}
// --mem def | "settings" (the raising and the read; s.6f): libbrain4's skill library (brain4_skill.h; its defaults, the user's standing
// choice: kinds that grow by need, need=1) beside each life as its memory within a problem. Its key is what the mind's eye gives for the
// image (b4_eye; a mind without an eye: the image's pixels), never the label or the feeling; its act is the label place answered. What it
// says to do is driven into the mind's own act, as b4s_step does. --memreset 1 (the usual): the library begins empty at each problem
// (new characters and new label places: what it held is of another problem); 0: it is kept for the whole stretch.
// With shw=N in the settings (brain4_shown.h; s.6g) the library also keeps what was SHOWN: the label that comes a thought late is told to it as
// the right act for the image of the thought before (b4s_shown), and is read by likeness at every image after. --memsave F: the raising writes
// life 0's library there at its end (for the weights its failures gave the senses); --memload F: the read's libraries begin from that file.
// --eyeteach R (the raising only; with shw and a mind with an eye; s.6h): the eye is taught by the memory's own comparisons (b4_eye_shown: at each
// showing, the image nearer the entry with the label shown and farther from the entry that misled it, or from the nearest of another label), with
// step R; every entry's key is made again after each step. --eyefail 1: only at showings where the recall had been wrong.
// --newborn FILE: writes the newborn mind the read would make (--set, --seed) and stops, so a raising can begin from the read's own newborn (--load).
static const char *MEM = NULL, *MEMSAVE = NULL, *MEMLOAD = NULL; static int MEMRESET = 1; static float EYETEACH = 0; static int EYEFAIL = 0, RAISING = 0; static long nTaught = 0;
static int pick_of(const float *act, int way);
static B4S *mem_new(const B4 *b, int P, uint32_t seed) { if (MEMLOAD) { B4S *m = b4s_load(MEMLOAD); if (!m || m->nx != (b4_eye_dim(b) > 0 ? b4_eye_dim(b) : P)) { fprintf(stderr, "--memload: %s is not a library for this key\n", MEMLOAD); exit(2); } b4s_forget(m); m->r.s = seed * 2654435761u + 77u; return m; } B4S *m = b4s_create(b4_eye_dim(b) > 0 ? b4_eye_dim(b) : P, !strcmp(MEM, "def") ? NULL : MEM, seed); if (!m) { fprintf(stderr, "--mem: settings not read: %s\n", MEM); exit(2); } if (RAISING && EYETEACH > 0 && m->shw && b4_eye_dim(b) > 0) b4w_raw(m->shw, b4_obs_dim(b)); return m; }
static const float *mem_step(B4S *m, B4 *b, const float *x, int way, float reward, float *key, int learn, int shown) { if (shown >= 0) { b4s_shown(m, NULL, shown, 1.f); if (RAISING && EYETEACH > 0 && m->shw && m->shw->nr && b4_eye_shown(b, m->shw, EYETEACH, EYEFAIL)) {
    #pragma omp atomic
    nTaught++; } } // shown: the label that came with this thought, the right act for the image before (-1: none)
  // learn 0: a query (the library is asked and told nothing after)
  const float *kk = x + 1; if (b4_eye_dim(b) > 0) { b4_eye(b, x, key); kk = key; }
  b4s_state(m, b->k.h, b->k.s.H); /* (key) the mind's working state, for the memory-trained key */ const int tok = b4s_pick(m, kk, reward); if (RAISING && EYETEACH > 0 && m->shw && m->shw->nr) b4w_see(m->shw, x); double val[32] = {0}; uint32_t mask = 0; if (tok >= 0 && tok < way && way <= 32) { for (int j = 0; j < way; j++) val[j] = j == tok ? 0.9 : -0.9; mask = way == 32 ? 0xffffffffu : (1u << way) - 1u; }
  b4_feed(b, x, (double)reward, 0, 0, (double)b->explore, &b->rng, mask, mask ? val : NULL); b4_run(b); if (learn) b4s_took(m, pick_of(b->k.out, way)); return b->k.out; }
static int pick_of(const float *act, int way) { int pick = 0; for (int j = 1; j < way; j++) if (act[j] > act[pick]) pick = j; return pick; }
static void senses(const Omni *o, float *x, int ni, int P, int way, int side, int ch, int ex, int lab, int felt) { // lab: the label place that is 1 (-1: none); felt: 1 right, 0 wrong, -1 nothing yet
  memset(x, 0, sizeof(float) * (size_t)ni); x[0] = 1; if (DIAG_ONEHOT) x[1 + ch % P] = 1; /* (--onehot 1, a diagnosis: no image; the place of the character's own number is 1) */ else omni_show(o, ch, ex, side, x + 1); if (lab >= 0) x[1 + P + lab] = 1; if (felt >= 0) x[1 + P + way + (felt ? 0 : 1)] = 1;
}
// b4_blend's own sums (brain4.c: every slow weight and the step's two moments, each set to its mean over the lives, added in the
// lives' order), with the places shared out among threads: the same bits, since each place is one thread's. For plain minds on the CPU.
static void blend_par(B4 **list, int n) {
  const B4K *k0 = &list[0]->k; if (n < 2) return; if (k0->s.rec > 0 && k0->E > 1) { b4_blend(list, n); return; }
  const int cnt = k0->oFmu; const long off[3] = {k0->th - list[0]->blk, k0->am - list[0]->blk, k0->av - list[0]->blk};
  for (int q = 0; q < 3; q++) {
    #pragma omp parallel for schedule(static)
    for (int j = 0; j < cnt; j++) { float s = 0; for (int i = 0; i < n; i++) s += list[i]->blk[off[q] + j]; s = s / (float)n; for (int i = 0; i < n; i++) list[i]->blk[off[q] + j] = s; }
  }
}
// --eyelive E (the raising; s.6h): every E thoughts and at each stretch's end, what life 0's eye gives for 16 fixed drawings of the raising
// alphabets: the share of its second layer's numbers above 0, of its pooled first layer's, the features with any life in them, and the
// sizes of its weights (mean bias of each layer, the root mean square of each layer's filters and of its links to the core).
static int EYELIVE = 0, BORNONE = 0;
static void eye_live(const Omni *o, B4 *b, int side, int alo, int ahi, int s, int t) { const int nf = b4_eye_dim(b); if (nf <= 0) return; const B4K *k = &b->k; const int P = side * side; float *x = calloc((size_t)(P + 16), sizeof(float)), *f = malloc(sizeof(float) * (size_t)nf); char *any = calloc((size_t)nf, 1);
  long up = 0, up1 = 0, n = 0; Rng r = {12345u};
  for (int j = 0; j < 16; ) { const int c = rng_int(&r, o->nC); if (o->alph[c] < alo || o->alph[c] > ahi) continue; omni_show(o, c, rng_int(&r, o->per), side, x + 1); b4_eye(b, x + 1 - k->s.eyeAt, f); for (int i = 0; i < nf; i++) if (f[i] > 0) { up++; any[i] = 1; } for (int i = 0; i < k->eN1; i++) up1 += k->eNowP[i] > 0; n++; j++; }
  int alive = 0; for (int i = 0; i < nf; i++) alive += any[i]; double b1 = 0, b2 = 0, e1 = 0, e2 = 0, we = 0; const float *th = k->th; const int nWe = nf * 3 * k->s.H;
  for (int i = 0; i < k->eC1; i++) b1 += th[k->oEb1 + i]; for (int i = 0; i < k->eC2; i++) b2 += th[k->oEb2 + i]; for (int i = 0; i < k->eC1 * 9; i++) e1 += th[k->oE1 + i] * th[k->oE1 + i]; for (int i = 0; i < k->eC2 * 9 * k->eC1; i++) e2 += th[k->oE2 + i] * th[k->oE2 + i]; for (int i = 0; i < nWe; i++) we += th[k->oWe + i] * th[k->oWe + i];
  { double m2 = 0; int ng = 0; const int n2 = k->eC2 * 9 * k->eC1; for (int i = 0; i < n2; i++) { m2 += th[k->oE2 + i]; ng += th[k->oE2 + i] < 0; } double pm = 0; for (int i = 0; i < k->eN1; i++) pm += k->eNowP[i]; printf("EYE2 mean2 %.4f neg2 %.3f pooled_mean %.4f gnorm %.3f b2:", m2 / n2, (double)ng / n2, pm / k->eN1, (double)k->out[B4O_GNORM]); for (int i = 0; i < k->eC2; i++) printf(" %.4f", th[k->oEb2 + i]); printf("\n"); }
  printf("EYE %d %d live %.3f live1 %.3f features_alive %d of %d  bias1 %.4f bias2 %.4f  rms1 %.4f rms2 %.4f links %.5f\n", s, t, (double)up / ((double)n * nf), (double)up1 / ((double)n * k->eN1), alive, nf, b1 / k->eC1, b2 / k->eC2, sqrt(e1 / (k->eC1 * 9)), sqrt(e2 / (k->eC2 * 9 * k->eC1)), sqrt(we / nWe)); fflush(stdout); free(x); free(f); free(any); }
#define RK 10
typedef struct { B4 *b; Rng r; Prob p; int prevLab, prevOk, tr, ord[64], base[64]; float *x, *key; B4S *m; } RLife;
static int do_raise(const Omni *o, int S, int N, int LIFE, int SHARE, int PROB, int way, int side, int alo, int ahi, uint32_t seed, const char *set, const char *load, const char *save, float explore) {
  const int P = side * side, ni = 1 + P + way + 2, nStMax = STUDY * way; if (nStMax > 64 || nStMax > PROB) { fprintf(stderr, "--study: WAY x K must be within 64 and --prob\n"); return 2; } RLife *L = calloc((size_t)N, sizeof *L); B4 **list = malloc(sizeof(B4 *) * (size_t)N);
  // a raising that was cut (a spot machine taken) goes on from where it last saved: NAME.part is the mind, NAME.part.at the stretches done.
  // The lives' own states and windows begin again there (only life 0's mind is kept), so it is not bit-equal to an uncut raising.
  const int cur = (CUR > 0 || CURF > 0) && STUDY; int s0 = 0, W = cur ? 2 : way, held = 0, D = cur && DRAWCUR ? 1 : DRAW > 0 ? DRAW : o->per; char part[1200] = "", at[1300] = ""; if (save) { snprintf(part, sizeof part, "%s.part", save); snprintf(at, sizeof at, "%s.at", part); FILE *f = fopen(at, "r"); if (f) { int w0 = 0, h0 = 0, d0 = 0; if (fscanf(f, "%d %d %d %d", &s0, &w0, &h0, &d0) != 4 || s0 < 1 || s0 >= S || w0 < 2 || w0 > way || d0 < 1) s0 = 0; else if (cur) { W = w0; held = h0; if (DRAWCUR) D = d0; } fclose(f); } if (s0) { B4 *t = b4_load_path(part); if (!t) s0 = 0; else { b4_free(t); load = part; } } }
  for (int i = 0; i < N; i++) { RLife *l = &L[i]; l->r.s = rng_mix(seed, 77u + (uint32_t)i + 1000003u * (uint32_t)s0); l->x = malloc(sizeof(float) * (size_t)ni);
    if (load) { l->b = b4_load_path(load); if (!l->b || b4_obs_dim(l->b) != ni || b4_act_dim(l->b) != way) { fprintf(stderr, "%s is not a mind of %d senses and %d outputs\n", load, ni, way); return 2; } if (set) b4_retune(l->b, set); l->b->rng.s = rng_mix(seed, 5000u + (uint32_t)i + 1000003u * (uint32_t)s0); }
    else l->b = b4_create(ni, way, set, rng_mix(seed, 5000u + (uint32_t)i));
    b4_set_explore(l->b, explore); list[i] = l->b; l->prevLab = -1; if (MEM) { l->m = mem_new(l->b, P, rng_mix(seed, 9000u + (uint32_t)i)); l->key = malloc(sizeof(float) * (size_t)(b4_eye_dim(l->b) + 1)); } }
  if (BORNONE && !load) for (int i = 1; i < N; i++) b4_copy(L[i].b, L[0].b); // (--bornone 1; s.6h) every life is life 0's newborn: the mean of N newborns has weights sqrt(N) times smaller than any newborn's, and the step is not smaller with them
  blend_par(list, N); // one learner from the start
  printf("raise stretches %d lives %d life %d share %d prob %d study %d with %d way %d side %d senses %d alphabets %d-%d seed %u set %s floats %d\n", S, N, LIFE, SHARE, PROB, STUDY, WITH, way, side, ni, alo, ahi, seed, set ? set : "-", L[0].b->nF); fflush(stdout);
  if (s0) { printf("RESUMED at stretch %d from %s\n", s0, part); fflush(stdout); }
  for (int s = s0; s < S; s++) { double ok = 0, qOk = 0, qN = 0, kOk[RK + 1] = {0}, kN[RK + 1] = {0};
    const int nSt = STUDY * W;
    for (int i = 0; i < N; i++) { b4_fast_clear(L[i].b); L[i].tr = 0; }
    for (int t = 0; t < LIFE; t++) {
      #pragma omp parallel for schedule(static) reduction(+:ok, qOk, qN) reduction(+:kOk[:RK + 1]) reduction(+:kN[:RK + 1])
      for (int i = 0; i < N; i++) { RLife *l = &L[i]; if (l->tr % PROB == 0 && !(DIAG_FIXED && l->tr > 0)) { if (l->m && MEMRESET) b4s_forget(l->m); if (DIAG_FIXED) { Rng one = {rng_mix(seed, 123u)}; prob_draw(&l->p, o, &one, way, alo, ahi, 0); } /* (--fixed 1, a diagnosis: one problem, the same for every life, for the whole raising) */ else prob_draw(&l->p, o, &l->r, way, alo, ahi, 0); if (DIAG_ONEHOT == 2) for (int j = 0; j < way; j++) l->p.ch[j] = j; /* (--onehot 2: the same WAY places in every problem; only the labels are new) */
          if (W < way && CURANY) for (int j = way - 1; j > 0; j--) { const int q = rng_int(&l->r, j + 1), u = l->p.ch[j]; l->p.ch[j] = l->p.ch[q]; l->p.ch[q] = u; } /* (the first W are used, so any W of them) */
          if (W < way && !CURANY) { for (int j = 0; j < W; j++) l->p.lab[j] = j; for (int j = W - 1; j > 0; j--) { const int q = rng_int(&l->r, j + 1), u = l->p.lab[j]; l->p.lab[j] = l->p.lab[q]; l->p.lab[q] = u; } } /* (the first W label places, in an order of chance) */
          if (D < o->per) for (int j = 0; j < way; j++) l->base[j] = rng_int(&l->r, o->per);
          if (STUDY) { for (int j = 0; j < nSt; j++) l->ord[j] = j % W; for (int j = nSt - 1; j > 0; j--) { const int q = rng_int(&l->r, j + 1), u = l->ord[j]; l->ord[j] = l->ord[q]; l->ord[q] = u; } } }
        const int pt = l->tr % PROB, study = pt < nSt, c = study ? l->ord[pt] : rng_int(&l->r, W), ex = D < o->per ? (l->base[c] + rng_int(&l->r, D)) % o->per : rng_int(&l->r, o->per);
        senses(o, l->x, ni, P, way, side, l->p.ch[c], ex, WITH ? (study ? l->p.lab[c] : -1) : l->prevLab, l->prevLab >= 0 ? l->prevOk : -1);
        const float rw = l->prevLab >= 0 && l->prevOk ? 1.f : 0.f; const int pick = pick_of(l->m ? mem_step(l->m, l->b, l->x, way, rw, l->key, 1, WITH ? -1 : l->prevLab) : b4_step(l->b, l->x, rw, 0), way), hit = pick == l->p.lab[c]; l->prevLab = l->p.lab[c]; l->prevOk = hit; l->tr++;
        ok += hit; if (!study) { qOk += hit; qN += 1; } const int k = ++l->p.seen[c]; if (k <= RK) { kOk[k] += hit; kN[k] += 1; } }
      if (t % SHARE == SHARE - 1) blend_par(list, N);
      if (EYELIVE > 0 && (t % EYELIVE == EYELIVE - 1 || t == LIFE - 1 || (s == s0 && t == 0))) eye_live(o, L[0].b, side, alo, ahi, s, t + 1);
    }
    printf("RAISE %d right %.4f at_showing", s, ok / ((double)N * LIFE)); for (int k = 1; k <= RK; k++) printf(" %.3f", kN[k] > 0 ? kOk[k] / kN[k] : 0); if (STUDY) printf(" queries %.4f study %.4f", qN > 0 ? qOk / qN : 0, (ok - qOk) / ((double)N * LIFE - qN)); if (cur) { printf(" ways %d", W); held++; const double q = qN > 0 ? qOk / qN : 0, bar = CURF > 0 ? 1.0 / W + CURF * (1 - 1.0 / W) : CUR; if (DRAWCUR) printf(" draw %d", D); if ((W < way || (DRAWCUR && D < o->per)) && (q >= bar || (CURMAX > 0 && held >= CURMAX))) { if (W < way) W++; else D = 2 * D < o->per ? 2 * D : o->per; held = 0; } } printf("\n"); fflush(stdout);
    if (!b4_finite(L[0].b)) { fprintf(stderr, "stretch %d: not finite\n", s); return 1; }
    if (save && (s % 10 == 9 || s == S - 1)) { char tmp[1300]; snprintf(tmp, sizeof tmp, "%s.new", part); FILE *f; if (!b4_save_path(L[0].b, tmp) || rename(tmp, part) || !(f = fopen(at, "w"))) { fprintf(stderr, "cannot save %s\n", save); return 1; } fprintf(f, "%d %d %d %d\n", s + 1, W, held, D); fclose(f); if (s == S - 1 && (rename(part, save) || remove(at))) { fprintf(stderr, "cannot save %s\n", save); return 1; } } // (the mind so far is NAME.part; NAME is there only when every stretch is done)
  }
  if (MEM && L[0].m) { long c[5] = {0}; for (int i = 0; i < N; i++) for (int j = 0; j < 5; j++) c[j] += b4s_count(L[i].m, 40 + j); printf("SHOWN driven %ld written %ld failed %ld sharpened %ld doubted %ld eye_steps %ld\n", c[0], c[1], c[2], c[3], c[4], nTaught); if (MEMSAVE && !b4s_save(L[0].m, MEMSAVE)) { fprintf(stderr, "cannot save %s\n", MEMSAVE); return 1; } }
  return 0;
}
static B4 *fs_mind(const char *load, const char *set, const char *live, int ni, int way, uint32_t seed) {
  B4 *b = load ? b4_load_path(load) : b4_create(ni, way, set, seed); if (!b || b4_obs_dim(b) != ni || b4_act_dim(b) != way) { fprintf(stderr, "not a mind of %d senses and %d outputs\n", ni, way); exit(2); }
  if (!b4_retune(b, live)) { fprintf(stderr, "settings not read: %s\n", live); exit(2); } b4_fast_clear(b); return b;
}
static int do_fewshot(const Omni *o, int K, int lives, int way, int side, int alo, int ahi, int within, int qsame, uint32_t seed, const char *set, const char *load, const char *live, float explore) {
  const int P = side * side, ni = 1 + P + way + 2, nS = way * K; if (K < 1 || K >= o->per) { fprintf(stderr, "--fewshot 1..%d\n", o->per - 1); return 2; }
  double sum = 0, sum2 = 0, nsum = 0, nsum2 = 0, stud = 0;
  #pragma omp parallel reduction(+:sum, sum2, nsum, nsum2, stud)
  { B4 *master = fs_mind(load, set, live, ni, way, rng_mix(seed, 9u)), *b = fs_mind(load, set, live, ni, way, rng_mix(seed, 9u)), *q = fs_mind(load, set, live, ni, way, rng_mix(seed, 9u));
    float *x = malloc(sizeof(float) * (size_t)ni), *S = malloc(sizeof(float) * (size_t)(nS * P)), *qx = malloc(sizeof(float) * (size_t)P), *key = malloc(sizeof(float) * (size_t)(b4_eye_dim(master) + 1)); B4S *m = MEM ? mem_new(master, P, rng_mix(seed, 11u)) : NULL; char mp[256]; snprintf(mp, sizeof mp, "/dev/shm/b4omni_%d_%d.b4s", (int)getpid(), omp_get_thread_num()); int *sc = malloc(sizeof(int) * (size_t)nS), *se = malloc(sizeof(int) * (size_t)nS);
    #pragma omp for schedule(static)
    for (int L = 0; L < lives; L++) { Rng r = {rng_mix(seed, 31u + (uint32_t)L)}; Prob p; prob_draw(&p, o, &r, way, alo, ahi, within); if (DIAG_ONEHOT == 2) for (int j = 0; j < way; j++) p.ch[j] = j;
      int perm[64][32]; for (int c = 0; c < way; c++) { for (int j = 0; j < o->per; j++) perm[c][j] = j; for (int j = o->per - 1; j > 0; j--) { const int z = rng_int(&r, j + 1), t = perm[c][j]; perm[c][j] = perm[c][z]; perm[c][z] = t; } }
      for (int j = 0; j < nS; j++) { sc[j] = j % way; se[j] = perm[j % way][j / way]; } for (int j = nS - 1; j > 0; j--) { const int z = rng_int(&r, j + 1), t = sc[j], u = se[j]; sc[j] = sc[z]; se[j] = se[z]; sc[z] = t; se[z] = u; }
      b4_copy(b, master); b->rng.s = rng_mix(seed, 70000u + (uint32_t)L); b4_set_explore(b, explore); int prevLab = -1, prevOk = 0, sOk = 0; if (m) { if (MEMRESET) b4s_forget(m); /* (--memreset 0 in the read; s.6h) the memory is kept from one life's problem to the next within a thread: old problems' entries stay, with other characters on the same label places */ m->r.s = rng_mix(seed, 80000u + (uint32_t)L); }
      for (int j = 0; j < nS; j++) { senses(o, x, ni, P, way, side, p.ch[sc[j]], se[j], WITH ? p.lab[sc[j]] : prevLab, prevLab >= 0 ? prevOk : -1); memcpy(S + (size_t)j * P, x + 1, sizeof(float) * (size_t)P);
        const float rw = prevLab >= 0 && prevOk ? 1.f : 0.f; const int pick = pick_of(m ? mem_step(m, b, x, way, rw, key, 1, WITH ? -1 : prevLab) : b4_step(b, x, rw, 0), way); prevLab = p.lab[sc[j]]; prevOk = pick == prevLab; sOk += prevOk; }
      int ok = 0, nok = 0; if (m && !WITH) b4s_shown(m, NULL, prevLab, 1.f); /* the last study label comes with the first query */ if (m && !b4s_save(m, mp)) { fprintf(stderr, "cannot write %s\n", mp); exit(1); } // each query asks the library as it stood after study
      for (int c = 0; c < way; c++) { const int ex = qsame ? perm[c][0] : perm[c][K]; senses(o, x, ni, P, way, side, p.ch[c], ex, WITH ? -1 : prevLab, prevLab >= 0 ? prevOk : -1); memcpy(qx, x + 1, sizeof(float) * (size_t)P);
        b4_copy(q, b); q->rng.s = b->rng.s; b4_set_explore(q, 0); if (m) { B4S *mq = b4s_load(mp); if (!mq) { fprintf(stderr, "cannot read %s\n", mp); exit(1); } ok += pick_of(mem_step(mq, q, x, way, prevOk ? 1.f : 0.f, key, 0, -1), way) == p.lab[c]; b4s_free(mq); } else ok += pick_of(b4_step(q, x, prevOk ? 1.f : 0.f, 0), way) == p.lab[c];
        int best = 0; float bd = 1e30f; for (int j = 0; j < nS; j++) { float d = 0; const float *sj = S + (size_t)j * P; for (int z = 0; z < P; z++) { const float e = sj[z] - qx[z]; d += e * e; } if (d < bd) { bd = d; best = j; } } nok += sc[best] == c; }
      const double a = (double)ok / way, na = (double)nok / way; sum += a; sum2 += a * a; nsum += na; nsum2 += na * na; stud += (double)sOk / nS; }
    if (m) { b4s_free(m); remove(mp); } free(key); b4_free(master); b4_free(b); b4_free(q); free(x); free(S); free(qx); free(sc); free(se); }
  const double m = sum / lives, nm = nsum / lives, sd = lives > 1 ? sqrt((sum2 / lives - m * m > 0 ? sum2 / lives - m * m : 0) / (lives - 1)) : 0, nsd = lives > 1 ? sqrt((nsum2 / lives - nm * nm > 0 ? nsum2 / lives - nm * nm : 0) / (lives - 1)) : 0;
  printf("FEWSHOT way %d shot %d side %d lives %d alphabets %d-%d within %d qsame %d seed %u mind %s live %s : right %.4f se %.4f  pixel_nearest %.4f se %.4f  in_study %.4f  chance %.4f\n", way, K, side, lives, alo, ahi, within, qsame, seed, load ? load : "newborn", live, m, sd, nm, nsd, stud / lives, 1.0 / way);
  return 0;
}
#define NK 10
int main(int argc, char **argv) {
  if (argc < 2) { fprintf(stderr, "usage: b4_omni FILE.bin [--way N] [--side 14|28|7] [--trials M] [--pool 15] [--lives L] [--seed S] [--set ...] [--ctl 0|1|2] [--within 0|1] [--load mind.b4]\n"); return 2; }
  int way = 5, side = 14, trials = 2000, pool = 15, lives = 4, ctl = 0, within = 0; uint32_t seed = 1; const char *set = NULL, *load = NULL; float explore = 0.25f;
  int raise = 0, fewshot = 0, nL = 128, LIFE = 3000, SHARE = 4, PROB = 50, alo = 0, ahi = -1, qsame = 0; const char *save = NULL, *live = "frz=1,lr=0.0003,fastF=3", *newborn = NULL;
  for (int i = 2; i + 1 < argc; i += 2) { const char *a = argv[i], *v = argv[i + 1];
    if (!strcmp(a, "--way")) way = atoi(v); else if (!strcmp(a, "--side")) side = atoi(v); else if (!strcmp(a, "--trials")) trials = atoi(v); else if (!strcmp(a, "--pool")) pool = atoi(v);
    else if (!strcmp(a, "--lives")) lives = atoi(v); else if (!strcmp(a, "--seed")) seed = (uint32_t)atol(v); else if (!strcmp(a, "--set")) set = v; else if (!strcmp(a, "--ctl")) ctl = atoi(v);
    else if (!strcmp(a, "--within")) within = atoi(v); else if (!strcmp(a, "--load")) load = v; else if (!strcmp(a, "--explore")) explore = (float)atof(v);
    else if (!strcmp(a, "--fixed")) DIAG_FIXED = atoi(v); else if (!strcmp(a, "--onehot")) DIAG_ONEHOT = atoi(v);
    else if (!strcmp(a, "--study")) STUDY = atoi(v); else if (!strcmp(a, "--cur")) CUR = (float)atof(v); else if (!strcmp(a, "--curany")) CURANY = atoi(v); else if (!strcmp(a, "--curf")) CURF = (float)atof(v); else if (!strcmp(a, "--curmax")) CURMAX = atoi(v); else if (!strcmp(a, "--draw")) DRAW = atoi(v); else if (!strcmp(a, "--drawcur")) DRAWCUR = atoi(v); else if (!strcmp(a, "--with")) WITH = atoi(v);
    else if (!strcmp(a, "--eyelive")) EYELIVE = atoi(v); else if (!strcmp(a, "--bornone")) BORNONE = atoi(v); else if (!strcmp(a, "--eyeteach")) EYETEACH = (float)atof(v); else if (!strcmp(a, "--eyefail")) EYEFAIL = atoi(v); else if (!strcmp(a, "--newborn")) newborn = v; else if (!strcmp(a, "--mem")) MEM = v; else if (!strcmp(a, "--memsave")) MEMSAVE = v; else if (!strcmp(a, "--memload")) MEMLOAD = v; else if (!strcmp(a, "--memreset")) MEMRESET = atoi(v); else if (!strcmp(a, "--raise")) raise = atoi(v); else if (!strcmp(a, "--fewshot")) fewshot = atoi(v); else if (!strcmp(a, "--n")) nL = atoi(v); else if (!strcmp(a, "--life")) LIFE = atoi(v); else if (!strcmp(a, "--share")) SHARE = atoi(v);
    else if (!strcmp(a, "--prob")) PROB = atoi(v); else if (!strcmp(a, "--alo")) alo = atoi(v); else if (!strcmp(a, "--ahi")) ahi = atoi(v); else if (!strcmp(a, "--qsame")) qsame = atoi(v); else if (!strcmp(a, "--save")) save = v; else if (!strcmp(a, "--live")) live = v; else { fprintf(stderr, "unknown %s\n", a); return 2; } }
  Omni o; if (!omni_load(&o, argv[1])) { fprintf(stderr, "cannot read %s (native/image/omniglot_prep.py makes it)\n", argv[1]); return 2; }
  if (side != 28 && side != 14 && side != 7) { fprintf(stderr, "--side 28, 14 or 7\n"); return 2; }
  if (way < 2 || way > 64 || pool < 1 || pool > o.per) { fprintf(stderr, "--way 2..64, --pool 1..%d\n", o.per); return 2; }
  if (ahi < 0 || ahi >= o.nA) ahi = o.nA - 1; if (alo < 0 || alo > ahi) alo = 0;
  if (newborn) { B4 *b = fs_mind(NULL, set, live, 1 + side * side + way + 2, way, rng_mix(seed, 9u)); const int ok = b4_save_path(b, newborn); b4_free(b); if (!ok) fprintf(stderr, "cannot write %s\n", newborn); return ok ? 0 : 1; }
  RAISING = raise > 0;
  if (raise > 0) return do_raise(&o, raise, nL, LIFE, SHARE < 1 ? 1 : SHARE, PROB < 1 ? 1 : PROB, way, side, alo, ahi, seed, set, load, save, explore);
  if (fewshot > 0) return do_fewshot(&o, fewshot, lives, way, side, alo, ahi, within, qsame, seed, set, load, live, explore);
  const int P = side * side, ni = 1 + P + way + 2, nTest = way * (o.per - pool), NB = 10;
  double *blk = calloc((size_t)(lives * NB), sizeof(double)), *tst = calloc((size_t)lives, sizeof(double)), kOk[NK + 1] = {0}, kN[NK + 1] = {0}; float *x = malloc(sizeof(float) * (size_t)ni);
  for (int L = 0; L < lives; L++) {
    Rng r = {rng_mix(seed, (uint32_t)L)}; int ch[64], lab[64], seen[64] = {0};
    // the life's characters: WAY different ones (--within 1: of one alphabet with at least WAY), and each one's label place
    for (;;) { const int a = rng_int(&r, o.nA); int n = 0;
      for (int tries = 0; n < way && tries < 100000; tries++) { const int c = rng_int(&r, o.nC); if (within && o.alph[c] != a) continue; int dup = 0; for (int j = 0; j < n; j++) dup |= ch[j] == c; if (!dup) ch[n++] = c; }
      if (n == way) break; }
    for (int j = 0; j < way; j++) lab[j] = j;
    for (int j = way - 1; j > 0; j--) { const int q = rng_int(&r, j + 1), t = lab[j]; lab[j] = lab[q]; lab[q] = t; }
    B4 *b = NULL;
    if (load) { b = b4_load_path(load); if (!b || b4_obs_dim(b) != ni || b4_act_dim(b) != way) { fprintf(stderr, "%s is not a mind of %d senses and %d outputs\n", load, ni, way); return 2; } b4_fast_clear(b); }
    else b = b4_create(ni, way, set, rng_mix(seed, 1000u + (uint32_t)L));
    b4_set_explore(b, explore);
    int prevLab = -1, prevOk = 0, nOk = 0; const int total = trials + nTest;
    for (int t = 0; t < total; t++) {
      int c, ex; if (t < trials) { c = rng_int(&r, way); ex = rng_int(&r, pool); } else { const int q = t - trials; c = q % way; ex = pool + q / way; }
      memset(x, 0, sizeof(float) * (size_t)ni); x[0] = 1; if (ctl != 1) omni_show(&o, ch[c], ex, side, x + 1);
      if (prevLab >= 0) { x[1 + P + prevLab] = 1; x[1 + P + way + (prevOk ? 0 : 1)] = 1; }
      const float *act = b4_step(b, x, prevLab >= 0 && prevOk ? 1.f : 0.f, 0); int pick = 0; for (int j = 1; j < way; j++) if (act[j] > act[pick]) pick = j;
      const int truth = ctl == 2 ? rng_int(&r, way) : lab[c], ok = pick == truth; prevLab = truth; prevOk = ok;
      if (t < trials) { blk[L * NB + (int)((long)t * NB / trials)] += ok; const int k = ++seen[c]; if (k <= NK) { kOk[k] += ok; kN[k] += 1; } } else nOk += ok;
    }
    tst[L] = nTest ? (double)nOk / nTest : 0; if (!b4_finite(b)) { fprintf(stderr, "life %d: not finite\n", L); return 1; } b4_free(b);
  }
  printf("omni way %d side %d senses %d trials %d pool %d lives %d ctl %d within %d seed %u set %s%s%s chance %.3f\n", way, side, ni, trials, pool, lives, ctl, within, seed, set ? set : "-", load ? " load " : "", load ? load : "", 1.0 / way);
  printf("right by tenth of the life:"); for (int q = 0; q < NB; q++) { double s = 0; for (int L = 0; L < lives; L++) s += blk[L * NB + q]; printf(" %.3f", s / ((double)lives * trials / NB)); } printf("\n");
  printf("right at a character's k-th showing (k 1..%d):", NK); for (int k = 1; k <= NK; k++) printf(" %.3f", kN[k] > 0 ? kOk[k] / kN[k] : 0); printf("\n");
  double m = 0, v = 0, lm = 0, lv = 0; for (int L = 0; L < lives; L++) { m += tst[L]; lm += blk[L * NB + NB - 1] / ((double)trials / NB); } m /= lives; lm /= lives;
  for (int L = 0; L < lives; L++) { v += (tst[L] - m) * (tst[L] - m); const double q = blk[L * NB + NB - 1] / ((double)trials / NB) - lm; lv += q * q; }
  const double se = lives > 1 ? sqrt(v / (lives - 1) / lives) : 0, lse = lives > 1 ? sqrt(lv / (lives - 1) / lives) : 0;
  printf("RESULT last tenth %.4f se %.4f  unseen examples %.4f se %.4f  chance %.4f  (%d unseen a life)\n", lm, lse, m, se, 1.0 / way, nTest);
  return 0;
}
