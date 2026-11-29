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
#include "brain4_rule.h"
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
// VARIED EXAMPLES AND SEVERAL GLANCES (s.11; both off: the same bits). --vary V (the raising): each showing's drawing is moved by a small affine
// change of chance (turned up to 10V degrees, scaled by up to 1 +- 0.1V, sheared up to 0.1V, shifted up to 2V pixels of 28), as a child meets
// one letter in many hands and sizes. --glances G (the read and the raising): the memory's key is the mean of what the eye gives over G looks at
// the same drawing, each a pixel (of 28; --gstep) aside from the last, as the eye's small saccades over a letter; the mind is fed the first look.
// THE STANDARD READ (2026-11-22, s.11f): a --fewshot read takes 5 glances unless --glances says otherwise (look-1 G: +0.034 at 5-way 1-shot);
// a raising, and every other mode, takes 1 (look-2 GR: glances in the raising add nothing). --glances 1 gives the reads as before 2026-11-22.
static float VARY = 0, WITHINF = 0; static int GLANCES = -1, GSTEP = 1;
// rule write-1f step 1, watch-1 (s.11o; off: every mode as it was, bit for bit): --watch F (with --raise and --strokes): a share F of the raising's
// showings are a demo frame in place of the finished drawing: the letter's own picture, but only the ink within 2 px of the part of the teacher's
// pen path drawn so far (a chance share, 0.25 to 1, of the path's length, in the teacher's order). A sense only: the label is the letter's, the
// strokes are never a target or a pay, and no read shows a frame.
static float WATCH = 0; static __thread float TL_WF = 0; struct Omni_; static const unsigned char *watch_frame(const unsigned char *pic, int n, int ch, int ex, float frac, unsigned char *q);
static __thread int TL_AFF = 0, TL_CH = -1, TL_EX = 0, TL_SIDE = 0; static __thread float TL_A[6]; static __thread const Omni *TL_O = NULL;
static void aff_draw(Rng *r, float v, float *A) { const float th = v * 0.17453f * (float)(2 * rng_next(r) - 1), sc = 1.f + 0.1f * v * (float)(2 * rng_next(r) - 1), sh = 0.1f * v * (float)(2 * rng_next(r) - 1), tx = 2.f * v * (float)(2 * rng_next(r) - 1), ty = 2.f * v * (float)(2 * rng_next(r) - 1);
  const float c = cosf(th) / sc, si = sinf(th) / sc; A[0] = c; A[1] = -si + sh; A[2] = -tx; A[3] = si; A[4] = c; A[5] = -ty; } // (the inverse map: where in the drawing each pixel of the view comes from)
static float px_at(const unsigned char *p, int n, float u, float v) { const int x0 = (int)floorf(u), y0 = (int)floorf(v); const float fx = u - (float)x0, fy = v - (float)y0; float s = 0;
  for (int a = 0; a < 2; a++) for (int b = 0; b < 2; b++) { const int yy = y0 + a, xx = x0 + b; if (yy >= 0 && yy < n && xx >= 0 && xx < n) s += (a ? fy : 1.f - fy) * (b ? fx : 1.f - fx) * (float)p[yy * n + xx]; } return s; }
static void omni_show(const Omni *o, int ch, int ex, int side, float *x) {
  const unsigned char *p = o->px + ((size_t)ch * (size_t)o->per + (size_t)ex) * (size_t)(o->side * o->side); const int k = o->side / side; unsigned char wq[64 * 64]; if (TL_WF > 0 && o->side <= 64) p = watch_frame(p, o->side, ch, ex, TL_WF, wq);
  if (TL_AFF) { const int n = o->side; const float c0 = 0.5f * (float)(n - 1); for (int y = 0; y < side; y++) for (int xx = 0; xx < side; xx++) { float s = 0; for (int a = 0; a < k; a++) for (int b = 0; b < k; b++) { const float dx = (float)(xx * k + b) - c0, dy = (float)(y * k + a) - c0; s += px_at(p, n, TL_A[0] * dx + TL_A[1] * dy + c0 + TL_A[2], TL_A[3] * dx + TL_A[4] * dy + c0 + TL_A[5]); } x[y * side + xx] = s / (255.f * (float)(k * k)); } return; }
  for (int y = 0; y < side; y++) for (int xx = 0; xx < side; xx++) { int s = 0; for (int a = 0; a < k; a++) for (int b = 0; b < k; b++) s += p[(y * k + a) * o->side + xx * k + b]; x[y * side + xx] = (float)s / (255.f * (float)(k * k)); }
}

// THE CANVAS, THE FOVEA, THE GAZE (s.10c; all in the task: the library knows none of it). --canvas C: at every showing the drawing (28 x 28) is put
// at a place of chance on a blank C x C canvas, and the picture sensed is the whole canvas as --side x --side means. --fovea F (with --canvas): the
// picture sensed is instead a retina: a coarse surround (the whole canvas as 7 x 7 means, senses 1..49) and a sharp centre (F x F numbers, each the
// mean of 2 x 2 canvas pixels, senses 50..) wherever the gaze is. --gaze 0: the canvas's centre; 1: LEARNED: the mind has two more outputs, and
// before each showing's answer it has one thought on the surround alone (the fovea blank; what it felt for its last answer comes with that
// thought): those two outputs, in -1..1, are where on the canvas the fovea then looks; 2: a place of chance; 3: the drawing's own centre (told by
// the task: the ceiling of what a gaze can give). The eye, if the mind has one, is on the fovea (eyeW=eyeH=F, eyeAt=50).
static int DIAG_FIXED = 0, DIAG_ONEHOT = 0; static int RUNS = 0;
// --gwatch X (a diagnosis; s.10h): in the raising, whenever a step's gradient norm (before it is held to gclip) is X or more, where it came from
// (b4_grad_report) with the stretch, thought and life. It changes nothing in the life.
static float GWATCH = 0; static int GW_S = 0, GW_T = 0, GW_LIFE = 0; static long GW_N = 0;
#ifdef _OPENMP
#pragma omp threadprivate(GW_LIFE)
#endif
static void gw_check(const B4 *b, const char *what) { if (GWATCH <= 0) return; const B4K *k = &b->k; const float gn = k->out[B4O_GNORM]; if (!(gn < GWATCH)) { char tag[96]; snprintf(tag, sizeof tag, "s %d t %d life %d %s", GW_S, GW_T, GW_LIFE, what);
  #pragma omp critical(gwatch)
  { if (GW_N++ < 4000) b4_grad_report(b, stdout, tag); } } }
static int CANVAS = 0, FOVEA = 0, GAZE = 0; static double gazeOff = 0; static long gazeN = 0; // (gazeOff / gazeN: how far, in canvas pixels, the gaze was from the drawing's centre, over every look)
#define PIX(side) (FOVEA ? 49 + FOVEA * FOVEA : (side) * (side))
// --gaze 4 (rule gaze-3, s.10g): the gaze as a CHOICE AMONG PLACES: two choices (the action spec's, brain4.h B4Spec; use with cat=1 in --set), a
// column and a row, each among --gazegrid G places evenly from one end of the gaze's reach to the other (G odd: the middle one is the canvas's
// centre). 5: told, to the nearest place of that grid (the ceiling of what that grid can give).
static int GRID = 5, FORCE = -1; // --gazeforce M: the mind keeps the shape --gaze gives it, but its gaze is taken as mode M (0 the centre, 3 told, 5 told to the grid): the checks and ceilings of a mind with gaze outputs
static int WRITE = 0; // --write D (rule write-1, s.11g; see do_write below): the writing lesson, D pen thoughts a drawing (0, the usual: off, every mode as it was)
static int COPY = 0, WGRADED = 0, PENCAT = 0, COPYV = 0, WDUMP = 0; // rule write-1c (s.11i; all off: write-1's lesson as it was): --copy 1: the model drawing stays in view, in sense places of its own, for the first COPYV of the pen thoughts (COPYV begins at D and fades by 6 each time a stretch's recall is 0.65 or more); --wgraded 1: the pay is the recall's margin; --pencat 1: the pen's acts are two choices (cat=1): a direction of 9 (8 and still) and up or down
// rule write-1d (s.11k; all off: write-1c's lesson as it was, bit for bit): --stage K: K stretches of scribbling before the lesson: no pay at all;
// what the mind feels instead is libbrain4's generic novelty (brain4_rule.h nov: --snov / sqrt(times this sense pattern was sensed), keyed on
// the canvas, the pen's place and the cue, never the model), so marks it has not made before relieve a little. --stroke L: each pen act is a
// whole stroke: the pen moves by (dx, dy) * L pixels (dx, dy held to -1..1), a line inked all along it when down (1: a pixel a thought, as it
// was). --wpics FILE: a diagnosis that changes nothing in the life: each stretch, life 0's first --wpick drawings (20) to FILE as text, for pictures.
// rule write-1e (s.11m; all off: write-1d's lesson as it was, bit for bit): --wdense W: after every pen act of the lesson the mind feels
// W * (d_before - d_after) / d_blank, d the distance of the eye's key of its canvas from the eye's key of the drawing shown (how much nearer
// the shown letter its page came with that stroke; from the eye only, never from the strokes; over a drawing it sums to W (d_blank - d_end) /
// d_blank, so nothing is paid twice): the child's look from the model to its mark after each stroke. --inv P: an inverse model, learned all
// life from the mind's own acts (the stage's scribbling first): from the change an inked act made round the pen (a window of +-INVR pixels
// centred on where the pen was, the new ink as a share of it) to the act's (dx, dy), a linear map by normalised least squares. A drawing of the
// lesson is guided with chance P while the model is in view: each pen act is then the map's act for the model's ink not yet on the page
// round the pen (pen down), made by the mind as its own act (b4_feed's drive), when there is such ink in the window; else the mind's own.
static float WDENSE = 0.f, INVP = 0.f; static int INVR = 8;
static int STAGE = 0, WPICK = 20; static float SNOV = 0.1f, STROKE = 1.f; static const char *WPICS = NULL; static FILE *WPF = NULL;
#define WSEN(side) (WRITE ? 3 + (COPY ? (side) * (side) : 0) : 0) // the writing lesson's senses more: the pen's place (x, y in -1..1), the cue "now write", and with --copy the model's places
#define NOUT(way) ((way) + (FOVEA && GAZE == 1 ? 2 : FOVEA && GAZE == 4 ? 2 * GRID : 0) + (WRITE ? (PENCAT ? 11 : 3) : 0))
static B4 *mind_new(int ni, int way, const char *set, uint32_t seed) { if (WRITE && PENCAT) { const int disc[2] = {9, 2}; const B4Spec sp = {ni, way, 2, disc}; return b4_create_spec(&sp, set, seed); } if (FOVEA && GAZE == 4) { const int disc[2] = {GRID, GRID}; const B4Spec sp = {ni, way, 2, disc}; return b4_create_spec(&sp, set, seed); } return b4_create(ni, NOUT(way), set, seed); }
// n x n numbers, each the mean of k x k canvas pixels, from the canvas's (x0, y0); the drawing's corner is at pl; off the drawing: blank
static void canvas_view(const Omni *o, int ch, int ex, const int *pl, int x0, int y0, int n, int k, float *out) {
  const unsigned char *p = o->px + ((size_t)ch * (size_t)o->per + (size_t)ex) * (size_t)(o->side * o->side);
  for (int y = 0; y < n; y++) for (int x = 0; x < n; x++) { int s = 0; for (int a = 0; a < k; a++) for (int b = 0; b < k; b++) { const int cy = y0 + y * k + a - pl[1], cx = x0 + x * k + b - pl[0]; if (cy >= 0 && cy < o->side && cx >= 0 && cx < o->side) s += p[cy * o->side + cx]; } out[y * n + x] = (float)s / (255.f * (float)(k * k)); }
}
// where the gaze goes for this showing (see above), and the fovea filled in x. *rw: what it felt for its last answer (given with the look's own thought, if it has one)
static void look(const Omni *o, B4 *b, float *x, int way, int ch, int ex, const int *pl, float *rw, Rng *r) {
  if (!FOVEA) return; const int reach = CANVAS / 2 - FOVEA; float gx = 0, gy = 0; const int g = FORCE >= 0 ? FORCE : GAZE; // (the fovea is 2F canvas pixels wide; its centre stays where it is whole on the canvas)
  if (g == 1) { const float *a = b4_step(b, x, *rw, 0); gw_check(b, "look"); gx = a[way]; gy = a[way + 1]; *rw = 0; }
  else if (g == 4) { b4_step(b, x, *rw, 0); gx = (float)(2 * b4_act_choice(b, 0)) / (float)(GRID - 1) - 1.f; gy = (float)(2 * b4_act_choice(b, 1)) / (float)(GRID - 1) - 1.f; *rw = 0; }
  else if (g == 2) { gx = (float)(2 * rng_next(r) - 1); gy = (float)(2 * rng_next(r) - 1); }
  else if (g == 3 && reach > 0) { gx = (float)(pl[0] + o->side / 2 - CANVAS / 2) / (float)reach; gy = (float)(pl[1] + o->side / 2 - CANVAS / 2) / (float)reach; }
  else if (g == 5 && reach > 0) { const float h = (float)(GRID - 1) / 2.f; gx = (float)(pl[0] + o->side / 2 - CANVAS / 2) / (float)reach; gy = (float)(pl[1] + o->side / 2 - CANVAS / 2) / (float)reach; gx = gx < -1 ? -1 : gx > 1 ? 1 : gx; gy = gy < -1 ? -1 : gy > 1 ? 1 : gy; gx = (float)lrintf(gx * h) / h; gy = (float)lrintf(gy * h) / h; }
  gx = gx < -1 ? -1 : gx > 1 ? 1 : gx; gy = gy < -1 ? -1 : gy > 1 ? 1 : gy;
  { const double ex2 = CANVAS / 2 + lrintf(gx * (float)reach) - (pl[0] + o->side / 2), ey2 = CANVAS / 2 + lrintf(gy * (float)reach) - (pl[1] + o->side / 2), d = sqrt(ex2 * ex2 + ey2 * ey2);
    #pragma omp atomic
    gazeOff += d;
    #pragma omp atomic
    gazeN++; }
  canvas_view(o, ch, ex, pl, CANVAS / 2 + (int)lrintf(gx * (float)reach) - FOVEA, CANVAS / 2 + (int)lrintf(gy * (float)reach) - FOVEA, FOVEA, 2, x + 50);
}
// --spreadbar X (the raising, with --canvas; s.10f): a curriculum of WHERE the drawing may be: at first always at the canvas's centre (a gaze that
// stays put sees it whole), and 2 canvas pixels farther from it each way whenever a stretch's share right at a character's 2nd showing is X or
// more, up to anywhere on the canvas. The read is always anywhere on the canvas.
static float SPREADBAR = 0; static int SPREAD = -1; // SPREAD: how far from the centre the drawing may now be (-1: anywhere)
static void place(const Omni *o, Rng *r, int *pl) { pl[0] = pl[1] = 0; if (CANVAS) { const int far = (CANVAS - o->side) / 2; if (SPREAD >= 0 && SPREAD < far) { pl[0] = far - SPREAD + rng_int(r, 2 * SPREAD + 1); pl[1] = far - SPREAD + rng_int(r, 2 * SPREAD + 1); } else { pl[0] = rng_int(r, CANVAS - o->side + 1); pl[1] = rng_int(r, CANVAS - o->side + 1); } } } // (no draw without a canvas: the lives of every earlier rule are the lives they were)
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
// --eyefrom FILE (with --newborn): the newborn written carries FILE's eye (filters and biases of both layers) and is a newborn in all else.
// --newborn FILE: writes the newborn mind the read would make (--set, --seed) and stops, so a raising can begin from the read's own newborn (--load).
static const char *MEM = NULL, *MEMSAVE = NULL, *MEMLOAD = NULL; static int MEMRESET = 1; static float EYETEACH = 0; static int EYEFAIL = 0, RAISING = 0; static long nTaught = 0;
static int pick_of(const float *act, int way);
static B4S *mem_new(const B4 *b, int P, uint32_t seed) { if (MEMLOAD) { B4S *m = b4s_load(MEMLOAD); if (!m || m->nx != (b4_eye_dim(b) > 0 ? b4_eye_dim(b) : P)) { fprintf(stderr, "--memload: %s is not a library for this key\n", MEMLOAD); exit(2); } b4s_forget(m); m->r.s = seed * 2654435761u + 77u; return m; } B4S *m = b4s_create(b4_eye_dim(b) > 0 ? b4_eye_dim(b) : P, !strcmp(MEM, "def") ? NULL : MEM, seed); if (!m) { fprintf(stderr, "--mem: settings not read: %s\n", MEM); exit(2); } if (RAISING && EYETEACH > 0 && m->shw && b4_eye_dim(b) > 0) b4w_raw(m->shw, b4_obs_dim(b)); return m; }
static const float *mem_step(B4S *m, B4 *b, const float *x, int way, float reward, float *key, int learn, int shown) { if (shown >= 0) { b4s_shown(m, NULL, shown, 1.f); if (RAISING && EYETEACH > 0 && m->shw && m->shw->nr && b4_eye_shown(b, m->shw, EYETEACH, EYEFAIL)) {
    #pragma omp atomic
    nTaught++; } } // shown: the label that came with this thought, the right act for the image before (-1: none)
  // learn 0: a query (the library is asked and told nothing after)
  const float *kk = x + 1; if (b4_eye_dim(b) > 0) { b4_eye(b, x, key); kk = key;
    if (GLANCES > 1 && TL_O && TL_CH >= 0 && !CANVAS && !FOVEA) { static const int off[9][2] = {{0, 0}, {1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {-1, -1}, {1, -1}, {-1, 1}}; const int nf = b4_eye_dim(b), P = TL_SIDE * TL_SIDE, ni = b4_obs_dim(b); float *xg = malloc(sizeof(float) * (size_t)ni), *f = malloc(sizeof(float) * (size_t)nf); const int wasAff = TL_AFF; float A0[6]; memcpy(A0, TL_A, sizeof A0); if (!wasAff) { A0[0] = 1; A0[1] = 0; A0[2] = 0; A0[3] = 0; A0[4] = 1; A0[5] = 0; }
      for (int g = 1; g < GLANCES && g < 9; g++) { memcpy(xg, x, sizeof(float) * (size_t)ni); memcpy(TL_A, A0, sizeof A0); TL_A[2] += (float)(off[g][0] * GSTEP); TL_A[5] += (float)(off[g][1] * GSTEP); TL_AFF = 1; omni_show(TL_O, TL_CH, TL_EX, TL_SIDE, xg + 1); TL_AFF = wasAff; memcpy(TL_A, A0, sizeof A0); (void)P; b4_eye(b, xg, f); for (int i = 0; i < nf; i++) key[i] += f[i]; }
      { const float inv = 1.f / (float)(GLANCES < 9 ? GLANCES : 9); for (int i = 0; i < nf; i++) key[i] *= inv; } free(xg); free(f); } }
  b4s_state(m, b->k.h, b->k.s.H); /* (key) the mind's working state, for the memory-trained key */ const int tok = b4s_pick(m, kk, reward); if (RAISING && EYETEACH > 0 && m->shw && m->shw->nr) b4w_see(m->shw, x); double val[32] = {0}; uint32_t mask = 0; if (tok >= 0 && tok < way && way <= 32) { for (int j = 0; j < way; j++) val[j] = j == tok ? 0.9 : -0.9; mask = way == 32 ? 0xffffffffu : (1u << way) - 1u; }
  b4_feed(b, x, (double)reward, 0, 0, (double)b->explore, &b->rng, mask, mask ? val : NULL); b4_run(b); if (learn) b4s_took(m, pick_of(b->k.out, way)); return b->k.out; }
static int pick_of(const float *act, int way) { int pick = 0; for (int j = 1; j < way; j++) if (act[j] > act[pick]) pick = j; return pick; }
static void senses(const Omni *o, float *x, int ni, int P, int way, int side, int ch, int ex, int lab, int felt, const int *pl) { // lab: the label place that is 1 (-1: none); felt: 1 right, 0 wrong, -1 nothing yet
  memset(x, 0, sizeof(float) * (size_t)ni); x[0] = 1; if (DIAG_ONEHOT) x[1 + ch % P] = 1; /* (--onehot 1, a diagnosis: no image; the place of the character's own number is 1) */ else if (FOVEA) canvas_view(o, ch, ex, pl, 0, 0, 7, CANVAS / 7, x + 1); /* the surround; look() fills the fovea */ else if (CANVAS) canvas_view(o, ch, ex, pl, 0, 0, side, CANVAS / side, x + 1); else { TL_O = o; TL_CH = ch; TL_EX = ex; TL_SIDE = side; omni_show(o, ch, ex, side, x + 1); } if (lab >= 0) x[1 + P + lab] = 1; if (felt >= 0) x[1 + P + way + (felt ? 0 : 1)] = 1;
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
  for (int j = 0; j < 16; ) { const int c = rng_int(&r, o->nC); if (o->alph[c] < alo || o->alph[c] > ahi) continue; { const int ex = rng_int(&r, o->per), pl[2] = {(CANVAS - o->side) / 2, (CANVAS - o->side) / 2}; if (FOVEA) canvas_view(o, c, ex, pl, CANVAS / 2 - FOVEA, CANVAS / 2 - FOVEA, FOVEA, 2, x + 1); else if (CANVAS) canvas_view(o, c, ex, pl, 0, 0, side, CANVAS / side, x + 1); else omni_show(o, c, ex, side, x + 1); } b4_eye(b, x + 1 - k->s.eyeAt, f); for (int i = 0; i < nf; i++) if (f[i] > 0) { up++; any[i] = 1; } for (int i = 0; i < k->eN1; i++) up1 += k->eNowP[i] > 0; n++; j++; }
  int alive = 0; for (int i = 0; i < nf; i++) alive += any[i]; double b1 = 0, b2 = 0, e1 = 0, e2 = 0, we = 0; const float *th = k->th; const int nWe = nf * 3 * k->s.H;
  for (int i = 0; i < k->eC1; i++) b1 += th[k->oEb1 + i]; for (int i = 0; i < k->eC2; i++) b2 += th[k->oEb2 + i]; for (int i = 0; i < k->eC1 * 9; i++) e1 += th[k->oE1 + i] * th[k->oE1 + i]; for (int i = 0; i < k->eC2 * 9 * k->eC1; i++) e2 += th[k->oE2 + i] * th[k->oE2 + i]; for (int i = 0; i < nWe; i++) we += th[k->oWe + i] * th[k->oWe + i];
  { double m2 = 0; int ng = 0; const int n2 = k->eC2 * 9 * k->eC1; for (int i = 0; i < n2; i++) { m2 += th[k->oE2 + i]; ng += th[k->oE2 + i] < 0; } double pm = 0; for (int i = 0; i < k->eN1; i++) pm += k->eNowP[i]; printf("EYE2 mean2 %.4f neg2 %.3f pooled_mean %.4f gnorm %.3f b2:", m2 / n2, (double)ng / n2, pm / k->eN1, (double)k->out[B4O_GNORM]); for (int i = 0; i < k->eC2; i++) printf(" %.4f", th[k->oEb2 + i]); printf("\n"); }
  printf("EYE %d %d live %.3f live1 %.3f features_alive %d of %d  bias1 %.4f bias2 %.4f  rms1 %.4f rms2 %.4f links %.5f\n", s, t, (double)up / ((double)n * nf), (double)up1 / ((double)n * k->eN1), alive, nf, b1 / k->eC1, b2 / k->eC2, sqrt(e1 / (k->eC1 * 9)), sqrt(e2 / (k->eC2 * 9 * k->eC1)), sqrt(we / nWe)); fflush(stdout); free(x); free(f); free(any); }
#define RK 10
typedef struct { B4 *b; Rng r; Prob p; int prevLab, prevOk, tr, ord[64], base[64]; float *x, *key; B4S *m; } RLife;
static int do_raise(const Omni *o, int S, int N, int LIFE, int SHARE, int PROB, int way, int side, int alo, int ahi, uint32_t seed, const char *set, const char *load, const char *save, float explore) {
  const int P = PIX(side), ni = 1 + P + way + 2, nStMax = STUDY * way; if (nStMax > 64 || nStMax > PROB) { fprintf(stderr, "--study: WAY x K must be within 64 and --prob\n"); return 2; } RLife *L = calloc((size_t)N, sizeof *L); B4 **list = malloc(sizeof(B4 *) * (size_t)N);
  // a raising that was cut (a spot machine taken) goes on from where it last saved: NAME.part is the mind, NAME.part.at the stretches done.
  // The lives' own states and windows begin again there (only life 0's mind is kept), so it is not bit-equal to an uncut raising.
  const int cur = (CUR > 0 || CURF > 0) && STUDY; int s0 = 0, W = cur ? 2 : way, held = 0, D = cur && DRAWCUR ? 1 : DRAW > 0 ? DRAW : o->per; char part[1200] = "", at[1300] = ""; if (save) { snprintf(part, sizeof part, "%s.part", save); snprintf(at, sizeof at, "%s.at", part); FILE *f = fopen(at, "r"); if (f) { int w0 = 0, h0 = 0, d0 = 0; if (fscanf(f, "%d %d %d %d", &s0, &w0, &h0, &d0) != 4 || s0 < 1 || s0 >= S || w0 < 2 || w0 > way || d0 < 1) s0 = 0; else { if (cur) { W = w0; held = h0; if (DRAWCUR) D = d0; } int sp0; if (SPREADBAR > 0 && CANVAS && fscanf(f, "%d", &sp0) == 1) SPREAD = sp0; } fclose(f); } /* (the 5th number: the gaze curriculum's SPREAD; before 2026-11-20 it was not kept, so a cut --spreadbar raising began its curriculum again) */ if (s0) { B4 *t = b4_load_path(part); if (!t) s0 = 0; else { b4_free(t); load = part; } } }
  for (int i = 0; i < N; i++) { RLife *l = &L[i]; l->r.s = rng_mix(seed, 77u + (uint32_t)i + 1000003u * (uint32_t)s0); l->x = malloc(sizeof(float) * (size_t)ni);
    if (load) { l->b = b4_load_path(load); if (!l->b || b4_obs_dim(l->b) != ni || b4_act_dim(l->b) != NOUT(way)) { fprintf(stderr, "%s is not a mind of %d senses and %d outputs\n", load, ni, NOUT(way)); return 2; } if (set) b4_retune(l->b, set); l->b->rng.s = rng_mix(seed, 5000u + (uint32_t)i + 1000003u * (uint32_t)s0); }
    else l->b = mind_new(ni, way, set, rng_mix(seed, 5000u + (uint32_t)i));
    b4_set_explore(l->b, explore); list[i] = l->b; l->prevLab = -1; if (MEM) { l->m = mem_new(l->b, P, rng_mix(seed, 9000u + (uint32_t)i)); l->key = malloc(sizeof(float) * (size_t)(b4_eye_dim(l->b) + 1)); } }
  if (BORNONE && !load) for (int i = 1; i < N; i++) b4_copy(L[i].b, L[0].b); // (--bornone 1; s.6h) every life is life 0's newborn: the mean of N newborns has weights sqrt(N) times smaller than any newborn's, and the step is not smaller with them
  blend_par(list, N); // one learner from the start
  printf("raise stretches %d lives %d life %d share %d prob %d study %d with %d way %d side %d senses %d alphabets %d-%d seed %u set %s floats %d\n", S, N, LIFE, SHARE, PROB, STUDY, WITH, way, side, ni, alo, ahi, seed, set ? set : "-", L[0].b->nF); fflush(stdout);
  if (s0) { printf("RESUMED at stretch %d from %s\n", s0, part); fflush(stdout); }
  for (int s = s0; s < S; s++) { double ok = 0, qOk = 0, qN = 0, kOk[RK + 1] = {0}, kN[RK + 1] = {0};
    const int nSt = STUDY * W;
    for (int i = 0; i < N; i++) { b4_fast_clear(L[i].b); L[i].tr = 0; }
    for (int t = 0; t < LIFE; t++) {
      GW_S = s; GW_T = t;
      #pragma omp parallel for schedule(static) reduction(+:ok, qOk, qN) reduction(+:kOk[:RK + 1]) reduction(+:kN[:RK + 1])
      for (int i = 0; i < N; i++) { RLife *l = &L[i]; GW_LIFE = i; if (l->tr % PROB == 0 && !(DIAG_FIXED && l->tr > 0)) { if (l->m && MEMRESET) b4s_forget(l->m); if (DIAG_FIXED) { Rng one = {rng_mix(seed, 123u)}; prob_draw(&l->p, o, &one, way, alo, ahi, 0); } /* (--fixed 1, a diagnosis: one problem, the same for every life, for the whole raising) */ else prob_draw(&l->p, o, &l->r, way, alo, ahi, WITHINF > 0 && rng_next(&l->r) < WITHINF); /* (--withinf F, s.11: a share F of the raising's problems are of one alphabet, its characters the likest: confusable letters side by side) */ if (DIAG_ONEHOT == 2) for (int j = 0; j < way; j++) l->p.ch[j] = j; /* (--onehot 2: the same WAY places in every problem; only the labels are new) */
          if (W < way && CURANY) for (int j = way - 1; j > 0; j--) { const int q = rng_int(&l->r, j + 1), u = l->p.ch[j]; l->p.ch[j] = l->p.ch[q]; l->p.ch[q] = u; } /* (the first W are used, so any W of them) */
          if (W < way && !CURANY) { for (int j = 0; j < W; j++) l->p.lab[j] = j; for (int j = W - 1; j > 0; j--) { const int q = rng_int(&l->r, j + 1), u = l->p.lab[j]; l->p.lab[j] = l->p.lab[q]; l->p.lab[q] = u; } } /* (the first W label places, in an order of chance) */
          if (D < o->per) for (int j = 0; j < way; j++) l->base[j] = rng_int(&l->r, o->per);
          if (STUDY) { for (int j = 0; j < nSt; j++) l->ord[j] = j % W; for (int j = nSt - 1; j > 0; j--) { const int q = rng_int(&l->r, j + 1), u = l->ord[j]; l->ord[j] = l->ord[q]; l->ord[q] = u; } } }
        const int pt = l->tr % PROB, study = pt < nSt, c = study ? l->ord[pt] : rng_int(&l->r, W), ex = D < o->per ? (l->base[c] + rng_int(&l->r, D)) % o->per : rng_int(&l->r, o->per);
        int pl[2]; place(o, &l->r, pl); if (VARY > 0) { aff_draw(&l->r, VARY, TL_A); TL_AFF = 1; } if (WATCH > 0 && rng_next(&l->r) < WATCH) TL_WF = 0.25f + 0.75f * (float)rng_next(&l->r); senses(o, l->x, ni, P, way, side, l->p.ch[c], ex, WITH ? (study ? l->p.lab[c] : -1) : l->prevLab, l->prevLab >= 0 ? l->prevOk : -1, pl);
        float rw = l->prevLab >= 0 && l->prevOk ? 1.f : 0.f; look(o, l->b, l->x, way, l->p.ch[c], ex, pl, &rw, &l->r); const int pick = pick_of(l->m ? mem_step(l->m, l->b, l->x, way, rw, l->key, 1, WITH ? -1 : l->prevLab) : b4_step(l->b, l->x, rw, 0), way), hit = pick == l->p.lab[c]; gw_check(l->b, "answer"); TL_AFF = 0; TL_WF = 0; l->prevLab = l->p.lab[c]; l->prevOk = hit; l->tr++;
        ok += hit; if (!study) { qOk += hit; qN += 1; } const int k = ++l->p.seen[c]; if (k <= RK) { kOk[k] += hit; kN[k] += 1; } }
      if (t % SHARE == SHARE - 1) blend_par(list, N);
      if (EYELIVE > 0 && (t % EYELIVE == EYELIVE - 1 || t == LIFE - 1 || (s == s0 && t == 0))) eye_live(o, L[0].b, side, alo, ahi, s, t + 1);
    }
    if (FOVEA) { printf("GAZE %d off %.2f spread %d\n", s, gazeN ? gazeOff / (double)gazeN : 0, SPREAD); gazeOff = 0; gazeN = 0; }
    if (SPREADBAR > 0 && SPREAD >= 0 && kN[2] > 0 && kOk[2] / kN[2] >= SPREADBAR) { SPREAD += 2; if (SPREAD >= (CANVAS - o->side) / 2) SPREAD = -1; }
    printf("RAISE %d right %.4f at_showing", s, ok / ((double)N * LIFE)); for (int k = 1; k <= RK; k++) printf(" %.3f", kN[k] > 0 ? kOk[k] / kN[k] : 0); if (STUDY) printf(" queries %.4f study %.4f", qN > 0 ? qOk / qN : 0, (ok - qOk) / ((double)N * LIFE - qN)); if (cur) { printf(" ways %d", W); held++; const double q = qN > 0 ? qOk / qN : 0, bar = CURF > 0 ? 1.0 / W + CURF * (1 - 1.0 / W) : CUR; if (DRAWCUR) printf(" draw %d", D); if ((W < way || (DRAWCUR && D < o->per)) && (q >= bar || (CURMAX > 0 && held >= CURMAX))) { if (W < way) W++; else D = 2 * D < o->per ? 2 * D : o->per; held = 0; } } printf("\n"); fflush(stdout);
    if (!b4_finite(L[0].b)) { fprintf(stderr, "stretch %d: not finite\n", s); return 1; }
    if (save && (s % 10 == 9 || s == S - 1)) { char tmp[1300]; snprintf(tmp, sizeof tmp, "%s.new", part); FILE *f; if (!b4_save_path(L[0].b, tmp) || rename(tmp, part) || !(f = fopen(at, "w"))) { fprintf(stderr, "cannot save %s\n", save); return 1; } fprintf(f, "%d %d %d %d %d\n", s + 1, W, held, D, SPREAD); fclose(f); if (s == S - 1 && (rename(part, save) || remove(at))) { fprintf(stderr, "cannot save %s\n", save); return 1; } } // (the mind so far is NAME.part; NAME is there only when every stretch is done)
  }
  if (MEM && L[0].m) { long c[5] = {0}; for (int i = 0; i < N; i++) for (int j = 0; j < 5; j++) c[j] += b4s_count(L[i].m, 40 + j); printf("SHOWN driven %ld written %ld failed %ld sharpened %ld doubted %ld eye_steps %ld\n", c[0], c[1], c[2], c[3], c[4], nTaught); if (MEMSAVE && !b4s_save(L[0].m, MEMSAVE)) { fprintf(stderr, "cannot save %s\n", MEMSAVE); return 1; } }
  return 0;
}
static B4 *fs_mind(const char *load, const char *set, const char *live, int ni, int way, uint32_t seed) {
  B4 *b = load ? b4_load_path(load) : mind_new(ni, way, set, seed); if (!b || b4_obs_dim(b) != ni || b4_act_dim(b) != NOUT(way)) { fprintf(stderr, "not a mind of %d senses and %d outputs\n", ni, way); exit(2); }
  if (!b4_retune(b, live)) { fprintf(stderr, "settings not read: %s\n", live); exit(2); } b4_fast_clear(b); return b;
}
static int do_fewshot(const Omni *o, int K, int lives, int way, int side, int alo, int ahi, int within, int qsame, uint32_t seed, const char *set, const char *load, const char *live, float explore) {
  const int P = PIX(side), ni = 1 + P + way + 2, nS = way * K; if (K < 1 || K >= o->per) { fprintf(stderr, "--fewshot 1..%d\n", o->per - 1); return 2; }
  double sum = 0, sum2 = 0, nsum = 0, nsum2 = 0, stud = 0;
  #pragma omp parallel reduction(+:sum, sum2, nsum, nsum2, stud)
  { B4 *master = fs_mind(load, set, live, ni, way, rng_mix(seed, 9u)), *b = fs_mind(load, set, live, ni, way, rng_mix(seed, 9u)), *q = fs_mind(load, set, live, ni, way, rng_mix(seed, 9u));
    float *x = malloc(sizeof(float) * (size_t)ni), *S = malloc(sizeof(float) * (size_t)(nS * P)), *qx = malloc(sizeof(float) * (size_t)P), *key = malloc(sizeof(float) * (size_t)(b4_eye_dim(master) + 1)); B4S *m = MEM ? mem_new(master, P, rng_mix(seed, 11u)) : NULL; char mp[256]; snprintf(mp, sizeof mp, "/dev/shm/b4omni_%d_%d.b4s", (int)getpid(), omp_get_thread_num()); int *sc = malloc(sizeof(int) * (size_t)nS), *se = malloc(sizeof(int) * (size_t)nS);
    #pragma omp for schedule(static)
    for (int L = 0; L < lives; L++) { Rng r = {rng_mix(seed, 31u + (uint32_t)L)}; Prob p; prob_draw(&p, o, &r, way, alo, ahi, within); if (DIAG_ONEHOT == 2) for (int j = 0; j < way; j++) p.ch[j] = j; if (RUNS > 0) for (int j = 0; j < way; j++) p.ch[j] = (L % RUNS) * way + j; /* (--runs N, paper E8: Lake's one-shot runs; life L is run L mod N, its way characters in file order; labels still drawn as above) */
      int perm[64][32]; for (int c = 0; c < way; c++) { for (int j = 0; j < o->per; j++) perm[c][j] = j; for (int j = o->per - 1; j > 0; j--) { const int z = rng_int(&r, j + 1), t = perm[c][j]; perm[c][j] = perm[c][z]; perm[c][z] = t; } } if (RUNS > 0) for (int c = 0; c < way; c++) { perm[c][0] = 0; perm[c][1] = 1; } /* (--runs: drawing 0 is the run's training image, drawing 1 its test image) */
      for (int j = 0; j < nS; j++) { sc[j] = j % way; se[j] = perm[j % way][j / way]; } for (int j = nS - 1; j > 0; j--) { const int z = rng_int(&r, j + 1), t = sc[j], u = se[j]; sc[j] = sc[z]; se[j] = se[z]; sc[z] = t; se[z] = u; }
      b4_copy(b, master); b->rng.s = rng_mix(seed, 70000u + (uint32_t)L); b4_set_explore(b, explore); int prevLab = -1, prevOk = 0, sOk = 0; if (m) { if (MEMRESET) b4s_forget(m); /* (--memreset 0 in the read; s.6h) the memory is kept from one life's problem to the next within a thread: old problems' entries stay, with other characters on the same label places */ m->r.s = rng_mix(seed, 80000u + (uint32_t)L); }
      for (int j = 0; j < nS; j++) { int pl[2]; place(o, &r, pl); senses(o, x, ni, P, way, side, p.ch[sc[j]], se[j], WITH ? p.lab[sc[j]] : prevLab, prevLab >= 0 ? prevOk : -1, pl);
        float rw = prevLab >= 0 && prevOk ? 1.f : 0.f; look(o, b, x, way, p.ch[sc[j]], se[j], pl, &rw, &r); memcpy(S + (size_t)j * P, x + 1, sizeof(float) * (size_t)P); const int pick = pick_of(m ? mem_step(m, b, x, way, rw, key, 1, WITH ? -1 : prevLab) : b4_step(b, x, rw, 0), way); prevLab = p.lab[sc[j]]; prevOk = pick == prevLab; sOk += prevOk; }
      int ok = 0, nok = 0; if (m && !WITH) b4s_shown(m, NULL, prevLab, 1.f); /* the last study label comes with the first query */ if (m && !b4s_save(m, mp)) { fprintf(stderr, "cannot write %s\n", mp); exit(1); } // each query asks the library as it stood after study
      for (int c = 0; c < way; c++) { const int ex = qsame ? perm[c][0] : perm[c][K]; int pl[2]; place(o, &r, pl); senses(o, x, ni, P, way, side, p.ch[c], ex, WITH ? -1 : prevLab, prevLab >= 0 ? prevOk : -1, pl);
        b4_copy(q, b); q->rng.s = b->rng.s; b4_set_explore(q, 0); float qrw = prevOk ? 1.f : 0.f; look(o, q, x, way, p.ch[c], ex, pl, &qrw, &r); memcpy(qx, x + 1, sizeof(float) * (size_t)P); if (m) { B4S *mq = b4s_load(mp); if (!mq) { fprintf(stderr, "cannot read %s\n", mp); exit(1); } ok += pick_of(mem_step(mq, q, x, way, qrw, key, 0, -1), way) == p.lab[c]; b4s_free(mq); } else ok += pick_of(b4_step(q, x, qrw, 0), way) == p.lab[c];
        int best = 0; float bd = 1e30f; for (int j = 0; j < nS; j++) { float d = 0; const float *sj = S + (size_t)j * P; for (int z = 0; z < P; z++) { const float e = sj[z] - qx[z]; d += e * e; } if (d < bd) { bd = d; best = j; } } nok += sc[best] == c; }
      const double a = (double)ok / way, na = (double)nok / way; sum += a; sum2 += a * a; nsum += na; nsum2 += na * na; stud += (double)sOk / nS; }
    if (m) { b4s_free(m); remove(mp); } free(key); b4_free(master); b4_free(b); b4_free(q); free(x); free(S); free(qx); free(sc); free(se); }
  const double m = sum / lives, nm = nsum / lives, sd = lives > 1 ? sqrt((sum2 / lives - m * m > 0 ? sum2 / lives - m * m : 0) / (lives - 1)) : 0, nsd = lives > 1 ? sqrt((nsum2 / lives - nm * nm > 0 ? nsum2 / lives - nm * nm : 0) / (lives - 1)) : 0;
  printf("FEWSHOT way %d shot %d side %d lives %d alphabets %d-%d within %d qsame %d seed %u mind %s live %s : right %.4f se %.4f  pixel_nearest %.4f se %.4f  in_study %.4f  chance %.4f\n", way, K, side, lives, alo, ahi, within, qsame, seed, load ? load : "newborn", live, m, sd, nm, nsd, stud / lives, 1.0 / way);
  if (FOVEA) printf("GAZE mode %d: on average %.2f canvas pixels from the drawing's centre over %ld looks (fovea %d numbers wide, %d canvas pixels)\n", GAZE, gazeN ? gazeOff / (double)gazeN : 0, gazeN, FOVEA, 2 * FOVEA);
  return 0;
}
// THE WRITING LESSON (rule write-1, s.11g; --write D with --raise; off by default, and with it off every mode is as it was). As a child learns
// letters by writing them freely (James and Engelhardt 2012; tracing gave no such gain), a life is shown one drawing of a character for one
// thought and then draws on a blank canvas of the picture's size (28 x 28) with its own acts for D thoughts: three outputs more, pen dx and dy
// (-1..1: a pixel or less a thought) and pen down (> 0: the move inks a 1-pixel line). While it draws, its picture places show its canvas (as
// --side x --side means: the same eye and path as a shown drawing), with three senses more: the pen's place (x, y in -1..1) and the cue "now
// write" (1); the character is not shown again. Its pen starts at the canvas's centre. After the last pen act it has one thought on its finished
// canvas: the eye's key of the canvas is compared with the keys of the problem's WAY drawings (one of each character, the shown one among them;
// squared distance, as the memory reads by likeness), and the pay, the core's usual felt reward (1 or 0, with RP / RN), is given when the nearest
// is the character shown. Nothing shapes the strokes. Each drawing is its own problem: WAY new characters of alphabets --alo .. --ahi.
// THE CHECK (never fed to the mind and never a pay): the share of the drawn ink on the shown drawing's ink (--strokes FILE: Omniglot's own pen
// strokes, background_strokes.bin, as 1-pixel lines at 28 x 28; and the picture's own ink, > 0), against the same share for a scribble of random
// acts (dx, dy uniform in -1..1, down when a uniform -1..1 is > 0) drawn from the same start beside each drawing; and that scribble's recall.
typedef struct { int nC, per; char *buf; size_t *at; } Strk;
static Strk STK; static const char *STROKES = NULL;
static int strk_load(Strk *s, const char *path, const Omni *o) { FILE *f = fopen(path, "rb"); if (!f) return 0; fseek(f, 0, SEEK_END); const long n = ftell(f); fseek(f, 0, SEEK_SET); s->buf = malloc((size_t)n); if (n < 12 || fread(s->buf, 1, (size_t)n, f) != (size_t)n) { fclose(f); return 0; } fclose(f);
  if (memcmp(s->buf, "OMS1", 4)) return 0; memcpy(&s->nC, s->buf + 4, 4); memcpy(&s->per, s->buf + 8, 4); if (s->nC != o->nC || s->per != o->per) return 0;
  const size_t nd = (size_t)s->nC * (size_t)s->per; s->at = malloc(sizeof(size_t) * nd); size_t p = 12;
  for (size_t d = 0; d < nd; d++) { int ns; if (p + 4 > (size_t)n) return 0; s->at[d] = p; memcpy(&ns, s->buf + p, 4); p += 4; for (int k = 0; k < ns; k++) { int np; if (p + 4 > (size_t)n) return 0; memcpy(&np, s->buf + p, 4); p += 4 + 12 * (size_t)np; } }
  return p == (size_t)n; }
// a drawing's strokes as 1-pixel lines on an n x n mask (n: the picture's side); the strokes are in the 105 x 105 picture's pixels
static void strk_mask(const Strk *s, int ch, int ex, int n, unsigned char *m) { memset(m, 0, (size_t)(n * n)); const char *p = s->buf + s->at[(size_t)ch * (size_t)s->per + (size_t)ex]; int ns; memcpy(&ns, p, 4); p += 4; const float sc = (float)n / 105.f;
  for (int k = 0; k < ns; k++) { int np; memcpy(&np, p, 4); p += 4; float px = 0, py = 0;
    for (int j = 0; j < np; j++) { float q[3]; memcpy(q, p + 12 * (size_t)j, 12); const float x = q[0] * sc, y = q[1] * sc; if (!j) { px = x; py = y; } const int nn = 1 + (int)(4.f * (fabsf(x - px) + fabsf(y - py)));
      for (int u = 0; u <= nn; u++) { const float t = (float)u / (float)nn; const int xi = (int)floorf(px + t * (x - px)), yi = (int)floorf(py + t * (y - py)); if (xi >= 0 && xi < n && yi >= 0 && yi < n) m[yi * n + xi] = 1; } px = x; py = y; }
    p += 12 * (size_t)np; } }
// one pen act on the n x n canvas: the pen moves by (dx, dy), each held to -1..1, and stays on the canvas; down: a 1-pixel line along the way
static void pen_move(float *pen, float dx, float dy, int down, int n, float *cv) { dx = dx < -1 ? -1 : dx > 1 ? 1 : dx; dy = dy < -1 ? -1 : dy > 1 ? 1 : dy; if (STROKE != 1.f) { dx *= STROKE; dy *= STROKE; } const float x0 = pen[0], y0 = pen[1], hi = (float)(n - 1); float x1 = x0 + dx, y1 = y0 + dy; const int ns = STROKE > 1.f ? 4 * (int)ceilf(STROKE) : 4; x1 = x1 < 0 ? 0 : x1 > hi ? hi : x1; y1 = y1 < 0 ? 0 : y1 > hi ? hi : y1;
  if (down) for (int u = 0; u <= ns; u++) { const float t = (float)u / (float)ns; const int xi = (int)lrintf(x0 + t * (x1 - x0)), yi = (int)lrintf(y0 + t * (y1 - y0)); cv[yi * n + xi] = 1; } pen[0] = x1; pen[1] = y1; }
// the senses while it writes: the canvas as side x side means, the pen's place, the cue; felt: 1 right, 0 wrong, -1 nothing
static void wsenses(const float *cv, int n, int side, int way, float *x, int ni, const float *pen, int cue, int felt, const float *model) { const int P = side * side, k = n / side; const float c0 = 0.5f * (float)(n - 1); memset(x, 0, sizeof(float) * (size_t)ni); x[0] = 1;
  for (int y = 0; y < side; y++) for (int xx = 0; xx < side; xx++) { float s = 0; for (int a = 0; a < k; a++) for (int b = 0; b < k; b++) s += cv[(y * k + a) * n + xx * k + b]; x[1 + y * side + xx] = s / (float)(k * k); }
  if (felt >= 0) x[1 + P + way + (felt ? 0 : 1)] = 1; x[1 + P + way + 2] = (pen[0] - c0) / c0; x[1 + P + way + 3] = (pen[1] - c0) / c0; x[1 + P + way + 4] = (float)cue; if (model && COPY) memcpy(x + 1 + P + way + 5, model, sizeof(float) * (size_t)P); }
static int nearest_key(const float *kd, const float *keys, int way, int nf) { int best = 0; double bd = 1e300; for (int j = 0; j < way; j++) { double d = 0; for (int i = 0; i < nf; i++) { const double e = (double)kd[i] - (double)keys[j * nf + i]; d += e * e; } if (d < bd) { bd = d; best = j; } } return best; }
// --wgraded: the pay as the recall's margin, in 0..1: 0.5 + 0.5 (d_other - d_shown) / (d_other + d_shown), d_other the nearest of the other characters' keys (0.5: as near both; over 0.5 exactly when it is recalled as the one shown)
static float key_margin(const float *kd, const float *keys, int way, int nf, int c) { double ds = 0, dob = 1e300; for (int j = 0; j < way; j++) { double d = 0; for (int i = 0; i < nf; i++) { const double e = (double)kd[i] - (double)keys[j * nf + i]; d += e * e; } d = sqrt(d); if (j == c) ds = d; else if (d < dob) dob = d; } return ds + dob > 0 ? (float)(0.5 + 0.5 * (dob - ds) / (dob + ds)) : 0.5f; }
// the check of one canvas: its inked pixels, and of them how many on the strokes' mask (m; NULL: none) and on the picture's ink (pic)
static void ink_on(const float *cv, int n, const unsigned char *m, const unsigned char *pic, double *inked, double *onS, double *onP) { int a = 0, s = 0, p = 0; for (int i = 0; i < n * n; i++) if (cv[i] > 0) { a++; s += m && m[i]; p += pic[i] > 0; } *inked = a; *onS = a ? (double)s / a : 0; *onP = a ? (double)p / a : 0; }
static float key_dist(const float *a, const float *b, int nf) { double d = 0; for (int i = 0; i < nf; i++) { const double e = (double)a[i] - (double)b[i]; d += e * e; } return (float)sqrt(d); }
typedef struct { B4 *b; Rng r, rs; int ph, c, ch[64], ex[64]; float pen[2], pen2[2], *x, *x2, *cv, *cv2, *keys, *kd, *model; unsigned char *m; B4U *nov; float *iw, *cvb, dprev, dblank; int guided; } WLife;
// the inverse model's window: what is in g (n x n, 0 / 1) round (px, py), +-INVR, as shares of its ink; 0 if no ink
static int inv_window(const float *g, int n, float px, float py, float *f) { const int W = 2 * INVR + 1, cx = (int)lrintf(px), cy = (int)lrintf(py); int c = 0;
  for (int y = 0; y < W; y++) for (int x = 0; x < W; x++) { const int gx = cx + x - INVR, gy = cy + y - INVR; const float v = gx >= 0 && gx < n && gy >= 0 && gy < n ? g[gy * n + gx] : 0.f; f[y * W + x] = v; c += v > 0; }
  if (!c) return 0; for (int i = 0; i < W * W; i++) f[i] /= (float)c; f[W * W] = 1.f; return c; }
// learn from one inked act (the canvas before it in cvb, after in cv; the pen was at px, py): the new ink round where the pen was, to (dx, dy). Returns |error| before the step (-1: no new ink)
static float inv_learn(WLife *l, int n, float px, float py, float dx, float dy) { const int W = 2 * INVR + 1, F = W * W + 1; float g[28 * 28 * 4], f[(2 * 32 + 1) * (2 * 32 + 1) + 1]; if (n * n > 28 * 28 * 4 || INVR > 32) return -1;
  for (int i = 0; i < n * n; i++) g[i] = l->cv[i] > 0 && !(l->cvb[i] > 0) ? 1.f : 0.f; if (!inv_window(g, n, px, py, f)) return -1;
  dx = dx < -1 ? -1 : dx > 1 ? 1 : dx; dy = dy < -1 ? -1 : dy > 1 ? 1 : dy; double nn = 1e-6; for (int i = 0; i < F; i++) nn += (double)f[i] * f[i]; float err = 0; const float tg[2] = {dx, dy};
  for (int q = 0; q < 2; q++) { float *w = l->iw + (size_t)q * F; double y = 0; for (int i = 0; i < F; i++) y += (double)w[i] * f[i]; const float e = tg[q] - (float)y; err += fabsf(e) / 2; const float k = (float)(0.1 / nn) * e; for (int i = 0; i < F; i++) w[i] += k * f[i]; }
  return err; }
// the map's act for the model's ink not yet on the page round the pen; 0: none in the window
static int inv_propose(const WLife *l, int n, int side, double *pv) { const int W = 2 * INVR + 1, F = W * W + 1, k = n / side; float g[28 * 28 * 4], f[(2 * 32 + 1) * (2 * 32 + 1) + 1]; if (n * n > 28 * 28 * 4 || INVR > 32) return 0;
  for (int y = 0; y < n; y++) for (int x = 0; x < n; x++) g[y * n + x] = l->model[(y / k) * side + x / k] > 0.2f && !(l->cv[y * n + x] > 0) ? 1.f : 0.f; if (!inv_window(g, n, l->pen[0], l->pen[1], f)) return 0;
  for (int q = 0; q < 2; q++) { const float *w = l->iw + (size_t)q * F; double y = 0; for (int i = 0; i < F; i++) y += (double)w[i] * f[i]; pv[q] = y < -1 ? -1 : y > 1 ? 1 : y; } return 1; }
static int do_write(const Omni *o, int S, int N, int LIFE, int SHARE, int way, int side, int alo, int ahi, uint32_t seed, const char *set, const char *load, const char *save, float explore) {
  const int P = side * side, ni = 1 + P + way + 2 + WSEN(side), n = o->side, D = WRITE; WLife *L = calloc((size_t)N, sizeof *L); B4 **list = malloc(sizeof(B4 *) * (size_t)N); int nf = 0;
  if (STROKES && !strk_load(&STK, STROKES, o)) { fprintf(stderr, "--strokes: %s is not the strokes of this file's drawings\n", STROKES); return 2; }
  for (int i = 0; i < N; i++) { WLife *l = &L[i]; l->r.s = rng_mix(seed, 77u + (uint32_t)i); l->rs.s = rng_mix(seed, 31337u + (uint32_t)i);
    if (load) { l->b = b4_load_path(load); if (!l->b || b4_obs_dim(l->b) != ni || b4_act_dim(l->b) != NOUT(way)) { fprintf(stderr, "%s is not a mind of %d senses and %d outputs\n", load, ni, NOUT(way)); return 2; } if (set) b4_retune(l->b, set); l->b->rng.s = rng_mix(seed, 5000u + (uint32_t)i); }
    else l->b = mind_new(ni, way, set, rng_mix(seed, 5000u + (uint32_t)i));
    nf = b4_eye_dim(l->b); if (nf <= 0) { fprintf(stderr, "--write: the mind needs an eye (its key)\n"); return 2; }
    b4_set_explore(l->b, explore); list[i] = l->b; l->x = malloc(sizeof(float) * (size_t)ni); l->x2 = malloc(sizeof(float) * (size_t)ni); l->cv = malloc(sizeof(float) * (size_t)(n * n)); l->cv2 = malloc(sizeof(float) * (size_t)(n * n)); l->keys = malloc(sizeof(float) * (size_t)(way * nf)); l->kd = malloc(sizeof(float) * (size_t)nf); l->m = malloc((size_t)(n * n)); l->model = malloc(sizeof(float) * (size_t)P); if (INVP > 0) { l->iw = calloc((size_t)(3 * ((2 * INVR + 1) * (2 * INVR + 1) + 1)), sizeof(float)); l->cvb = malloc(sizeof(float) * (size_t)(n * n)); } if (STAGE > 0) { B4USet us = b4u_set_default(); us.nov = SNOV; l->nov = b4u_new(1 + P + way + 5, NOUT(way), us); } }
  if (WPICS && !(WPF = fopen(WPICS, "w"))) { fprintf(stderr, "cannot write %s\n", WPICS); return 2; }
  COPYV = COPY ? D : 0; if (BORNONE && !load) for (int i = 1; i < N; i++) b4_copy(L[i].b, L[0].b);
  blend_par(list, N);
  if (COPY || WGRADED || PENCAT) printf("copy %d graded %d pencat %d\n", COPY, WGRADED, PENCAT); if (STAGE > 0 || STROKE != 1.f) printf("stage %d snov %g stroke %g\n", STAGE, SNOV, STROKE); if (WDENSE > 0 || INVP > 0) printf("wdense %g inv %g invr %d\n", WDENSE, INVP, INVR); printf("write stretches %d lives %d life %d share %d way %d side %d senses %d outputs %d pen_thoughts %d alphabets %d-%d seed %u set %s strokes %s floats %d\n", S, N, LIFE, SHARE, way, side, ni, NOUT(way), D, alo, ahi, seed, set ? set : "-", STROKES ? STROKES : "-", L[0].b->nF); fflush(stdout);
  for (int s0 = 0; s0 < STAGE + S; s0++) { const int st = s0 < STAGE, s = st ? s0 : s0 - STAGE; int npic = 0; double gN = 0, ownE = 0, ownR = 0, ieN = 0, ieS = 0, gp = 0, ep = 0, rec = 0, srec = 0, inkN = 0, onS = 0, onP = 0, sInkN = 0, sOnS = 0, sOnP = 0, pix = 0, spix = 0, dn = 0, acts = 0, spr = 0, sspr = 0;
    for (int i = 0; i < N; i++) { b4_fast_clear(L[i].b); L[i].ph = 0; }
    for (int t = 0; t < LIFE; t++) {
      #pragma omp parallel for schedule(static) reduction(+:gN, ownE, ownR, ieN, ieS, gp, ep, rec, srec, inkN, onS, onP, sInkN, sOnS, sOnP, pix, spix, dn, acts, spr, sspr)
      for (int i = 0; i < N; i++) { WLife *l = &L[i]; B4 *b = l->b; float *x = l->x;
        if (l->ph == 0) { Prob p; prob_draw(&p, o, &l->r, way, alo, ahi, 0); for (int j = 0; j < way; j++) { l->ch[j] = p.ch[j]; l->ex[j] = rng_int(&l->r, o->per); } l->c = rng_int(&l->r, way);
          for (int j = 0; j < way; j++) { memset(x, 0, sizeof(float) * (size_t)ni); x[0] = 1; omni_show(o, l->ch[j], l->ex[j], side, x + 1); b4_eye(b, x, l->keys + (size_t)j * nf); } // the memory: one drawing of each character, the shown one among them
          memset(x, 0, sizeof(float) * (size_t)ni); x[0] = 1; omni_show(o, l->ch[l->c], l->ex[l->c], side, x + 1); memcpy(l->model, x + 1, sizeof(float) * (size_t)P); memset(l->cv, 0, sizeof(float) * (size_t)(n * n)); l->pen[0] = l->pen[1] = 0.5f * (float)(n - 1);
          b4_step(b, x, 0.f, 0); l->ph = 1;
          if (WDENSE > 0 && !st) { wsenses(l->cv, n, side, way, l->x2, ni, l->pen, 1, -1, NULL); b4_eye(b, l->x2, l->kd); l->dprev = key_dist(l->kd, l->keys + (size_t)l->c * nf, nf); l->dblank = l->dprev > 1e-6f ? l->dprev : 1.f; }
          l->guided = INVP > 0 && !st && rng_next(&l->r) < INVP; gN += l->guided; }
        else if (l->ph <= D) { wsenses(l->cv, n, side, way, x, ni, l->pen, 1, -1, !st && l->ph <= COPYV ? l->model : NULL); float nv = st ? b4u_feel(l->nov, x, 0.f, 0.f) : 0.f; if (WDENSE > 0 && !st) { b4_eye(b, x, l->kd); const float d = key_dist(l->kd, l->keys + (size_t)l->c * nf, nf); nv += WDENSE * (l->dprev - d) / l->dblank; l->dprev = d; } gp += nv;
          const float *a; double pv[3]; if (l->guided && l->ph <= COPYV && inv_propose(l, n, side, pv)) { double val[64] = {0}; val[way] = pv[0]; val[way + 1] = pv[1]; val[way + 2] = 1.0; b4_feed(b, x, (double)nv, 0, 0, (double)b->explore, &b->rng, (1u << way) | (1u << (way + 1)) | (1u << (way + 2)), val); b4_run(b); a = b->k.out; } else a = b4_step(b, x, nv, 0);
          float pdx = a[way], pdy = a[way + 1]; int pdn = a[way + 2] > 0; const float ppx = l->pen[0], ppy = l->pen[1]; if (INVP > 0) memcpy(l->cvb, l->cv, sizeof(float) * (size_t)(n * n)); if (PENCAT) { static const float DX[9] = {0, 1, 0.7071f, 0, -0.7071f, -1, -0.7071f, 0, 0.7071f}, DY[9] = {0, 0, 0.7071f, 1, 0.7071f, 0, -0.7071f, -1, -0.7071f}; const int d = b4_act_choice(b, 0); pdx = DX[d]; pdy = DY[d]; pdn = b4_act_choice(b, 1) == 1; } pen_move(l->pen, pdx, pdy, pdn, n, l->cv); dn += pdn; acts += 1; l->ph++; if (INVP > 0 && pdn) { const float e = inv_learn(l, n, ppx, ppy, pdx, pdy); if (e >= 0) { ieN += 1; ieS += e; } } }
        else { wsenses(l->cv, n, side, way, x, ni, l->pen, 0, -1, NULL); b4_eye(b, x, l->kd); const int pay = nearest_key(l->kd, l->keys, way, nf) == l->c; float fpay = st ? b4u_feel(l->nov, x, 0.f, 0.f) : WGRADED ? key_margin(l->kd, l->keys, way, nf, l->c) : (float)pay; if (WDENSE > 0 && !st) fpay += WDENSE * (l->dprev - key_dist(l->kd, l->keys + (size_t)l->c * nf, nf)) / l->dblank; if (!l->guided) { ownE += 1; ownR += pay; } { const float c0 = 0.5f * (float)(n - 1); spr += hypotf(l->pen[0] - c0, l->pen[1] - c0); }
          { const unsigned char *pic = o->px + ((size_t)l->ch[l->c] * (size_t)o->per + (size_t)l->ex[l->c]) * (size_t)(n * n); if (STROKES) strk_mask(&STK, l->ch[l->c], l->ex[l->c], n, l->m); double a, bS, bP; // the check
            ink_on(l->cv, n, STROKES ? l->m : NULL, pic, &a, &bS, &bP); pix += a; if (a > 0) { inkN += 1; onS += bS; onP += bP; }
            memset(l->cv2, 0, sizeof(float) * (size_t)(n * n)); l->pen2[0] = l->pen2[1] = 0.5f * (float)(n - 1); for (int k = 0; k < D; k++) { const float dx = (float)(2 * rng_next(&l->rs) - 1), dy = (float)(2 * rng_next(&l->rs) - 1); const int down = 2 * rng_next(&l->rs) - 1 > 0; pen_move(l->pen2, dx, dy, down, n, l->cv2); }
            wsenses(l->cv2, n, side, way, l->x2, ni, l->pen2, 0, -1, NULL); b4_eye(b, l->x2, l->kd); srec += nearest_key(l->kd, l->keys, way, nf) == l->c;
            ink_on(l->cv2, n, STROKES ? l->m : NULL, pic, &a, &bS, &bP); spix += a; if (a > 0) { sInkN += 1; sOnS += bS; sOnP += bP; } { const float c0 = 0.5f * (float)(n - 1); sspr += hypotf(l->pen2[0] - c0, l->pen2[1] - c0); } }
          if (WPF && i == 0 && npic < WPICK) { // (--wpics: the model as shown in grey levels 0-9, the canvas, the strokes' mask and the random scribble, 0/1; nothing of the life is touched)
            npic++; fprintf(WPF, "PIC %s %d %d recalled %d pay %.3f pen %.1f %.1f\n", st ? "stage" : "lesson", s, npic - 1, pay, fpay, l->pen[0], l->pen[1]);
            for (int z = 0; z < P; z++) { int g = (int)(l->model[z] * 9.f + 0.5f); fputc('0' + (g < 0 ? 0 : g > 9 ? 9 : g), WPF); } fputc('\n', WPF);
            for (int z = 0; z < n * n; z++) fputc(l->cv[z] > 0 ? '1' : '0', WPF); fputc('\n', WPF); for (int z = 0; z < n * n; z++) fputc(STROKES && l->m[z] ? '1' : '0', WPF); fputc('\n', WPF);
            for (int z = 0; z < n * n; z++) fputc(l->cv2[z] > 0 ? '1' : '0', WPF); fputc('\n', WPF); }
          if (WDUMP > 0 && i == 0) { // (--wdump K, a diagnosis: life 0's first K drawings as text: the model as shown (14 x 14, '#' over 0.5), the canvas (28 x 28, '#' ink, '.' the strokes' mask not inked, '+' both), the pen's end, the pay)
            #pragma omp critical(wdump)
            { WDUMP--; printf("DRAWING recalled %d pay %.3f pen end %.1f %.1f\n", pay, fpay, l->pen[0], l->pen[1]); for (int y = 0; y < n; y++) { char line[128]; int q = 0; for (int xx = 0; xx < n; xx++) { const int ink = l->cv[y * n + xx] > 0, mk = STROKES && l->m[y * n + xx]; line[q++] = ink && mk ? '+' : ink ? '#' : mk ? '.' : ' '; } line[q++] = ' '; line[q++] = '|'; if (y < side) for (int xx = 0; xx < side; xx++) line[q++] = l->model[y * side + xx] > 0.5f ? '#' : ' '; line[q] = 0; printf("  %s\n", line); } } }
          if (!st) x[1 + P + way + (pay ? 0 : 1)] = 1; b4_step(b, x, fpay, 0); ep += 1; gp += fpay; rec += pay; l->ph = 0; } }
      if (t % SHARE == SHARE - 1) blend_par(list, N);
    }
    printf("%s %d recall %.4f scribble %.4f strokes_on %.4f scribble_on %.4f picture_on %.4f scribble_picture_on %.4f pixels %.2f scribble_pixels %.2f inked %.3f down %.3f drawings %.0f model %d pay %.4f", st ? "SCRIBBLE" : "WRITE", s, ep > 0 ? rec / ep : 0, ep > 0 ? srec / ep : 0, inkN > 0 ? onS / inkN : 0, sInkN > 0 ? sOnS / sInkN : 0, inkN > 0 ? onP / inkN : 0, sInkN > 0 ? sOnP / sInkN : 0, ep > 0 ? pix / ep : 0, ep > 0 ? spix / ep : 0, ep > 0 ? inkN / ep : 0, acts > 0 ? dn / acts : 0, ep, COPYV, ep > 0 ? gp / ep : 0); if (STAGE > 0 || STROKE != 1.f) printf(" spread %.3f scribble_spread %.3f", ep > 0 ? spr / ep : 0, ep > 0 ? sspr / ep : 0); if (WDENSE > 0 || INVP > 0) printf(" guided %.3f own_recall %.4f inv_err %.4f", ep > 0 ? gN / ep : 0, ownE > 0 ? ownR / ownE : 0, ieN > 0 ? ieS / ieN : 0); printf("\n"); fflush(stdout); if (WPF) fflush(WPF);
    if (!st && COPY && COPYV > 0 && ep > 0 && rec / ep >= 0.65) { const int fs = D / 4 > 1 ? D / 4 : 1; COPYV = COPYV > fs ? COPYV - fs : 0; } // the model fades: in view for 6 pen thoughts fewer, each time the drawings were recalled at 0.65 or more
    if (!b4_finite(L[0].b)) { fprintf(stderr, "stretch %d: not finite\n", s); return 1; }
  }
  if (save && !b4_save_path(L[0].b, save)) { fprintf(stderr, "cannot save %s\n", save); return 1; }
  return 0;
}
// --writecheck K (a diagnosis of the lesson's pay; rule write-1's learn-why, s.11h): no life and no learning. For K problems of the lesson's
// kind (WAY characters, one drawing of each, one shown), the pay's recall when the canvas holds, in place of the mind's drawing: the shown
// drawing's own strokes as 1-pixel lines (all of them; or only their first B pixels of ink, B = 24, the lesson's pen budget at a pixel a
// thought), the same thickened by a pixel each way, the picture's own ink made 0 / 1, a blank canvas, and pen_24: 24 pixels of pen travel from the centre, the moves with the pen up counted. It asks whether the pay can be won
// by any drawing a 24-thought pen could make: the strokes are read here only, never given to a mind.
static void strk_draw(const Strk *s, int ch, int ex, int n, float budget, float *cv, int travel) { const char *p = s->buf + s->at[(size_t)ch * (size_t)s->per + (size_t)ex]; int ns; memcpy(&ns, p, 4); p += 4; const float sc = (float)n / 105.f; float used = 0, qx = 0.5f * (float)(n - 1), qy = qx; // travel 1: the pen begins at the centre, and its moves with the pen up (to each stroke) take the budget too
  for (int k = 0; k < ns; k++) { int np; memcpy(&np, p, 4); p += 4; float px = 0, py = 0;
    for (int j = 0; j < np; j++) { float q[3]; memcpy(q, p + 12 * (size_t)j, 12); const float x = q[0] * sc, y = q[1] * sc; if (!j) { px = x; py = y; if (travel) { used += sqrtf((x - qx) * (x - qx) + (y - qy) * (y - qy)); if (used >= budget) return; } } float len = sqrtf((x - px) * (x - px) + (y - py) * (y - py)), x1 = x, y1 = y;
      if (budget > 0 && used + len > budget) { const float f = len > 0 ? (budget - used) / len : 0; x1 = px + f * (x - px); y1 = py + f * (y - py); len = budget - used; }
      const int nn = 1 + (int)(4.f * (fabsf(x1 - px) + fabsf(y1 - py))); for (int u = 0; u <= nn; u++) { const float t = (float)u / (float)nn; const int xi = (int)floorf(px + t * (x1 - px)), yi = (int)floorf(py + t * (y1 - py)); if (xi >= 0 && xi < n && yi >= 0 && yi < n) cv[yi * n + xi] = 1; }
      used += len; if (budget > 0 && used >= budget) return; px = x; py = y; qx = x; qy = y; }
    p += 12 * (size_t)np; } }
static void thicken(const float *a, int n, float *b) { for (int y = 0; y < n; y++) for (int x = 0; x < n; x++) { float v = 0; for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) { const int yy = y + dy, xx = x + dx; if (yy >= 0 && yy < n && xx >= 0 && xx < n && a[yy * n + xx] > 0) v = 1; } b[y * n + x] = v; } }
static float strk_len(const Strk *s, int ch, int ex, int n) { const char *p = s->buf + s->at[(size_t)ch * (size_t)s->per + (size_t)ex]; int ns; memcpy(&ns, p, 4); p += 4; const float sc = (float)n / 105.f; float tot = 0;
  for (int k = 0; k < ns; k++) { int np; memcpy(&np, p, 4); p += 4; float px = 0, py = 0; for (int j = 0; j < np; j++) { float q[3]; memcpy(q, p + 12 * (size_t)j, 12); const float x = q[0] * sc, y = q[1] * sc; if (j) tot += sqrtf((x - px) * (x - px) + (y - py) * (y - py)); px = x; py = y; } p += 12 * (size_t)np; } return tot; }
static const unsigned char *watch_frame(const unsigned char *pic, int n, int ch, int ex, float frac, unsigned char *q) { float cv[64 * 64], c2[64 * 64]; memset(cv, 0, sizeof(float) * (size_t)(n * n)); const float tot = strk_len(&STK, ch, ex, n), bud = frac * tot;
  strk_draw(&STK, ch, ex, n, frac >= 1.f ? -1.f : bud > 0.5f ? bud : 0.5f, cv, 0); thicken(cv, n, c2); thicken(c2, n, cv); for (int i = 0; i < n * n; i++) q[i] = cv[i] > 0 ? pic[i] : 0; return q; }
// rule write-1f step 0 (s.11o): two scripted pens of the lesson's size (A acts from the centre, each up to R px a side, up or down; a pen-up move is
// an act). copier_eye: targets from the picture alone (never the strokes): the pen-down move that covers most model ink the page lacks (ink
// within a pixel of the line, less the line's pixels off the model); if none gains, pen up toward the nearest model ink still lacking.
// copier_demo: targets from the teacher's demo: pen up to where each stroke begins, then pen-down chords along the teacher's path, in order.
static void copier_eye(const unsigned char *pic, int n, float *cv, int A, int R) { const float c0 = 0.5f * (float)(n - 1); float pen[2] = {c0, c0}; unsigned char need[64 * 64]; int ln[64 * 64], cs[64 * 64]; memset(ln, 0, sizeof ln); memset(cs, 0, sizeof cs); int sid = 0;
  for (int a = 0; a < A; a++) { int any = 0; for (int y = 0; y < n; y++) for (int x = 0; x < n; x++) { int nd = pic[y * n + x] > 0; for (int dy = -1; nd && dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) { const int yy = y + dy, xx = x + dx; if (yy >= 0 && yy < n && xx >= 0 && xx < n && cv[yy * n + xx] > 0) nd = 0; } need[y * n + x] = (unsigned char)nd; any += nd; } if (!any) return;
    int best = 0, bx = 0, by = 0; for (int ey = -R; ey <= R; ey++) for (int ex = -R; ex <= R; ex++) { if (!ex && !ey) continue; const float tx = pen[0] + (float)ex, ty = pen[1] + (float)ey; if (tx < 0 || ty < 0 || tx > (float)(n - 1) || ty > (float)(n - 1)) continue; int sc = 0; sid++; const int ns = 4 * R;
        for (int u = 0; u <= ns; u++) { const float t = (float)u / (float)ns; const int xi = (int)lrintf(pen[0] + t * (tx - pen[0])), yi = (int)lrintf(pen[1] + t * (ty - pen[1])); if (ln[yi * n + xi] == sid) continue; ln[yi * n + xi] = sid; if (pic[yi * n + xi] == 0) sc--;
          for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) { const int yy = yi + dy, xx = xi + dx; if (yy >= 0 && yy < n && xx >= 0 && xx < n && need[yy * n + xx] && cs[yy * n + xx] != sid) { cs[yy * n + xx] = sid; sc++; } } }
        if (sc > best) { best = sc; bx = ex; by = ey; } }
    const float keep = STROKE; STROKE = (float)R; if (best > 0) pen_move(pen, (float)bx / (float)R, (float)by / (float)R, 1, n, cv);
    else { double bd = 1e300; int tx = 0, ty = 0; for (int y = 0; y < n; y++) for (int x = 0; x < n; x++) if (need[y * n + x]) { const double d = ((double)x - pen[0]) * ((double)x - pen[0]) + ((double)y - pen[1]) * ((double)y - pen[1]); if (d < bd) { bd = d; tx = x; ty = y; } } pen_move(pen, ((float)tx - pen[0]) / (float)R, ((float)ty - pen[1]) / (float)R, 0, n, cv); } STROKE = keep; } }
static void copier_demo(const Strk *s, int ch, int ex, int n, float *cv, int A, int R) { const char *p = s->buf + s->at[(size_t)ch * (size_t)s->per + (size_t)ex]; int ns; memcpy(&ns, p, 4); p += 4; const float sc = (float)n / 105.f, c0 = 0.5f * (float)(n - 1), hi = (float)(n - 1); float pen[2] = {c0, c0}; int a = 0; const float keep = STROKE; STROKE = (float)R; enum { MP = 8192 }; static __thread float fx[MP], fy[MP];
  for (int k = 0; k < ns && a < A; k++) { int np; memcpy(&np, p, 4); p += 4; int m = 0; float px = 0, py = 0;
    for (int j = 0; j < np; j++) { float q[3]; memcpy(q, p + 12 * (size_t)j, 12); float x = q[0] * sc, y = q[1] * sc; x = x < 0 ? 0 : x > hi ? hi : x; y = y < 0 ? 0 : y > hi ? hi : y; if (!j) { if (m < MP) { fx[m] = x; fy[m] = y; m++; } } else { const int nn = 1 + (int)(4.f * (fabsf(x - px) + fabsf(y - py))); for (int u = 1; u <= nn && m < MP; u++) { const float t = (float)u / (float)nn; fx[m] = px + t * (x - px); fy[m] = py + t * (y - py); m++; } } px = x; py = y; }
    p += 12 * (size_t)np; if (!m) continue;
    while (a < A && (fabsf(fx[0] - pen[0]) > 0.5f || fabsf(fy[0] - pen[1]) > 0.5f)) { pen_move(pen, (fx[0] - pen[0]) / (float)R, (fy[0] - pen[1]) / (float)R, 0, n, cv); a++; }
    int at = 0; while (a < A && at < m - 1) { int to = at; while (to + 1 < m && fabsf(fx[to + 1] - pen[0]) <= (float)R && fabsf(fy[to + 1] - pen[1]) <= (float)R) to++; if (to == at) to = at + 1; pen_move(pen, (fx[to] - pen[0]) / (float)R, (fy[to] - pen[1]) / (float)R, 1, n, cv); a++; at = to; }
    if (m == 1 && a < A) { pen_move(pen, 0, 0, 1, n, cv); a++; } }
  STROKE = keep; }
static int do_writecheck(const Omni *o, int K, int way, int side, int alo, int ahi, uint32_t seed, const char *load) {
  const int P = side * side, ni = 1 + P + way + 2 + WSEN(side), n = o->side; if (!STROKES || !strk_load(&STK, STROKES, o)) { fprintf(stderr, "--writecheck needs --strokes\n"); return 2; }
  B4 *b = load ? b4_load_path(load) : NULL; if (!b || b4_obs_dim(b) != ni || b4_eye_dim(b) <= 0) { fprintf(stderr, "--writecheck: --load a mind of %d senses with an eye\n", ni); return 2; }
  const int nf = b4_eye_dim(b), NM = 10; const char *name[10] = {"strokes_all", "strokes_24px", "strokes_48px", "thick_all", "thick_24px", "picture_01", "blank", "pen_24", "copier_eye", "copier_demo"}; double ok[10] = {0}, ink[10] = {0};
  float *x = malloc(sizeof(float) * (size_t)ni), *keys = malloc(sizeof(float) * (size_t)(way * nf)), *kd = malloc(sizeof(float) * (size_t)nf), *cv = malloc(sizeof(float) * (size_t)(n * n)), *cv2 = malloc(sizeof(float) * (size_t)(n * n)); const float pen[2] = {0.5f * (float)(n - 1), 0.5f * (float)(n - 1)};
  Rng r = {rng_mix(seed, 4242u)}; double len = 0;
  for (int q = 0; q < K; q++) { Prob p; prob_draw(&p, o, &r, way, alo, ahi, 0); int ex[64]; for (int j = 0; j < way; j++) ex[j] = rng_int(&r, o->per); const int c = rng_int(&r, way);
    for (int j = 0; j < way; j++) { memset(x, 0, sizeof(float) * (size_t)ni); x[0] = 1; omni_show(o, p.ch[j], ex[j], side, x + 1); b4_eye(b, x, keys + (size_t)j * nf); }
    { memset(cv, 0, sizeof(float) * (size_t)(n * n)); strk_draw(&STK, p.ch[c], ex[c], n, 1e9f, cv, 0); double a = 0; for (int i = 0; i < n * n; i++) a += cv[i]; len += a; }
    for (int m = 0; m < NM; m++) { memset(cv, 0, sizeof(float) * (size_t)(n * n));
      if (m == 0 || m == 3) strk_draw(&STK, p.ch[c], ex[c], n, -1, cv, 0); else if (m == 1 || m == 4) strk_draw(&STK, p.ch[c], ex[c], n, 24, cv, 0); else if (m == 2) strk_draw(&STK, p.ch[c], ex[c], n, 48, cv, 0); else if (m == 7) strk_draw(&STK, p.ch[c], ex[c], n, 24, cv, 1);
      else if (m == 5) { const unsigned char *pic = o->px + ((size_t)p.ch[c] * (size_t)o->per + (size_t)ex[c]) * (size_t)(n * n); for (int i = 0; i < n * n; i++) cv[i] = pic[i] > 0; }
      else if (m == 8) copier_eye(o->px + ((size_t)p.ch[c] * (size_t)o->per + (size_t)ex[c]) * (size_t)(n * n), n, cv, 8, 8); else if (m == 9) copier_demo(&STK, p.ch[c], ex[c], n, cv, 8, 8);
      if (m == 3 || m == 4) { thicken(cv, n, cv2); memcpy(cv, cv2, sizeof(float) * (size_t)(n * n)); }
      double a = 0; for (int i = 0; i < n * n; i++) a += cv[i] > 0; ink[m] += a;
      wsenses(cv, n, side, way, x, ni, pen, 0, -1, NULL); b4_eye(b, x, kd); ok[m] += nearest_key(kd, keys, way, nf) == c; } }
  printf("WRITECHECK way %d problems %d alphabets %d-%d seed %u mind %s: the strokes of a drawing are %.1f pixels of 1-pixel line on average\n", way, K, alo, ahi, seed, load, len / K);
  for (int m = 0; m < NM; m++) printf("WRITECHECK %-13s recall %.4f  inked pixels %.1f\n", name[m], ok[m] / K, ink[m] / K);
  return 0; }
#define NK 10
int main(int argc, char **argv) {
  if (argc < 2) { fprintf(stderr, "usage: b4_omni FILE.bin [--way N] [--side 14|28|7] [--trials M] [--pool 15] [--lives L] [--seed S] [--set ...] [--ctl 0|1|2] [--within 0|1] [--load mind.b4]\n"); return 2; }
  int way = 5, side = 14, trials = 2000, pool = 15, lives = 4, ctl = 0, within = 0; uint32_t seed = 1; const char *set = NULL, *load = NULL; float explore = 0.25f;
  int raise = 0, writecheck = 0, fewshot = 0, nL = 128, LIFE = 3000, SHARE = 4, PROB = 50, alo = 0, ahi = -1, qsame = 0; const char *save = NULL, *live = "frz=1,lr=0.0003,fastF=3", *newborn = NULL, *eyefrom = NULL;
  for (int i = 2; i + 1 < argc; i += 2) { const char *a = argv[i], *v = argv[i + 1];
    if (!strcmp(a, "--way")) way = atoi(v); else if (!strcmp(a, "--side")) side = atoi(v); else if (!strcmp(a, "--trials")) trials = atoi(v); else if (!strcmp(a, "--pool")) pool = atoi(v);
    else if (!strcmp(a, "--lives")) lives = atoi(v); else if (!strcmp(a, "--seed")) seed = (uint32_t)atol(v); else if (!strcmp(a, "--set")) set = v; else if (!strcmp(a, "--ctl")) ctl = atoi(v);
    else if (!strcmp(a, "--runs")) RUNS = atoi(v); else if (!strcmp(a, "--within")) within = atoi(v); else if (!strcmp(a, "--load")) load = v; else if (!strcmp(a, "--explore")) explore = (float)atof(v);
    else if (!strcmp(a, "--fixed")) DIAG_FIXED = atoi(v); else if (!strcmp(a, "--onehot")) DIAG_ONEHOT = atoi(v);
    else if (!strcmp(a, "--study")) STUDY = atoi(v); else if (!strcmp(a, "--cur")) CUR = (float)atof(v); else if (!strcmp(a, "--curany")) CURANY = atoi(v); else if (!strcmp(a, "--curf")) CURF = (float)atof(v); else if (!strcmp(a, "--curmax")) CURMAX = atoi(v); else if (!strcmp(a, "--draw")) DRAW = atoi(v); else if (!strcmp(a, "--drawcur")) DRAWCUR = atoi(v); else if (!strcmp(a, "--with")) WITH = atoi(v);
    else if (!strcmp(a, "--canvas")) CANVAS = atoi(v); else if (!strcmp(a, "--fovea")) FOVEA = atoi(v); else if (!strcmp(a, "--gaze")) GAZE = atoi(v); else if (!strcmp(a, "--gazegrid")) GRID = atoi(v); else if (!strcmp(a, "--gazeforce")) FORCE = atoi(v); else if (!strcmp(a, "--spreadbar")) SPREADBAR = (float)atof(v); else if (!strcmp(a, "--eyelive")) EYELIVE = atoi(v); else if (!strcmp(a, "--gwatch")) GWATCH = (float)atof(v); else if (!strcmp(a, "--vary")) VARY = (float)atof(v); else if (!strcmp(a, "--glances")) GLANCES = atoi(v); else if (!strcmp(a, "--gstep")) GSTEP = atoi(v); else if (!strcmp(a, "--withinf")) WITHINF = (float)atof(v); else if (!strcmp(a, "--bornone")) BORNONE = atoi(v); else if (!strcmp(a, "--eyeteach")) EYETEACH = (float)atof(v); else if (!strcmp(a, "--eyefail")) EYEFAIL = atoi(v); else if (!strcmp(a, "--newborn")) newborn = v; else if (!strcmp(a, "--eyefrom")) eyefrom = v; else if (!strcmp(a, "--mem")) MEM = v; else if (!strcmp(a, "--memsave")) MEMSAVE = v; else if (!strcmp(a, "--memload")) MEMLOAD = v; else if (!strcmp(a, "--memreset")) MEMRESET = atoi(v); else if (!strcmp(a, "--raise")) raise = atoi(v); else if (!strcmp(a, "--fewshot")) fewshot = atoi(v); else if (!strcmp(a, "--n")) nL = atoi(v); else if (!strcmp(a, "--life")) LIFE = atoi(v); else if (!strcmp(a, "--share")) SHARE = atoi(v);
    else if (!strcmp(a, "--prob")) PROB = atoi(v); else if (!strcmp(a, "--alo")) alo = atoi(v); else if (!strcmp(a, "--ahi")) ahi = atoi(v); else if (!strcmp(a, "--qsame")) qsame = atoi(v); else if (!strcmp(a, "--save")) save = v; else if (!strcmp(a, "--live")) live = v; else if (!strcmp(a, "--watch")) WATCH = (float)atof(v); else if (!strcmp(a, "--write")) WRITE = atoi(v); else if (!strcmp(a, "--writecheck")) writecheck = atoi(v); else if (!strcmp(a, "--copy")) COPY = atoi(v); else if (!strcmp(a, "--wgraded")) WGRADED = atoi(v); else if (!strcmp(a, "--pencat")) PENCAT = atoi(v); else if (!strcmp(a, "--wdump")) WDUMP = atoi(v); else if (!strcmp(a, "--strokes")) STROKES = v; else if (!strcmp(a, "--stage")) STAGE = atoi(v); else if (!strcmp(a, "--snov")) SNOV = (float)atof(v); else if (!strcmp(a, "--stroke")) STROKE = (float)atof(v); else if (!strcmp(a, "--wpics")) WPICS = v; else if (!strcmp(a, "--wpick")) WPICK = atoi(v); else if (!strcmp(a, "--wdense")) WDENSE = (float)atof(v); else if (!strcmp(a, "--inv")) INVP = (float)atof(v); else if (!strcmp(a, "--invr")) INVR = atoi(v); else { fprintf(stderr, "unknown %s\n", a); return 2; } }
  Omni o; if (!omni_load(&o, argv[1])) { fprintf(stderr, "cannot read %s (native/image/omniglot_prep.py makes it)\n", argv[1]); return 2; }
  if (side != 28 && side != 14 && side != 7) { fprintf(stderr, "--side 28, 14 or 7\n"); return 2; }
  if (CANVAS && (CANVAS < o.side || CANVAS % 7 || CANVAS % side || (FOVEA && 2 * FOVEA > CANVAS))) { fprintf(stderr, "--canvas: a multiple of 7 and of --side, at least the drawing's side and twice --fovea\n"); return 2; } if ((FOVEA && !CANVAS) || (GAZE && !FOVEA)) { fprintf(stderr, "--fovea needs --canvas, --gaze needs --fovea\n"); return 2; }
  if (way < 2 || way > 64 || pool < 1 || pool > o.per) { fprintf(stderr, "--way 2..64, --pool 1..%d\n", o.per); return 2; }
  if (ahi < 0 || ahi >= o.nA) ahi = o.nA - 1; if (alo < 0 || alo > ahi) alo = 0;
  if (WRITE && (CANVAS || FOVEA || MEM || (side * 2 != o.side && side != o.side))) { fprintf(stderr, "--write: no --canvas, --fovea or --mem; --side 28 or 14\n"); return 2; }
  if (newborn) { B4 *b = fs_mind(NULL, set, live, 1 + PIX(side) + way + 2 + WSEN(side), way, rng_mix(seed, 9u));
    if (eyefrom) { B4 *e = b4_load_path(eyefrom); if (!e) { fprintf(stderr, "--eyefrom: cannot read %s\n", eyefrom); return 2; } // (--eyefrom FILE, with --newborn; rule image-eval) the newborn takes FILE's eye (b4_eye_copy: every layer's filters and biases, nothing else). For a read at another --way or picture size (a mind's senses and outputs are counted with them; the eye is not)
      if (!b4_eye_copy(b, e)) { fprintf(stderr, "--eyefrom: %s has no eye of these numbers of filters\n", eyefrom); return 2; } b4_free(e); }
    const int ok = b4_save_path(b, newborn); b4_free(b); if (!ok) fprintf(stderr, "cannot write %s\n", newborn); return ok ? 0 : 1; }
  if (GLANCES < 0) GLANCES = fewshot > 0 && raise <= 0 ? 5 : 1; // the standard read (above)
  RAISING = raise > 0; if (raise > 0 && SPREADBAR > 0 && CANVAS) SPREAD = 0;
  if (WRITE && INVP > 0 && (PENCAT || !COPY || INVR < 1 || INVR > 32)) { fprintf(stderr, "--inv: with --copy 1, no --pencat, --invr 1..32\n"); return 2; }
  if (WATCH > 0) { if (!raise || WRITE || !STROKES || o.side > 64 || !strk_load(&STK, STROKES, &o)) { fprintf(stderr, "--watch: with --raise and --strokes FILE (the strokes of this file's drawings), not with --write\n"); return 2; }
    if (WDUMP > 0) { float *x = malloc(sizeof(float) * (size_t)(side * side)); for (int c = 0; c < WDUMP; c++) { const int ch = (c * 37) % o.nC; for (int f = 1; f <= 4; f++) { TL_WF = 0.25f * (float)f; omni_show(&o, ch, 0, side, x); TL_WF = 0; printf("WATCH character %d drawing 0 share %.2f\n", ch, 0.25 * f); for (int y = 0; y < side; y++) { for (int xx = 0; xx < side; xx++) putchar(x[y * side + xx] > 0.5f ? '#' : x[y * side + xx] > 0.1f ? '+' : '.'); putchar('\n'); } } } return 0; } }
  if (WRITE && writecheck > 0) return do_writecheck(&o, writecheck, way, side, alo, ahi, seed, load);
  if (WRITE) { if (raise <= 0) { fprintf(stderr, "--write goes with --raise\n"); return 2; } return do_write(&o, raise, nL, LIFE, SHARE < 1 ? 1 : SHARE, way, side, alo, ahi, seed, set, load, save, explore); }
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
