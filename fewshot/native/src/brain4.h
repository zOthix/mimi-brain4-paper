// Brain v4 (2026-11-13; native/findings/brain_v4.md): a brain that learns by gradients, within its own life and from nothing but its own
// life. The user lifted the physics-only rule for brains that day: backpropagation and modern methods are allowed. What stays: a body
// learns only from what it senses and feels (its felt relief and pain, and its error predicting its own senses); nothing gives it a goal
// or a score, and no weights pass between bodies.
// The net: the senses and its last act feed a recurrent core (a gated recurrent unit, H wide); from the core's state come its act (the
// mean of each output; what it does is that plus its exploration's noise, squashed), a value (what it expects to feel from here on) and
// a prediction of how each sense changes by the next thought. Senses also reach the outputs and the value directly (a newborn's reflexes
// sit there: its DNA's own sense-to-output links). Each thought it takes one step down the gradient over the window of its last T
// thoughts, by backpropagation through time (brain4_kern.h, where the same code runs on the CPU and the GPU and gives the same bits).
#ifndef GOD_BRAIN4_H
#define GOD_BRAIN4_H
// This header and brain4.c, brain4_kern.h, rng.h (with native/cuda/brain4_cuda.cu for the GPU) are the whole of it: a learner for any
// project, with nothing of the game in it. Built on its own it is libbrain4 (native/CMakeLists.txt); python/brain4.py wraps it;
// native/examples/b4_bandit.c and python/example_bandit.py use it with no game at all. The game's side is brain4_game.h.
// The simple way in (one brain, the CPU):
//   B4 *b = b4_create(obs_dim, act_dim, "H=64,lr=0.0003" or NULL, seed);
//   const float *act = b4_step(b, obs, reward_for_the_last_act, done);   // act_dim numbers in -1..1 (NULL after done: start the next episode with done 0)
//   b4_save_path(b, "mind.b4"); b = b4_load_path("mind.b4"); b4_free(b);
// An environment in the usual shape (reset, step) is a B4Env, and b4_env_run lives a brain in one.
// Many brains at once (the GPU): b4_gpu_load(NULL), then for each b4_feed(...), then b4_gpu_run(list, n), then read b4_out of each.
// Acts are continuous. For a choice among n, give it n outputs and take the largest (b4_choice). Any other feedback it should learn
// from (a second reward channel, a teacher's signal) goes in among its senses: it predicts every sense, so it learns from them all.
#include <stddef.h>
#include <stdio.h>
#include "rng.h"
#include "brain4_kern.h"
#define B4_SET_DEFAULT {.H = 64, .T = 48, .every = 4, .lr = 0.0003f, .gamma = 0.98f, .lam = 0.97f, .clip = 0.3f, .fast = 30.f, .ar = 1.f, .noise = 2.f, .cVal = 0.5f, .cPred = 0.5f, .cMu = 0.001f, .gclip = 1.0f, .Z = 32, .plan = 1, .depth = 1, .ep = 0, .epK = 1.f, .epSal = 1.f, .epKx = 4.f, .epKa = 2.f, .unc = 0.f, .cUnc = 0.5f, .fastF = 3.f, .slowK = 0.3f, .cons = 2.f, .kap = 0.002f, .fdec = 0.f, .trustK = 2.f, .cRew = 0.5f, .fastM = 1.f, .prune = 0, .prM = 0.1f, .grG = 1.f, .dens0 = 1.f, .wsc = 1.f, .H0 = 0, .ngen = 0, .ngErr = 0.5f, .ent = 0.02f, .ext = 6.f, .ni = 0, .no = 0, .frz = 0, .ex = 1, .exGrow = 1, .exHold = 48, .exZ = 2.f, .exZnew = 2.5f, .disO = 0.f, .qT = 0, .rec = 0, .recZ = 4.f, .recNew = 6.f, .recLr = 0.05f, .recS = 0.25f, .recHys = 0.f, .recMerge = 0, .exShare = 0, .tr = 0, .trD = 0.7f, .nx = 0, .recCons = 0.f, .fg = 0, .fgP = 3, .fgPmax = 24, .fgZ = 0.f, .sit = 0, .sitZ = 12.f, .sitCopy = 1, .exWhole = 0, .thaw = 0, .thawK = 1.f, .sil = 0, .silP = 0.25f, .silW = 0.5f, .silV = 0.1f, .silD = 0.03f, .cat = 0, .catT = 1.f, .catO = 0.05f, .catX = 2.f, .eye = 0, .eye2 = 0, .eyeW = 0, .eyeH = 0, .eyeAt = 0, .eyeK = 1.f, .eyeFl = 0, .dclip = 3.f, /* method marks, off: crOwn; crUse, crRev; the credit fix ON since 2026-11-25 (rule credit-port1, native/findings/brain_v4_credit_port.md): crCause 1, crCm 2 (crCause=0 gives the old bits) */ .crOwn = 0, .crUse = 0.f, .crRev = 0.f, .crCause = 1.f, .crCm = 2} // every setting's usual value, in B4Set's order (brain4_kern.h). From the credit agent's work (native/findings/brain_v4.md, "Credit horizon"): a window of 48 thoughts learned from every 4th thought, returns that look further (gamma 0.98, lam 0.97), and a fast set of direct links at 3 times the step over a slow set at 0.3
#define B4_DISC_MAX 16
typedef struct B4 { B4Set set, base; B4K k; float *blk; int nF; float pendR; int slot, onGpu; Rng rng; float explore, *inKeep; int nCont, nDisc, disc[B4_DISC_MAX]; float *eyeMV; long eyeT; /* (b4_eye_learn) its step's two moments for the eye's filters, and its steps */ } B4; // nCont, nDisc, disc: its action spec (b4_create_spec): so many continuous outputs first, then a group of outputs for each choice // rng, explore: its own draws and how widely it explores, for b4_step (b4_feed takes the caller's) // blk: its whole mind, nF floats; pendR: what its last act brought, until its next thought; base: the settings it was made with, before its DNA's learning genes scaled them into set (brain.c brain_v4_genes); slot: its place on the GPU (-1: none); onGpu: the GPU has its newest mind
B4Set b4_set_default(void);
int b4_set_parse(B4Set *s, const char *text); // "H=64,T=32,lr=0.003,..." (GOD_B4, TB's B4); returns 0 on a key it doesn't know (a setting removed in the 2026-11-25 cleanup is taken, and ignored, only at its old usual value: native/findings/brain_v4_clean.md)
int b4_set_text(const B4Set *s, char *out, int n); // every setting as "key=value,..." (b4_set_parse reads it back); returns the length it needed
const char *b4_recommended(void); // the recommended way to live for a raised mind (the D way: evolved steps, exWhole, self-imitation in life, thaw=8): brain4_recommended.h, the one copy
const char *b4_recommended_steps(void); // the D way's evolved steps alone (GDB of tools/meta4-ways.sh), for recipes that add their own parts
size_t b4_floats(B4Set s);
// A newborn's net: small random weights from rng, and no act it has no output for (outOn: NO flags, or NULL for all).
B4 *b4_new(B4Set s, const uint8_t *outOn, Rng *rng);
void b4_free(B4 *b);
// One thought, in three parts so that many brains' middle parts can run together (on the GPU): what it is given, the thought, what it gives.
// mode 0: a thought; 1: an end (it takes in the last outcome, with nothing after, and learns; it does not act).
void b4_feed(B4 *b, const float *x, double reward, int term, int mode, double sigma, Rng *rng, uint32_t driveMask, const double *driveVal);
void b4_run(B4 *b); // on the CPU
static inline const float *b4_out(const B4 *b) { return b->k.out; } // the acts first (B4O_A), then B4O_V ... (brain4_kern.h; read them with a `const B4K *k = &b->k;` in scope)
int b4_finite(const B4 *b);
void b4_grad_report(const B4 *b, FILE *f, const char *tag); // a diagnosis: where the last step's gradient came from (brain4.c)
void b4_copy(B4 *to, const B4 *from); // the same mind in another body (a rebirth): everything, when the two are the same size
// The GPU (native/cuda/brain4_cuda.cu, built as libgodb4cuda.so when nvcc is there, and loaded at run time if it and a CUDA GPU are):
// many brains' thoughts in one launch, one block of threads a brain. A brain that has thought there has its mind there; b4_host brings
// it back to blk (for saving, copying, or looking at it). The GPU and the CPU give the same bits (brain4_kern.h), so which one ran a
// thought changes nothing in the world.
int b4_gpu_load(const char *path); // NULL: beside the program (or GOD_B4_CUDA); returns 1 when the GPU is ready
int b4_gpu_on(void);
void b4_gpu_run(B4 **list, int n); // each brain's thought (after b4_feed); the outputs come back into each one's out
void b4_host(B4 *b);               // its mind back in blk, if the GPU has the newer one
void b4_gpu_stats(double *thoughts, double *launches, double *ms); // since the start: thoughts the GPU ran, in how many launches, and the time they took in all (waiting included)
// The simple way in (above). b4_set_for: the usual settings for a brain of these sizes. b4_create: settings as text over those (NULL: none).
B4Set b4_set_for(int obs_dim, int act_dim);
B4 *b4_create(int obs_dim, int act_dim, const char *settings, uint32_t seed);
const float *b4_step(B4 *b, const float *obs, float reward, int done);
int b4_choice(const B4 *b, int first, int n);  // which of outputs first .. first + n - 1 is largest
int b4_obs_dim(const B4 *b); int b4_act_dim(const B4 *b);
// An outcome whose cause is known and lies back: r more for the act made `back` thoughts before the last one (1: the one before
// the last; the last act's own outcome is b4_step's reward). It is put where that act's outcome is kept in the window it learns
// over, so every learning step from now on credits that act directly. 0 if that thought has left the window (B4Set T) or back < 1.
int b4_credit(B4 *b, int back, float r);
// (B4Set crOwn) the act made `back` thoughts before the last one (0: the last) has an outcome of its own (its b4_step reward or a b4_credit):
// it is not charged for later outcomes. b4_credit marks its thought itself. 0 if crOwn is off or the thought has left the window.
int b4_mark(B4 *b, int back);
int b4_await(B4 *b, int back); // (B4Set crOwn 2) the act `back` thoughts before the last (0: the last) will be given its own outcome later (b4_credit or b4_mark): until then it takes no policy step and is not charged for what follows. 0 if crOwn < 2
// A probe's read-out (changes nothing): buf (at least 1 + B4Set T floats) gets, at every regular learning step, the window's length n and
// each window thought's advantage as the policy uses it (oldest first; the newest is the thought before the one being made). NULL: off.
void b4_dbg_ust(double *buf); // a probe's read-out on this thread (CPU): at each regular learning step, each thought once, its crCause u (computed as crCause=1 when off) by outcome size, B4K_UST_B x 10 sums (brain4_kern.h b4k_ust_add); NULL off; changes nothing
void b4_dbg_u(float *buf); // a probe's read-out: each window thought's crCause u at every regular learning step (n, then n values); NULL off
void b4_dbg_adv(float *buf);
// Imitation: on the senses x, make the act given (driveMask, driveVal, as b4_feed's) likelier by a direct step of the policy, times weight
// (in the advantage's units, 5 at most; under 0, down to -1: less likely). prevAct: what it did before (b4_act_dim floats; NULL: nothing).
// driveMask 0: no act; every choice is drawn toward even chances on x instead (what is not known there stays open).
// Not a thought of its life: its window, state, value and models are untouched. For a sleep that writes stored acts into the weights.
void b4_imitate(B4 *b, const float *x, uint32_t driveMask, const double *driveVal, const float *prevAct, double weight);
float b4_value(const B4 *b);                   // what it expects to feel from here on, against what it usually feels
float b4_surprise(const B4 *b);                // its last error predicting its senses
void b4_set_explore(B4 *b, float sigma);       // how widely b4_step's acts are drawn round what it means to do (0.25 at first; 0: none)
int b4_save_path(B4 *b, const char *path); B4 *b4_load_path(const char *path);
// An environment: reset gives the first senses; step takes the act and gives the next senses, what the act brought, and whether the
// episode is over. b4_env_run lives b in it for so many steps (episodes follow one another) and returns the mean of what it was brought.
typedef struct B4Env { int obs_dim, act_dim; void (*reset)(void *ctx, float *obs); void (*step)(void *ctx, const float *act, float *obs, float *reward, int *done); void *ctx; } B4Env;
double b4_env_run(B4 *b, const B4Env *env, long steps);
// Acts of both kinds (an action spec): n_cont continuous outputs (each -1..1), then n_disc choices, choice g among disc[g] options.
// The brain has n_cont + the sum of disc outputs; a choice is the largest of its group (b4_act_choice), which its exploration's noise
// makes a draw. With the setting cat=1 ("cat=1" in b4_create_spec's settings; B4Set cat, brain4_kern.h) a choice is drawn from the
// softmax of its group and learned as a choice: use it for any choice of more than about 4 options (a choice among 16 or 32 is
// learned with it and not without; native/findings/brain_choice.md). It is set at birth and stays the mind's own. b4_create(obs, act, ...) is the spec {obs, act, 0, NULL}.
typedef struct B4Spec { int obs_dim, n_cont, n_disc; const int *disc; } B4Spec;
B4 *b4_create_spec(const B4Spec *spec, const char *settings, uint32_t seed);
int b4_set_spec(B4 *b, int n_cont, int n_disc, const int *disc); // the same for a brain made by b4_new (before its first thought; its outputs must be as many as the spec's): 1 if taken
int b4_act_choice(const B4 *b, int g);         // after b4_step: which option of choice g it took (0 .. disc[g] - 1)
int b4_n_cont(const B4 *b); int b4_n_choices(const B4 *b); int b4_choice_size(const B4 *b, int g);
// Many brains a step (on the GPU when b4_gpu_load has found one, else the CPU; the same bits either way): brain i is given obs[i],
// reward[i], done[i] as b4_step would be; read each one's acts with b4_acts (NULL where done[i]).
void b4_step_many(B4 **list, int n, const float *const *obs, const float *reward, const int *done);
static inline const float *b4_acts(const B4 *b) { return b->k.out; }
// Many lives, one learner (meta-learning; native/findings/brain_gym.md): b4_blend makes what n brains of the same settings have
// learned slowly the same in all of them: every weight but the fast direct links, and the step's running moments, each set to its
// mean over the n. Called every few thoughts while each brain lives its own problem, the n learn as one brain would from n lives at
// once, and what stays each one's own is what adapts within a life: its state, its window, and its fast links. b4_fast_clear empties
// a brain's fast links (a new problem begins). Both work on the GPU's copies when the brains are there (the same bits as on the CPU).
void b4_blend(B4 **list, int n);
B4 *b4_load_pretrained(const char *path); // a pretrained mind to live with: loaded, its slow weights frozen (frz=1), its fast links on and empty, the usual step (the same as b4_load_path, then b4_retune(b, "frz=1,lr=0.0003,fastF=3") and b4_fast_clear)
int b4_retune(B4 *b, const char *settings); // new learning settings for a living (or loaded) brain, as text; its sizes (ni, no, H, T, Z, ep, seg, H0, ex) stay; 0 on a key it doesn't know
void b4_fast_clear(B4 *b);
// More room in a mind that is already there (a pretrained one): a new mind with room for ex experts (no fewer than it has) and sit
// situations (B4Set sit; 0: none), everything the old one keeps in its place and the new places empty, as a newborn's are. For minds
// of experts on a shared core with recognition (ex > 1, exShare, rec); NULL for others, or if ex does not divide H. The old mind is
// the caller's still. A pretrained mind made with 4 places can so live through more kinds of situation than it was made for.
B4 *b4_room(B4 *b, int ex, int sit);
// Room for self-imitation (B4Set sil) in a mind made without it: a new mind, the old one's every float in its place and room for sil
// stretches, empty (how it uses them is set after: b4_retune "silP=..,silW=.."). NULL if it has such room already. The old mind is the caller's still.
B4 *b4_with_sil(B4 *b, int sil);
// Genes: a learner's settings as numbers in 0..1 that a search or an evolution can move (0.5 leaves the setting as it is). The size genes
// (WIDTH, WINDOW, DENS, WSCALE) are read when a brain is made (b4_genes_born gives the settings to make it with); the rest can be set
// on a living brain at any time (b4_genes_learn on its settings; b4_set_genes does it for a brain, from the settings it was made with).
enum { B4G_WIDTH, B4G_WINDOW, B4G_DENS, B4G_WSCALE, B4G_LR, B4G_FAST, B4G_LAM, B4G_ENT, B4G_EXT, B4G_PRED, B4G_PRUNE, B4G_GROW, B4G_DOUBT, B4G_EVERY, B4G_NGEN, B4G_N };
const char *b4_gene_name(int q);
B4Set b4_genes_born(B4Set s, const float *g);
B4Set b4_genes_learn(B4Set s, const float *g);
void b4_set_genes(B4 *b, const float *g);
B4 *b4_create_genes(const B4Spec *spec, const char *settings, const float *genes, uint32_t seed); // b4_create_spec with genes (B4G_N of them)
// The eye (B4Set eye, brain4_kern.h): what its second layer gives for these senses with the filters it has now (b4_eye_dim numbers; 0: no eye). For
// whoever keeps a memory beside the mind and wants its key in what the mind's own eye sees, not in pixels. Nothing of the mind changes.
int b4_eye_dim(const B4 *b); int b4_eye(B4 *b, const float *obs, float *feat);
// The eye taught by a comparison (s.6h): three situations as sensed, of which the first should look like the second and not like the third
// (a memory's recall: the situation, the entry holding the right act, the entry that misled it). One step of the eye's filters down
// d(q, right) / (d(q, right) + d(q, other)), d the squared distance of the eye's features (each with weight w[]; NULL: 1): the memory's own
// sureness, which no scaling of the features changes, so nothing is gained by growing them or by switching them off. Its own step (rate,
// with moments of its own), apart from the mind's; only the filters move. *loss (if given): that share before the step. 0: no eye, or no step.
int b4_eye_learn(B4 *b, const float *q, const float *right, const float *other, const float *w, float rate, float *loss);
int b4_eye_grad_dim(const B4 *b); int b4_eye_grad(B4 *b, const float *q, const float *right, const float *other, const float *w, float *g, float *loss); // that share and its slope at each of the eye's filter weights and biases (their order in the mind), nothing moved: for the checks
struct B4W; // brain4_shown.h
// After a showing to a memory that keeps situations as sensed (b4w_raw; its key: this mind's eye): the comparison it made teaches the eye
// (b4_eye_learn with the memory's weights), and every entry's key is made again with the eye as it now is. failures 1: only when the
// recall had been wrong. Returns 1 if the eye took a step.
int b4_eye_shown(B4 *b, struct B4W *m, float rate, int failures);
// THE EYE AS A PART OF ITS OWN (s.10d). An eye's filters and biases (every layer) do not depend on the picture's size nor on where the picture
// is among the senses, so an eye raised in one task serves any mind made with the same numbers of filters (eye, eye2, eye3, eyeP), whatever
// its eyeW, eyeH, eyeAt, senses and outputs. b4_eye_copy: `to` takes `from`'s eye. b4_eye_save, b4_eye_load: the eye alone in a file. The
// links from the eye to the core are each mind's own and are never carried; nothing else of the mind changes. 1: done; 0: no eye in one of
// them, other numbers of filters, or the file not read.
int b4_eye_copy(B4 *to, B4 *from); int b4_eye_save(B4 *b, const char *path); int b4_eye_load(B4 *b, const char *path);
int b4_save(B4 *b, FILE *f);  // its mind to a file (1: written)
B4 *b4_load(FILE *f);         // a mind from a file (NULL: not one, or made for other sizes)
#endif
