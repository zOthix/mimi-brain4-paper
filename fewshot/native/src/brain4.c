// Brain v4's host side (brain4.h): making a brain, giving it a thought's inputs, and running the kernel on the CPU.
#define _GNU_SOURCE
#include "brain4.h"
#include "brain4_shown.h"
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#include <malloc.h>
static void *b4_alloc(size_t n) { void *p = _aligned_malloc(n ? n : 1, 64); if (!p) abort(); return p; }
static void b4_unalloc(void *p) { _aligned_free(p); }
#else
static void *b4_alloc(size_t n) { void *p = NULL; if (posix_memalign(&p, 64, n ? n : 64)) abort(); return p; }
static void b4_unalloc(void *p) { free(p); }
#endif
static double b4_now_ms(void) { struct timespec t; timespec_get(&t, TIME_UTC); return (double)t.tv_sec * 1e3 + (double)t.tv_nsec / 1e6; }
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#define B4_GONE_OFF ((size_t)-1)
static const struct { const char *k; char isInt; size_t off; } OLD5[] = {{"H", 1, offsetof(B4Set, H)}, {"T", 1, offsetof(B4Set, T)}, {"every", 1, offsetof(B4Set, every)}, {"lr", 0, offsetof(B4Set, lr)}, {"gamma", 0, offsetof(B4Set, gamma)}, {"lam", 0, offsetof(B4Set, lam)}, {"clip", 0, offsetof(B4Set, clip)}, {"fast", 0, offsetof(B4Set, fast)}, {"ar", 0, offsetof(B4Set, ar)}, {"noise", 0, offsetof(B4Set, noise)}, {"cVal", 0, offsetof(B4Set, cVal)}, {"cPred", 0, offsetof(B4Set, cPred)}, {"cMu", 0, offsetof(B4Set, cMu)}, {"gclip", 0, offsetof(B4Set, gclip)}, {"Z", 1, offsetof(B4Set, Z)}, {"plan", 1, offsetof(B4Set, plan)}, {"depth", 1, offsetof(B4Set, depth)}, {"ep", 1, offsetof(B4Set, ep)}, {"epK", 0, offsetof(B4Set, epK)}, {"epSal", 0, offsetof(B4Set, epSal)}, {"epKx", 0, offsetof(B4Set, epKx)}, {"epKa", 0, offsetof(B4Set, epKa)}, {"unc", 0, offsetof(B4Set, unc)}, {"cUnc", 0, offsetof(B4Set, cUnc)}, {"fastF", 0, offsetof(B4Set, fastF)}, {"slowK", 0, offsetof(B4Set, slowK)}, {"cons", 0, offsetof(B4Set, cons)}, {"kap", 0, offsetof(B4Set, kap)}, {"fdec", 0, offsetof(B4Set, fdec)}, {"seg", 1, B4_GONE_OFF}, {"rp", 0, B4_GONE_OFF}, {"trustK", 0, offsetof(B4Set, trustK)}, {"cRew", 0, offsetof(B4Set, cRew)}, {"fastM", 0, offsetof(B4Set, fastM)}, {"prune", 1, offsetof(B4Set, prune)}, {"prM", 0, offsetof(B4Set, prM)}, {"grG", 0, offsetof(B4Set, grG)}, {"dens0", 0, offsetof(B4Set, dens0)}, {"wsc", 0, offsetof(B4Set, wsc)}, {"H0", 1, offsetof(B4Set, H0)}, {"ngen", 1, offsetof(B4Set, ngen)}, {"ngErr", 0, offsetof(B4Set, ngErr)}, {"ent", 0, offsetof(B4Set, ent)}, {"ext", 0, offsetof(B4Set, ext)}, {"ni", 1, offsetof(B4Set, ni)}, {"no", 1, offsetof(B4Set, no)}, {"frz", 1, offsetof(B4Set, frz)}, {"ex", 1, offsetof(B4Set, ex)}, {"exGrow", 1, offsetof(B4Set, exGrow)}, {"exHold", 1, offsetof(B4Set, exHold)}, {"exIdle", 1, B4_GONE_OFF}, {"exZ", 0, offsetof(B4Set, exZ)}, {"exZnew", 0, offsetof(B4Set, exZnew)}, {"exCopy", 0, B4_GONE_OFF}, {"exClone", 1, B4_GONE_OFF}, {"dis", 0, B4_GONE_OFF}, {"disO", 0, offsetof(B4Set, disO)}, {"qT", 1, offsetof(B4Set, qT)}, {"qR", 1, B4_GONE_OFF}, {"qA", 0, B4_GONE_OFF}, {"rec", 1, offsetof(B4Set, rec)}, {"recZ", 0, offsetof(B4Set, recZ)}, {"recNew", 0, offsetof(B4Set, recNew)}, {"recLr", 0, offsetof(B4Set, recLr)}, {"recS", 0, offsetof(B4Set, recS)}, {"recK", 0, B4_GONE_OFF}, {"recClip", 0, B4_GONE_OFF}, {"recHys", 0, offsetof(B4Set, recHys)}, {"recPrune", 0, B4_GONE_OFF}, {"recHold", 1, B4_GONE_OFF}, {"recMerge", 1, offsetof(B4Set, recMerge)}, {"recFade", 0, B4_GONE_OFF}, {"recSeq", 0, B4_GONE_OFF}, {"sgK", 0, B4_GONE_OFF}, {"recC", 0, B4_GONE_OFF}, {"exShare", 1, offsetof(B4Set, exShare)}, {"tr", 1, offsetof(B4Set, tr)}, {"trD", 0, offsetof(B4Set, trD)}, {"nx", 1, offsetof(B4Set, nx)}, {"recCons", 0, offsetof(B4Set, recCons)}, {"recNow", 1, B4_GONE_OFF}, {"fg", 1, offsetof(B4Set, fg)}, {"fgP", 1, offsetof(B4Set, fgP)}, {"fgPmax", 1, offsetof(B4Set, fgPmax)}, {"fgZ", 0, offsetof(B4Set, fgZ)}, {"sit", 1, offsetof(B4Set, sit)}, {"sitZ", 0, offsetof(B4Set, sitZ)}, {"sitCopy", 1, offsetof(B4Set, sitCopy)}, {"fgSh", 1, B4_GONE_OFF}, {"fgF", 1, B4_GONE_OFF}, {"exWhole", 1, offsetof(B4Set, exWhole)}, {"thaw", 1, offsetof(B4Set, thaw)}, {"thawK", 0, offsetof(B4Set, thawK)}, {"fvar", 0, B4_GONE_OFF}, {"gainK", 0, B4_GONE_OFF}, {"gainD", 0, B4_GONE_OFF}, {"gainL", 0, B4_GONE_OFF}, {"gainV", 0, B4_GONE_OFF}, {"sil", 1, offsetof(B4Set, sil)}, {"silP", 0, offsetof(B4Set, silP)}, {"silW", 0, offsetof(B4Set, silW)}, {"silV", 0, offsetof(B4Set, silV)}, {"silD", 0, offsetof(B4Set, silD)}, {"cat", 1, offsetof(B4Set, cat)}, {"catT", 0, offsetof(B4Set, catT)}, {"catO", 0, offsetof(B4Set, catO)}, {"catX", 0, offsetof(B4Set, catX)}, {"eye", 1, offsetof(B4Set, eye)}, {"eye2", 1, offsetof(B4Set, eye2)}, {"eyeW", 1, offsetof(B4Set, eyeW)}, {"eyeH", 1, offsetof(B4Set, eyeH)}, {"eyeAt", 1, offsetof(B4Set, eyeAt)}, {"eyeK", 0, offsetof(B4Set, eyeK)}, {"eyeFl", 1, offsetof(B4Set, eyeFl)}, {"dclip", 0, offsetof(B4Set, dclip)}}; // B4Set as mind files of version 5 (magic BIN5, before 2026-11-25) lay it out, field by field (4 bytes each); B4_GONE_OFF: removed in the cleanup
static const struct { const char *k; char isInt; float v; } GONE[] = {{"exCopy", 0, 0.f}, {"exClone", 1, 0.f}, {"exIdle", 1, 0.f}, {"seg", 1, 0.f}, {"rp", 0, 0.25f}, {"sgK", 0, 0.f}, {"recNow", 1, 0.f}, {"recPrune", 0, 0.f}, {"recSeq", 0, 0.f}, {"recC", 0, 0.f}, {"recK", 0, 0.f}, {"recClip", 0, 0.75f}, {"recFade", 0, 0.99f}, {"recHold", 1, 0.f}, {"qR", 1, 0.f}, {"qA", 0, 0.f}, {"dis", 0, 0.f}, {"fvar", 0, 0.f}, {"gainK", 0, 0.f}, {"gainD", 0, 0.f}, {"gainL", 0, 0.f}, {"gainV", 0, 0.f}, {"fgSh", 1, 0.f}, {"fgF", 1, 1.f}, {NULL, 0, 0.f}}; // settings removed in the cleanup (native/findings/brain_v4_clean.md), with the value they always had: a text or an old mind file giving that value is taken (ignored), any other is refused
static int b4_gone_ok(const char *k, size_t len, double v); // 1: a removed setting at its old usual value (taken); -1: removed, at another value (refused); 0: not a removed one
B4Set b4_set_default(void) { B4Set s = B4_SET_DEFAULT; return s; }
static const struct { const char *k; int isInt; size_t off; } K[] = {{"H", 1, offsetof(B4Set, H)}, {"T", 1, offsetof(B4Set, T)}, {"every", 1, offsetof(B4Set, every)}, {"lr", 0, offsetof(B4Set, lr)}, {"gamma", 0, offsetof(B4Set, gamma)}, {"lam", 0, offsetof(B4Set, lam)}, {"clip", 0, offsetof(B4Set, clip)}, {"fast", 0, offsetof(B4Set, fast)}, {"noise", 0, offsetof(B4Set, noise)}, {"ar", 0, offsetof(B4Set, ar)}, {"cVal", 0, offsetof(B4Set, cVal)}, {"cPred", 0, offsetof(B4Set, cPred)}, {"cMu", 0, offsetof(B4Set, cMu)}, {"gclip", 0, offsetof(B4Set, gclip)}, {"Z", 1, offsetof(B4Set, Z)}, {"plan", 1, offsetof(B4Set, plan)}, {"depth", 1, offsetof(B4Set, depth)}, {"ep", 1, offsetof(B4Set, ep)}, {"epK", 0, offsetof(B4Set, epK)}, {"epSal", 0, offsetof(B4Set, epSal)}, {"epKx", 0, offsetof(B4Set, epKx)}, {"epKa", 0, offsetof(B4Set, epKa)}, {"unc", 0, offsetof(B4Set, unc)}, {"cUnc", 0, offsetof(B4Set, cUnc)}, {"fastF", 0, offsetof(B4Set, fastF)}, {"slowK", 0, offsetof(B4Set, slowK)}, {"cons", 0, offsetof(B4Set, cons)}, {"kap", 0, offsetof(B4Set, kap)}, {"fdec", 0, offsetof(B4Set, fdec)}, {"trustK", 0, offsetof(B4Set, trustK)}, {"cRew", 0, offsetof(B4Set, cRew)}, {"fastM", 0, offsetof(B4Set, fastM)}, {"prune", 1, offsetof(B4Set, prune)}, {"prM", 0, offsetof(B4Set, prM)}, {"grG", 0, offsetof(B4Set, grG)}, {"dens0", 0, offsetof(B4Set, dens0)}, {"wsc", 0, offsetof(B4Set, wsc)}, {"H0", 1, offsetof(B4Set, H0)}, {"ngen", 1, offsetof(B4Set, ngen)}, {"ngErr", 0, offsetof(B4Set, ngErr)}, {"ent", 0, offsetof(B4Set, ent)}, {"ni", 1, offsetof(B4Set, ni)}, {"no", 1, offsetof(B4Set, no)}, {"ext", 0, offsetof(B4Set, ext)}, {"frz", 1, offsetof(B4Set, frz)}, {"ex", 1, offsetof(B4Set, ex)}, {"exGrow", 1, offsetof(B4Set, exGrow)}, {"exHold", 1, offsetof(B4Set, exHold)}, {"exZ", 0, offsetof(B4Set, exZ)}, {"exZnew", 0, offsetof(B4Set, exZnew)}, {"disO", 0, offsetof(B4Set, disO)}, {"qT", 1, offsetof(B4Set, qT)}, {"rec", 1, offsetof(B4Set, rec)}, {"recZ", 0, offsetof(B4Set, recZ)}, {"recNew", 0, offsetof(B4Set, recNew)}, {"recLr", 0, offsetof(B4Set, recLr)}, {"recS", 0, offsetof(B4Set, recS)}, {"recHys", 0, offsetof(B4Set, recHys)}, {"recMerge", 1, offsetof(B4Set, recMerge)}, {"exShare", 1, offsetof(B4Set, exShare)}, {"tr", 1, offsetof(B4Set, tr)}, {"trD", 0, offsetof(B4Set, trD)}, {"recCons", 0, offsetof(B4Set, recCons)}, {"fg", 1, offsetof(B4Set, fg)}, {"fgP", 1, offsetof(B4Set, fgP)}, {"fgPmax", 1, offsetof(B4Set, fgPmax)}, {"fgZ", 0, offsetof(B4Set, fgZ)}, {"sit", 1, offsetof(B4Set, sit)}, {"sitZ", 0, offsetof(B4Set, sitZ)}, {"sitCopy", 1, offsetof(B4Set, sitCopy)}, {"exWhole", 1, offsetof(B4Set, exWhole)}, {"thaw", 1, offsetof(B4Set, thaw)}, {"thawK", 0, offsetof(B4Set, thawK)}, {"sil", 1, offsetof(B4Set, sil)}, {"silP", 0, offsetof(B4Set, silP)}, {"silW", 0, offsetof(B4Set, silW)}, {"silV", 0, offsetof(B4Set, silV)}, {"silD", 0, offsetof(B4Set, silD)}, {"cat", 1, offsetof(B4Set, cat)}, {"catT", 0, offsetof(B4Set, catT)}, {"catO", 0, offsetof(B4Set, catO)}, {"catX", 0, offsetof(B4Set, catX)}, {"eye", 1, offsetof(B4Set, eye)}, {"eye2", 1, offsetof(B4Set, eye2)}, {"eyeW", 1, offsetof(B4Set, eyeW)}, {"eyeH", 1, offsetof(B4Set, eyeH)}, {"eyeAt", 1, offsetof(B4Set, eyeAt)}, {"eyeK", 0, offsetof(B4Set, eyeK)}, {"eyeFl", 1, offsetof(B4Set, eyeFl)}, {"dclip", 0, offsetof(B4Set, dclip)}, {"crOwn", 1, offsetof(B4Set, crOwn)}, {"crUse", 0, offsetof(B4Set, crUse)}, {"crRev", 0, offsetof(B4Set, crRev)}, {"crCause", 0, offsetof(B4Set, crCause)}, {"crCm", 1, offsetof(B4Set, crCm)}, {"eye3", 1, offsetof(B4Set, eye3)}, {"eyeP", 1, offsetof(B4Set, eyeP)}};
int b4_set_parse(B4Set *s, const char *t) {
  int ok = 1;
  while (t && *t) { while (*t == ',' || *t == ' ' || *t == ';') t++; if (!*t) break; const char *eq = strchr(t, '='); if (!eq) return 0; int hit = 0;
    for (size_t q = 0; q < sizeof K / sizeof K[0]; q++) if (strlen(K[q].k) == (size_t)(eq - t) && !strncmp(K[q].k, t, (size_t)(eq - t))) { char *end; const double v = strtod(eq + 1, &end); if (K[q].isInt) *(int *)((char *)s + K[q].off) = (int)v; else *(float *)((char *)s + K[q].off) = (float)v; t = end; hit = 1; break; }
    if (!hit) { char *end; const double v = strtod(eq + 1, &end); if (b4_gone_ok(t, (size_t)(eq - t), v) != 1) ok = 0; t = eq + 1; while (*t && *t != ',' && *t != ' ' && *t != ';') t++; } }
  s->H = s->H < 4 ? 4 : s->H > 1024 ? 1024 : s->H; s->T = s->T < 2 ? 2 : s->T > 512 ? 512 : s->T; s->every = s->every < 1 ? 1 : s->every; s->ep = s->ep < 0 ? 0 : s->ep > 4096 ? 4096 : s->ep; s->sil = s->sil < 0 ? 0 : s->sil > 64 ? 64 : s->sil; s->Z = s->Z < 1 ? 1 : s->Z > 256 ? 256 : s->Z; s->plan = s->plan < 0 ? 0 : s->plan > B4_PLAN_MAX ? B4_PLAN_MAX : s->plan; s->depth = s->depth < 1 ? 1 : s->depth > 8 ? 8 : s->depth; s->prune = s->prune < 0 ? 0 : s->prune; s->ex = s->ex < 1 ? 1 : s->ex > 16 ? 16 : s->ex; while (s->ex > 1 && s->H % s->ex) s->ex--; /* the core splits evenly between its experts */ s->ngen = s->ngen < 0 ? 0 : s->ngen; s->H0 = s->H0 < 0 || s->H0 >= s->H ? 0 : s->H0 > 0 && s->H0 < 4 ? 4 : s->H0; s->tr = s->tr < 0 ? 0 : s->tr > 3 ? 3 : s->tr; s->trD = s->trD < 0 ? 0 : s->trD > 0.99f ? 0.99f : s->trD; s->dens0 = s->dens0 < 0.02f ? 0.02f : s->dens0 > 1 ? 1 : s->dens0; s->wsc = s->wsc < 0.05f ? 0.05f : s->wsc > 8 ? 8 : s->wsc;
  if (s->thaw & 23) { fprintf(stderr, "brain v4: thaw bits 1, 2, 4 and 16 were removed in the 2026-11-25 cleanup; only 8 stays\n"); s->thaw &= ~23; ok = 0; }
  return ok;
}
int b4_set_text(const B4Set *s, char *out, int n) { int w = 0; for (size_t q = 0; q < sizeof K / sizeof K[0]; q++) { char one[64]; const int m = K[q].isInt ? snprintf(one, sizeof one, "%s%s=%d", q ? "," : "", K[q].k, *(const int *)((const char *)s + K[q].off)) : snprintf(one, sizeof one, "%s%s=%.9g", q ? "," : "", K[q].k, (double)*(const float *)((const char *)s + K[q].off)); if (out && w + m < n) memcpy(out + w, one, (size_t)m + 1); w += m; } return w; }
#include "brain4_recommended.h"
const char *b4_recommended(void) { return B4_RECOMMENDED; }
const char *b4_recommended_steps(void) { return B4_RECOMMENDED_STEPS; }
static int b4_gone_ok(const char *k, size_t len, double v) { for (size_t q = 0; GONE[q].k; q++) if (strlen(GONE[q].k) == len && !strncmp(GONE[q].k, k, len)) { if ((GONE[q].isInt ? (double)(int)v : (double)(float)v) == (double)GONE[q].v) return 1; fprintf(stderr, "brain v4: setting %.*s was removed in the 2026-11-25 cleanup; only %g (its old usual value) is taken\n", (int)len, k, (double)GONE[q].v); return -1; } return 0; }
size_t b4_floats(B4Set s) { B4K k; return (size_t)b4_layout(&k, s, NULL); }
B4 *b4_new(B4Set s, const uint8_t *outOn, Rng *rng) {
  if (s.ni < 1 || s.no < 1 || s.ni > 65536 || s.no > 4096) { fprintf(stderr, "brain v4: a brain needs its sizes (B4Set ni and no; b4_set_for gives them)\n"); abort(); }
  s.ex = s.ex < 1 ? 1 : s.ex > 32 ? 32 : s.ex; while (s.ex > 1 && s.H % s.ex) s.ex--; // experts: the core splits evenly between them (whoever set the sizes)
  s.sit = s.rec <= 0 || s.ex <= 1 || s.sit < 0 ? 0 : s.sit > 32 ? 32 : s.sit; // situations are recognition's
  if (s.tr > 0 && s.nx <= 0) { s.nx = s.ni; s.ni = s.nx * (1 + s.tr); } else if (s.tr <= 0) s.nx = 0; // the shared memory (B4Set tr): its traces are senses of its own, after the ones it is given (a loaded mind has them already: nx is set)
  B4 *b = calloc(1, sizeof *b); if (!b) abort(); b->set = s; b->base = s; b->nF = (int)b4_floats(s); b->slot = -1; b->nCont = s.no;
  b->blk = b4_alloc((size_t)b->nF * sizeof(float)); memset(b->blk, 0, (size_t)b->nF * sizeof(float)); b4_layout(&b->k, s, b->blk);
  B4K *k = &b->k; const int H = s.H; float *th = k->th; b->inKeep = malloc(sizeof(float) * (size_t)B4I_N); if (!b->inKeep) abort(); b->rng.s = rng->s ^ 0x2545f491u; b->explore = 0.25f;
  for (int o = 0; o < B4_NO; o++) k->on[o] = !outOn || outOn[o] ? 1.f : 0.f;
  const double ws = (double)s.wsc; // its newborn weights' size (B4Set wsc)
  for (int i = 0; i < B4_DI * 3 * H; i++) th[k->oWx + i] = (float)(rng_gauss(rng) * 0.3 * ws);
  const double su = 0.7 / sqrt((double)H) * ws; for (int i = 0; i < 3 * H * H; i++) th[k->oUh + i] = (float)(rng_gauss(rng) * su);
  { const double sz = 1 / sqrt((double)H) * ws; for (int i = 0; i < s.Z; i++) { float *w = th + k->oWz + i * (H + B4_NO); for (int c = 0; c < H; c++) w[c] = (float)(rng_gauss(rng) * sz); for (int o = 0; o < B4_NO; o++) w[H + o] = (float)(rng_gauss(rng) * 0.5 * ws); } }
  for (int i = 0; i < k->P; i++) k->mk[i] = 1.f;
  if (k->eF > 0) { Rng er = {rng->s ^ 0x7e57e4e5u}; const double s1 = sqrt(2.0 / 9.0) * ws, s2 = sqrt(2.0 / (9.0 * k->eC1)) * ws, se = 0.5 / sqrt((double)k->eF) * ws; // the eye (B4Set eye), from a stream of its own: filters at the usual size for units kept above 0, links to the core small enough that all of them together move a gate about as far as one sense does
    for (int i = 0; i < k->eC1 * 9; i++) th[k->oE1 + i] = (float)(rng_gauss(&er) * s1); for (int i = 0; i < k->eC2 * 9 * k->eC1; i++) th[k->oE2 + i] = (float)(rng_gauss(&er) * s2); for (int i = 0; i < k->eF * 3 * H; i++) th[k->oWe + i] = (float)(rng_gauss(&er) * se); { const double s3 = sqrt(2.0 / (9.0 * k->eC2)) * ws; for (int i = 0; i < k->eC3 * 9 * k->eC2; i++) th[k->oE3 + i] = (float)(rng_gauss(&er) * s3); } /* (a third layer's filters are drawn last, so an eye of two layers is born as it always was) */ }
  if (k->E > 1 && !s.exShare) { const int E = k->E, part = H / E; // experts: no links between one expert's part of the core and another's, nor from another's part to its outputs (mk -2: never a link; -1 is a link of a unit not yet born, brain4_kern.h)
    for (int r = 0; r < 3 * H; r++) for (int c = 0; c < H; c++) if ((r % H) / part != c / part) { k->mk[k->oUh + r * H + c] = -2.f; th[k->oUh + r * H + c] = 0; }
    for (int x = 0; x < E; x++) for (int o = 0; o < B4_NO; o++) for (int c = 0; c < H; c++) if (c / part != x) k->mk[k->oWmu + (x * B4_NO + o) * H + c] = -2.f; }
  // A newborn's structure (B4Set dens0): each link of the blocks that are pruned and grown is there with that chance. Drawn from a
  // stream of its own, so that a net with every link is the same net as before there was pruning.
  if (s.dens0 < 1) { Rng dr = {rng->s ^ 0x9e3779b9u}; const int blk[6][2] = {{k->oWx, B4_DI * 3 * H}, {k->oUh, 3 * H * H}, {k->oWmu, k->E * B4_NO * H}, {k->oWp, B4_NI * (H + B4_NO)}, {k->oWz, s.Z * (H + B4_NO)}, {k->oWpz, B4_NI * s.Z}};
    for (int q = 0; q < 6; q++) for (int i = 0; i < blk[q][1]; i++) if (rng_next(&dr) >= (double)s.dens0 && k->mk[blk[q][0] + i] > 0) { k->mk[blk[q][0] + i] = 0; th[blk[q][0] + i] = 0; } }
  for (int u = 0; u < H; u++) k->ua[u] = 1.f;
  k->hdr[B4H_UNITS] = (float)H; if (s.H0 > 0 && s.H0 < H) { const int np = B4_PARTS(k), Hp = H / np, keep = np > 1 && s.H0 / np < B4_PART_FLOOR ? B4_PART_FLOOR : s.H0 / np; for (int u = H - 1; u >= 0; u--) if (u % Hp >= keep) b4k_unit(k, u, 0, 0U); k->hdr[B4H_DIED] = 0; } // the units past its width at birth: unborn (B4Set H0); with experts, each one's part has its even share alive
  k->hdr[B4H_B1T] = 1; k->hdr[B4H_B2T] = 1; k->hdr[B4H_VARD] = 1;
  return b;
}
static void b4_gpu_drop(B4 *b);
static int b4_gpu_blend(B4 **list, int n, int off, int cnt);
void b4_free(B4 *b) { if (!b) return; free(b->eyeMV); b4_gpu_drop(b); b4_unalloc(b->blk); free(b->inKeep); free(b); }
void b4_feed(B4 *b, const float *x, double reward, int term, int mode, double sigma, Rng *rng, uint32_t mask, const double *val) {
  const B4K *k = &b->k; float *in = b->k.in; const int nx = b->set.tr > 0 ? b->set.nx : B4_NI;
  if (b->set.tr > 0) { float keep = 1.f - b->set.trD; // the traces (B4Set tr): what each sense lately was, fading; a larger value now takes its place
    for (int q = 0; q < b->set.tr; q++, keep /= 3.f) { float *t = in + B4I_X + nx * (1 + q); const float d = 1.f - keep; for (int j = 0; j < nx; j++) { float old = t[j] * d; if (fabsf(x[j]) >= fabsf(old)) old = x[j]; t[j] = fabsf(old) < 0.02f ? 0.f : old; } } }
  memcpy(in + B4I_X, x, sizeof(float) * (size_t)nx);
  for (int o = 0; o < B4_NO; o++) { in[B4I_XI + o] = mode == 0 && b->k.on[o] != 0 ? (float)rng_gauss(rng) : 0.f; const int drv = val && o < 32 && (mask >> o & 1u); in[B4I_DRV_ON + o] = drv ? 1.f : 0.f; in[B4I_DRV + o] = drv ? (float)val[o] : 0.f; }
  in[B4I_SEED] = mode == 0 && rng ? (float)floor(rng_next(rng) * 16777216.0) : 0.f; in[B4I_R] = (float)reward; in[B4I_SIG] = (float)sigma * b->set.noise; in[B4I_TERM] = term ? 1.f : 0.f; in[B4I_MODE] = (float)mode;
}
// The kernel on the CPU. Its sums have one fixed order whatever the vector width (brain4_kern.h), so the AVX2 build of it gives the same bits.
#if defined(__linux__) && defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
__attribute__((target_clones("avx2", "default"), flatten))
#endif
void b4_run(B4 *b) { if (b->onGpu) { const B4K *k = &b->k; const size_t nIn = sizeof(float) * (size_t)B4I_N; memcpy(b->inKeep, b->k.in, nIn); b4_host(b); memcpy(b->k.in, b->inKeep, nIn); } /* its mind back from the GPU, and this thought's input kept */ b4k_step(&b->k); }
int b4_finite(const B4 *b) { const B4K *k = &b->k; float s = 0; for (int i = 0; i < B4O_N; i++) s += b->k.out[i]; return s == s && fabsf(s) < 1e15f; }
// A diagnosis (nothing calls it in a life; it changes nothing): where the last step's gradient came from. Each block of weights' share of
// the gradient's norm, and the largest of each working sum it was made of, for the window the last step learned from (T thoughts).
void b4_grad_report(const B4 *b, FILE *f, const char *tag) { const B4K *k = &b->k; const int H = k->s.H, T = k->s.T, NI = k->s.ni, NO = k->s.no, Z = k->s.Z; const float *g = k->g;
  struct { const char *n; int a, z; } bl[] = {{"Wx", k->oWx, k->oUh}, {"Uh", k->oUh, k->oB}, {"B", k->oB, k->oWmu}, {"Wmu", k->oWmu, k->oSmu}, {"Smu", k->oSmu, k->oBmu}, {"Bmu", k->oBmu, k->oWv},
    {"V", k->oWv, k->oWp}, {"Wp", k->oWp, k->oWr}, {"Wr", k->oWr, k->oWz}, {"Wz", k->oWz, k->oWpz}, {"Wpz", k->oWpz, k->oWrz}, {"Wu", k->oWrz, k->oE1}, {"eye1", k->oE1, k->oE2}, {"eye2", k->oE2, k->oE3}, {"eye3", k->oE3, k->oWe}, {"We", k->oWe, k->oFmu}, {"Fmu", k->oFmu, k->P}};
  fprintf(f, "GRAD %s gnorm %.4g |", tag, (double)k->out[B4O_GNORM]); for (size_t q = 0; q < sizeof bl / sizeof bl[0]; q++) { double s = 0, m = 0; int at = -1; for (int i = bl[q].a; i < bl[q].z; i++) { const double v = fabs((double)g[i]); s += v * v; if (!(v <= m)) { m = v; at = i - bl[q].a; } } if (bl[q].z > bl[q].a) fprintf(f, " %s %.3g(max %.3g @%d)", bl[q].n, sqrt(s), m, at); }
  #define B4GR_MAX(nm, arr, cnt) { double m = 0; int at = -1; for (int i = 0; i < (cnt); i++) { const double v = fabs((double)(arr)[i]); if (!(v <= m)) { m = v; at = i; } } fprintf(f, " | %s %.3g @%d", nm, m, at); }
  B4GR_MAX("sdmu", k->sdmu, T * NO) B4GR_MAX("smu", k->smu, T * NO) B4GR_MAX("sCf", k->sCf, T) B4GR_MAX("sAdv", k->sAdv, T + 1) B4GR_MAX("sOp", k->sOp, T) B4GR_MAX("sdV", k->sdV, T + 1) B4GR_MAX("perrA", k->perrA, T * NI) B4GR_MAX("geR", k->geR, T) B4GR_MAX("gU", k->gU, T) B4GR_MAX("dzaA", k->dzaA, T * Z) B4GR_MAX("dgx", k->dgxA, T * 3 * H) B4GR_MAX("d0", k->d0, T * H)
  if (k->eF > 0) { B4GR_MAX("edF", k->edF, T * k->eF) B4GR_MAX("edP", k->edP, T * k->eN1) }
  #undef B4GR_MAX
  fprintf(f, "\n"); fflush(f); }
void b4_copy(B4 *to, const B4 *from) { b4_host((B4 *)(uintptr_t)from); to->onGpu = 0; if (to->nF == from->nF && to->set.H == from->set.H && to->set.T == from->set.T) memcpy(to->blk, from->blk, (size_t)to->nF * sizeof(float)); }
// The simple way in (brain4.h).
B4Set b4_set_for(int obs_dim, int act_dim) { B4Set s = b4_set_default(); s.ni = obs_dim; s.no = act_dim; return s; }
B4 *b4_create_genes(const B4Spec *sp, const char *settings, const float *genes, uint32_t seed) {
  int no = sp->n_cont; if (sp->n_disc < 0 || sp->n_disc > B4_DISC_MAX || sp->n_cont < 0) return NULL; for (int g = 0; g < sp->n_disc; g++) { if (sp->disc[g] < 2) return NULL; no += sp->disc[g]; }
  if (sp->obs_dim < 1 || no < 1) return NULL;
  B4Set s = b4_set_for(sp->obs_dim, no); if (settings && *settings && !b4_set_parse(&s, settings)) fprintf(stderr, "brain v4: some settings weren't read: %s\n", settings); s.ni = sp->obs_dim; s.no = no;
  if (genes) s = b4_genes_born(s, genes);
  Rng r = {seed}; B4 *b = b4_new(s, NULL, &r); b->nCont = sp->n_cont; b->nDisc = sp->n_disc; if (!b4_set_spec(b, sp->n_cont, sp->n_disc, sp->disc)) { b4_free(b); return NULL; }
  if (genes) b4_set_genes(b, genes);
  return b;
}
int b4_set_spec(B4 *b, int n_cont, int n_disc, const int *disc) { // (before its first thought) which of its outputs are continuous and which are choices' options
  int no = n_cont; if (n_cont < 0 || n_disc < 0 || n_disc > B4_DISC_MAX) return 0; for (int g = 0; g < n_disc; g++) { if (disc[g] < 2) return 0; no += disc[g]; } if (no != b->set.no) return 0;
  b4_host(b); b->nCont = n_cont; b->nDisc = n_disc; for (int g = 0; g < n_disc; g++) b->disc[g] = disc[g];
  if (b->set.cat > 0) { int o = n_cont; for (int g = 0; g < n_disc; g++) for (int q = 0; q < disc[g]; q++, o++) if (b->k.on[o] != 0) b->k.on[o] = (float)(2 + g); } // choices as draws (B4Set cat): each option's output carries its group
  return 1; }
B4 *b4_create_spec(const B4Spec *sp, const char *settings, uint32_t seed) { return b4_create_genes(sp, settings, NULL, seed); }
B4 *b4_create(int obs_dim, int act_dim, const char *settings, uint32_t seed) { const B4Spec sp = {obs_dim, act_dim, 0, NULL}; return b4_create_spec(&sp, settings, seed); }
int b4_n_cont(const B4 *b) { return b->nCont; }
int b4_n_choices(const B4 *b) { return b->nDisc; }
int b4_choice_size(const B4 *b, int g) { return g >= 0 && g < b->nDisc ? b->disc[g] : 0; }
int b4_act_choice(const B4 *b, int g) { if (g < 0 || g >= b->nDisc) return -1; int at = b->nCont; for (int q = 0; q < g; q++) at += b->disc[q]; return b4_choice(b, at, b->disc[g]); }
void b4_step_many(B4 **list, int n, const float *const *obs, const float *reward, const int *done) {
  for (int i = 0; i < n; i++) { B4 *b = list[i]; const int d = done && done[i]; b4_feed(b, obs[i], reward ? (double)reward[i] : 0, d, d, (double)b->explore, &b->rng, 0, NULL); }
  if (b4_gpu_on()) b4_gpu_run(list, n); else for (int i = 0; i < n; i++) b4_run(list[i]);
}
// Genes (brain4.h): each scales one setting; 0.5 leaves it as it is.
const char *b4_gene_name(int q) { static const char *N[B4G_N] = {"width", "window", "dens", "wscale", "lr", "fast", "lam", "ent", "ext", "pred", "prune", "grow", "doubt", "every", "ngen"}; return q >= 0 && q < B4G_N ? N[q] : NULL; }
B4Set b4_genes_born(B4Set s, const float *x) {
  if (s.ngen > 0 && s.H0 > 0) { int H0 = (int)floor((double)s.H0 * pow(2, 2 * (double)x[B4G_WIDTH] - 1) + 0.5); s.H0 = H0 < 4 ? 4 : H0 >= s.H ? 0 : H0; } // where cores grow in life: its width at birth; the most it can have stays
  else { int H = (int)floor((double)s.H * pow(2, 2 * (double)x[B4G_WIDTH] - 1) / 4 + 0.5) * 4; s.H = H < 8 ? 8 : H > 512 ? 512 : H; if (s.H0 >= s.H) s.H0 = 0; }
  int T = (int)floor((double)s.T * pow(2, 2 * (double)x[B4G_WINDOW] - 1) + 0.5); s.T = T < 4 ? 4 : T > 256 ? 256 : T;
  const double dn = (double)s.dens0 * 2 * (double)x[B4G_DENS]; s.dens0 = (float)(dn > (double)s.dens0 ? (double)s.dens0 : dn < 0.05 ? 0.05 : dn);
  const double ws = (double)s.wsc * pow(2, 2 * (double)x[B4G_WSCALE] - 1); s.wsc = (float)(ws < 0.05 ? 0.05 : ws > 8 ? 8 : ws);
  return s;
}
B4Set b4_genes_learn(B4Set s, const float *x) {
#define B4_M4(q) pow(4, 2 * (double)x[q] - 1)
  s.lr = (float)((double)s.lr * B4_M4(B4G_LR)); s.fast = (float)((double)s.fast * B4_M4(B4G_FAST)); s.lam = (float)(1 - (1 - (double)s.lam) * pow(2, 1 - 2 * (double)x[B4G_LAM])); s.ent = (float)((double)s.ent * B4_M4(B4G_ENT)); s.ext = (float)((double)s.ext * B4_M4(B4G_EXT)); s.cPred = (float)((double)s.cPred * B4_M4(B4G_PRED));
  s.prM = (float)((double)s.prM * B4_M4(B4G_PRUNE)); if (x[B4G_PRUNE] < 0.1f) s.prune = 0; s.grG = (float)((double)s.grG / B4_M4(B4G_GROW)); s.unc = (float)((double)s.unc * 2 * (double)x[B4G_DOUBT]);
  s.ngErr = (float)((double)s.ngErr / B4_M4(B4G_NGEN));
  { int ev = (int)floor((double)s.every * pow(2, 2 * (double)x[B4G_EVERY] - 1) + 0.5); s.every = ev < 1 ? 1 : ev > 32 ? 32 : ev; }
#undef B4_M4
  return s;
}
void b4_set_genes(B4 *b, const float *g) { b->set = b4_genes_learn(b->base, g); b->k.s = b->set; }
const float *b4_step(B4 *b, const float *obs, float reward, int done) {
  b4_feed(b, obs, (double)reward, done != 0, done != 0, (double)b->explore, &b->rng, 0, NULL); b4_run(b); return done ? NULL : b->k.out;
}
// Imitation (brain4_kern.h, mode 2): what it is fed for a thought is put back after, so its life goes on as if nothing had been asked.
void b4_imitate(B4 *b, const float *x, uint32_t mask, const double *val, const float *prevAct, double weight) {
  b4_host(b); const B4K *k = &b->k; float *in = b->k.in; const int nx = b->set.tr > 0 ? b->set.nx : B4_NI; float *keep = malloc(sizeof(float) * (size_t)B4I_N); if (!keep) return; memcpy(keep, in, sizeof(float) * (size_t)B4I_N);
  memcpy(in + B4I_X, x, sizeof(float) * (size_t)nx);
  for (int o = 0; o < B4_NO; o++) { const int drv = val && o < 32 && (mask >> o & 1u); in[B4I_XI + o] = prevAct ? prevAct[o] : 0.f; in[B4I_DRV_ON + o] = drv ? 1.f : 0.f; in[B4I_DRV + o] = drv ? (float)val[o] : 0.f; }
  in[B4I_SEED] = 0; in[B4I_R] = (float)weight; in[B4I_SIG] = b->explore * b->set.noise; in[B4I_TERM] = mask == 0 ? 1.f : 0.f; in[B4I_MODE] = 2.f;
  b4_run(b); memcpy(in, keep, sizeof(float) * (size_t)B4I_N); free(keep); }
int b4_credit(B4 *b, int back, float r) { b4_host(b); const B4K *k = &b->k; const int fill = (int)k->hdr[B4H_FILL]; if (back < 1 || back >= fill) return 0; k->win[b4k_entry(k, fill - 1 - back, fill) * k->WS + B4W_R] += r; if (b->set.crOwn > 0) k->win[b4k_entry(k, fill - 1 - back, fill) * k->WS + B4W_HIN + b->set.H] = 1.f; return 1; }
int b4_mark(B4 *b, int back) { b4_host(b); const B4K *k = &b->k; const int fill = (int)k->hdr[B4H_FILL]; if (b->set.crOwn <= 0 || back < 0 || back >= fill) return 0; k->win[b4k_entry(k, fill - 1 - back, fill) * k->WS + B4W_HIN + b->set.H] = 1.f; return 1; }
int b4_await(B4 *b, int back) { b4_host(b); const B4K *k = &b->k; const int fill = (int)k->hdr[B4H_FILL]; if (b->set.crOwn <= 1 || back < 0 || back >= fill) return 0; float *f = &k->win[b4k_entry(k, fill - 1 - back, fill) * k->WS + B4W_HIN + b->set.H]; if (*f == 0) *f = 2.f; return 1; }
void b4_dbg_adv(float *buf) { b4k_dbg_adv = buf; }
void b4_dbg_u(float *buf) { b4k_dbg_u = buf; }
void b4_dbg_ust(double *buf) { b4k_ust = buf; }
int b4_choice(const B4 *b, int first, int n) { int best = first; for (int o = first + 1; o < first + n && o < b->set.no; o++) if (b->k.out[o] > b->k.out[best]) best = o; return best - first; }
int b4_obs_dim(const B4 *b) { return b->set.tr > 0 ? b->set.nx : b->set.ni; }
int b4_act_dim(const B4 *b) { return b->set.no; }
float b4_value(const B4 *b) { const B4K *k = &b->k; return k->out[B4O_V]; }
float b4_surprise(const B4 *b) { const B4K *k = &b->k; return k->out[B4O_PERR]; }
void b4_set_explore(B4 *b, float sigma) { b->explore = sigma < 0 ? 0 : sigma; }
int b4_eye_dim(const B4 *b) { return b->k.eF; }
int b4_eye(B4 *b, const float *obs, float *feat) { B4K *k = &b->k; if (k->eF <= 0) return 0; b4_host(b); b4k_eye_fwd(k, obs + k->s.eyeAt, 0, 1, k->eNowP, k->eNowI, k->eNow); memcpy(feat, k->eNow, sizeof(float) * (size_t)k->eF); return k->eF; }
// The way back through the eye for one picture, on the host: from the gradient at its second layer's numbers (dF) to its filters' and biases' (added into g, laid out as the weights from oE1 on).
static void eye_back1(const B4K *k, const float *img, const float *P1, const float *I1, const float *F, const float *dF, float *dP, float *g) {
  const int C1 = k->eC1, C2 = k->eC2, C3 = k->eC3, W = k->s.eyeW, Hh = k->s.eyeH, W2 = k->eW2, H2 = k->eH2, S2 = W2 * H2, W3 = k->eW3, H3 = k->eH3, S3 = W3 * H3, N1 = k->eN1, pool2 = C3 > 0 && S3 != S2; const float *th = k->th; float *gE1 = g, *gb1 = g + (k->oEb1 - k->oE1), *gE2 = g + (k->oE2 - k->oE1), *gb2 = g + (k->oEb2 - k->oE1), *gE3 = g + (k->oE3 - k->oE1), *gb3 = g + (k->oEb3 - k->oE1);
  const float *F2 = C3 > 0 ? P1 + N1 : F, *d2 = dF; // the second layer's numbers and the gradient at them (two layers: what the eye gives)
  if (C3 > 0) { const float *In = pool2 ? P1 + N1 + C2 * S2 : F2, *I2 = I1 + N1 + C2 * S2; float *dIn = dP + N1, *dd = dIn + C2 * S3; // (dP: N1, then the gradient at the third layer's input, then at the second layer's numbers)
    for (int i = 0; i < C2 * S3; i++) dIn[i] = 0;
    for (int c = 0; c < C3; c++) for (int p = 0; p < S3; p++) { const float dv = F[c * S3 + p] > 0 ? dF[c * S3 + p] : 0.f; if (dv == 0) continue; gb3[c] += dv; const int y0 = p / W3, x0 = p % W3;
      for (int t = 0; t < 9; t++) { const int y = y0 + t / 3 - 1, x = x0 + t % 3 - 1; if (y < 0 || y >= H3 || x < 0 || x >= W3) continue; const int at = y * W3 + x; for (int a = 0; a < C2; a++) { gE3[(c * 9 + t) * C2 + a] += dv * In[a * S3 + at]; dIn[a * S3 + at] += dv * th[k->oE3 + (c * 9 + t) * C2 + a]; } } }
    if (pool2) { for (int i = 0; i < C2 * S2; i++) dd[i] = 0; for (int a = 0; a < C2; a++) for (int p = 0; p < S3; p++) if (In[a * S3 + p] > 0) dd[a * S2 + (int)I2[a * S3 + p]] += dIn[a * S3 + p]; d2 = dd; } else d2 = dIn; }
  for (int i = 0; i < N1; i++) dP[i] = 0;
  for (int c = 0; c < C2; c++) for (int p = 0; p < S2; p++) { const float dv = F2[c * S2 + p] > 0 ? d2[c * S2 + p] : 0.f; if (dv == 0) continue; gb2[c] += dv; const int y0 = p / W2, x0 = p % W2;
    for (int t = 0; t < 9; t++) { const int y = y0 + t / 3 - 1, x = x0 + t % 3 - 1; if (y < 0 || y >= H2 || x < 0 || x >= W2) continue; const int at = y * W2 + x; for (int a = 0; a < C1; a++) { gE2[(c * 9 + t) * C1 + a] += dv * P1[a * S2 + at]; dP[a * S2 + at] += dv * th[k->oE2 + (c * 9 + t) * C1 + a]; } } }
  for (int a = 0; a < C1; a++) for (int p = 0; p < S2; p++) { const float dv = P1[a * S2 + p] > 0 ? dP[a * S2 + p] : 0.f; if (dv == 0) continue; gb1[a] += dv; const int bi = (int)I1[a * S2 + p];
    for (int t = 0; t < 9; t++) { const int y = bi / W + t / 3 - 1, x = bi % W + t % 3 - 1; if (y < 0 || y >= Hh || x < 0 || x >= W) continue; gE1[a * 9 + t] += dv * img[y * W + x]; } }
}
int b4_eye_grad_dim(const B4 *b) { return b->k.eF > 0 ? b->k.oWe - b->k.oE1 : 0; }
int b4_eye_grad(B4 *b, const float *q, const float *right, const float *other, const float *w, float *gOut, float *loss) { B4K *k = &b->k; if (loss) *loss = 0; if (k->eF <= 0) return 0; b4_host(b);
  const int NF = k->eF, N1 = k->eNh, nD = k->eN1 + (k->eC3 > 0 ? k->eC2 * (k->eW3 * k->eH3 + k->eW2 * k->eH2) : 0), nG = k->oWe - k->oE1; const float *obs[3] = {q, right, other}; // (N1: all the eye keeps of a picture; nD: eye_back1's working)
  float *buf = malloc(sizeof(float) * (size_t)(3 * (2 * N1 + 2 * NF) + nD + nG)); if (!buf) abort(); float *P = buf, *I = P + 3 * N1, *F = I + 3 * N1, *dF = F + 3 * NF, *dP = dF + 3 * NF, *g = dP + nD;
  for (int j = 0; j < 3; j++) b4k_eye_fwd(k, obs[j] + k->s.eyeAt, 0, 1, P + j * N1, I + j * N1, F + j * NF);
  double dr = 0, dO = 0; for (int f = 0; f < NF; f++) { const double wf = w ? w[f] : 1.0, a = F[f] - F[NF + f], c = F[f] - F[2 * NF + f]; dr += wf * a * a; dO += wf * c * c; }
  const double S = dr + dO; if (!(S > 1e-20)) { free(buf); return 0; } if (loss) *loss = (float)(dr / S);
  if (!gOut) { free(buf); return 1; }
  const double ka = dO / (S * S), kb = dr / (S * S); // the share's slope along d(q, right), and (less) along d(q, other)
  for (int f = 0; f < NF; f++) { const double wf = w ? w[f] : 1.0, a = 2 * wf * (F[f] - F[NF + f]) * ka, c = 2 * wf * (F[f] - F[2 * NF + f]) * kb; dF[f] = (float)(a - c); dF[NF + f] = (float)-a; dF[2 * NF + f] = (float)c; }
  for (int i = 0; i < nG; i++) g[i] = 0; for (int j = 0; j < 3; j++) eye_back1(k, obs[j] + k->s.eyeAt, P + j * N1, I + j * N1, F + j * NF, dF + j * NF, dP, g);
  memcpy(gOut, g, sizeof(float) * (size_t)nG); free(buf); return 1; }
int b4_eye_learn(B4 *b, const float *q, const float *right, const float *other, const float *w, float rate, float *loss) { B4K *k = &b->k; const int nG = b4_eye_grad_dim(b); if (nG <= 0) { if (loss) *loss = 0; return 0; } if (!(rate > 0)) return b4_eye_grad(b, q, right, other, w, NULL, loss);
  float *g = malloc(sizeof(float) * (size_t)nG); if (!g) abort(); if (!b4_eye_grad(b, q, right, other, w, g, loss)) { free(g); return 0; }
  if (!b->eyeMV) { b->eyeMV = calloc((size_t)(2 * nG), sizeof(float)); if (!b->eyeMV) abort(); b->eyeT = 0; }
  b->eyeT++; const double c1 = 1.0 / (1.0 - pow(0.9, (double)b->eyeT)), c2 = 1.0 / (1.0 - pow(0.999, (double)b->eyeT)); float *m = b->eyeMV, *v = m + nG;
  for (int i = 0; i < nG; i++) { m[i] = 0.9f * m[i] + 0.1f * g[i]; v[i] = 0.999f * v[i] + 0.001f * g[i] * g[i]; k->th[k->oE1 + i] -= rate * (float)((m[i] * c1) / (sqrt(v[i] * c2) + 1e-12)); }
  free(g); return 1; }
int b4_eye_copy(B4 *to, B4 *from) { B4K *a = &to->k, *f = &from->k; const int n = f->oWe - f->oE1; if (f->eF <= 0 || a->eF <= 0 || a->eC1 != f->eC1 || a->eC2 != f->eC2 || a->eC3 != f->eC3 || (a->eC3 > 0 && (a->s.eyeP != 0) != (f->s.eyeP != 0)) || a->oWe - a->oE1 != n) return 0; b4_host(from); b4_host(to); memcpy(a->th + a->oE1, f->th + f->oE1, sizeof(float) * (size_t)n); return 1; }
int b4_eye_save(B4 *b, const char *path) { B4K *k = &b->k; if (k->eF <= 0) return 0; b4_host(b); FILE *f = fopen(path, "wb"); if (!f) return 0; const int32_t h[6] = {0x59453442 /* "B4EY" */, k->eC1, k->eC2, k->eC3, k->eC3 > 0 && k->s.eyeP != 0, k->oWe - k->oE1}; const int ok = fwrite(h, sizeof h, 1, f) == 1 && fwrite(k->th + k->oE1, sizeof(float), (size_t)h[5], f) == (size_t)h[5]; return fclose(f) == 0 && ok; }
int b4_eye_load(B4 *b, const char *path) { B4K *k = &b->k; if (k->eF <= 0) return 0; FILE *f = fopen(path, "rb"); if (!f) return 0; int32_t h[6]; int ok = fread(h, sizeof h, 1, f) == 1 && h[0] == 0x59453442 && h[1] == k->eC1 && h[2] == k->eC2 && h[3] == k->eC3 && h[4] == (k->eC3 > 0 && k->s.eyeP != 0) && h[5] == k->oWe - k->oE1;
  if (ok) { float *w = malloc(sizeof(float) * (size_t)h[5]); if (!w) abort(); ok = fread(w, sizeof(float), (size_t)h[5], f) == (size_t)h[5]; if (ok) { b4_host(b); memcpy(k->th + k->oE1, w, sizeof(float) * (size_t)h[5]); } free(w); } fclose(f); return ok; }
static void eye_key(void *ctx, const float *raw, float *out) { b4_eye((B4 *)ctx, raw, out); }
int b4_eye_shown(B4 *b, struct B4W *m, float rate, int failures) { const float *q, *r, *o; const int c = b4w_cmp(m, &q, &r, &o); if (!c || (failures && c != 2) || b->k.eF != m->ni) return 0; if (!b4_eye_learn(b, q, r, o, m->w, rate, NULL)) return 0; b4w_rekey(m, eye_key, b); return 1; }
int b4_save_path(B4 *b, const char *path) { FILE *f = fopen(path, "wb"); if (!f) return 0; const int ok = b4_save(b, f); return fclose(f) == 0 && ok; }
B4 *b4_load_path(const char *path) { FILE *f = fopen(path, "rb"); if (!f) return NULL; B4 *b = b4_load(f); fclose(f); return b; }
double b4_env_run(B4 *b, const B4Env *env, long steps) {
  float *obs = malloc(sizeof(float) * (size_t)b->set.ni); if (!obs) abort(); float reward = 0; int done = 0; double sum = 0; env->reset(env->ctx, obs);
  for (long t = 0; t < steps; t++) { const float *act = b4_step(b, obs, reward, done); if (!act) { env->reset(env->ctx, obs); reward = 0; done = 0; continue; } env->step(env->ctx, act, obs, &reward, &done); sum += (double)reward; }
  free(obs); return steps > 0 ? sum / (double)steps : 0;
}
void b4_blend(B4 **list, int n) {
  if (n < 2) return; const B4K *k0 = &list[0]->k; const int cnt = k0->oFmu, at[3] = {(int)(k0->th - list[0]->blk), (int)(k0->am - list[0]->blk), (int)(k0->av - list[0]->blk)};
  for (int i = 1; i < n; i++) if (list[i]->nF != list[0]->nF || list[i]->k.oFmu != cnt) { fprintf(stderr, "brain v4: b4_blend needs brains of the same sizes\n"); abort(); }
  // With recognition (B4Set rec) the patterns are blended too: every brain then holds the same pattern in the same place, so the same
  // kind of situation is recognised by the same expert in all of them, and what is averaged into an expert's weights was learned in
  // that expert's situations in every brain (native/findings/brain_v4_recognition.md; not yet measured in meta-training).
  const B4K *k = k0; const int nR = k0->s.rec > 0 && k0->E > 1 ? 4 : 3, off[4] = {at[0], at[1], at[2], nR == 4 ? (int)(k0->recW - list[0]->blk) : 0}, len[4] = {cnt, cnt, cnt, nR == 4 ? k0->E * B4_REC_W : 0};
  int gpu = 1; for (int q = 0; q < nR && gpu; q++) gpu = b4_gpu_blend(list, n, off[q], len[q]); if (gpu) return; // (all or none: the first fails before anything is written)
  for (int i = 0; i < n; i++) b4_host(list[i]);
  // A run of places at a time, each brain's run read straight through (perf line, native/findings/brain_v4_perf.md): every place's sum
  // still starts at 0 and adds the brains in the list's order, then is divided by n, so the bits are those of a place at a time.
  enum { RUN = 512 };
  for (int q = 0; q < nR; q++) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (n * len[q] >= (1 << 18))
#endif
    for (int j0 = 0; j0 < len[q]; j0 += RUN) { const int m = len[q] - j0 < RUN ? len[q] - j0 : RUN; float s[RUN];
      for (int j = 0; j < m; j++) s[j] = 0;
      for (int i = 0; i < n; i++) { const float *p = list[i]->blk + off[q] + j0; for (int j = 0; j < m; j++) s[j] += p[j]; }
      for (int j = 0; j < m; j++) s[j] = s[j] / (float)n;
      for (int i = 0; i < n; i++) memcpy(list[i]->blk + off[q] + j0, s, sizeof(float) * (size_t)m); } }
}
int b4_retune(B4 *b, const char *settings) { B4Set s = b->set; const int ok = b4_set_parse(&s, settings); s.ni = b->set.ni; s.no = b->set.no; s.H = b->set.H; s.T = b->set.T; s.Z = b->set.Z; s.ep = b->set.ep; s.sil = b->set.sil; s.cat = b->set.cat; s.H0 = b->set.H0; s.eye = b->set.eye; s.eye2 = b->set.eye2; s.eyeW = b->set.eyeW; s.eyeH = b->set.eyeH; s.eyeAt = b->set.eyeAt; s.eye3 = b->set.eye3; s.eyeP = b->set.eyeP; s.ex = b->set.ex; s.rec = b->set.rec; s.exShare = b->set.exShare; s.tr = b->set.tr; s.nx = b->set.nx; s.sit = b->set.sit; /* (sit is a size too: room for situations is made by b4_room; bug B7 of native/findings/brain_v4_bugs.md) */ if ((s.recCons > 0) != (b->set.recCons > 0)) s.recCons = b->set.recCons; /* (a slow copy is there or not from birth; how fast it moves may change) */ /* how many experts it has room for is a size too, and so is whether it keeps patterns */ b->set = s; b->base = s; b->k.s = s;
  if (s.frz != 0 && (s.thaw & 8)) { b4_host(b); const B4K *k = &b->k; for (int i = k->oWx; i < k->oUh; i++) if (k->mk[i] == 1.f && k->am[i] == 0 && k->av[i] == 0) k->mk[i] = 2.f; } // (thaw 8) the links into the core that nothing has ever reached: from senses new to this mind
  return ok; }
// More room in a living mind (brain4.h): a new mind with the old one's every float where it belongs and the new places empty.
B4 *b4_room(B4 *b, int ex, int sit) {
  b4_host(b); const B4K *a = &b->k; const int E0 = a->E; B4Set s = b->set; if (ex < E0) ex = E0; if (ex > 32) ex = 32;
  if (E0 <= 1 || !s.exShare || s.rec <= 0 || s.H % ex) return NULL; // (a split core's experts each own a part of it: more of them is another core)
  s.ex = ex; s.sit = sit < 0 ? 0 : sit > 32 ? 32 : sit; Rng none = {1}; B4 *n = b4_new(s, NULL, &none); B4K *c = &n->k; const B4K *k = a; /* (the sizes' names read k) */ const int E1 = c->E, NI = s.ni, NO = s.no, H = s.H;
#define CP(name, cnt) memcpy(c->name, a->name, sizeof(float) * (size_t)(cnt));
  CP(hdr, B4_HDR) CP(in, B4I_N) CP(out, B4O_N) CP(on, NO) CP(pact, NI + H + NO + s.Z) CP(ua, H) CP(h, H) CP(sdv, NI) CP(win, s.T * a->WS) CP(ep, s.ep * B4_EPW)
  CP(omg, E0 * NI * NO) CP(exS, E0 * B4_EXS) CP(recW, E0 * B4_REC_W) CP(recS, E0 * B4_RCS) CP(recG, E0 * (NI + 1)) CP(recB, NI) CP(recM, E0 * 2 * NI) if (s.recCons > 0) { CP(recV, E0 * B4_REC_W) } CP(fgS, E0 * B4_FGS) CP(sgain, NI) if (s.sil > 0) { CP(silS, s.sil + 3) CP(silB, s.sil * (s.T * a->WS + 1)) }
#undef CP
  memcpy(c->recM + E1 * 2 * NI, a->recM + E0 * 2 * NI, sizeof(float) * 2 * (size_t)NI); for (int i = 0; i < E0; i++) for (int j = 0; j < E0; j++) c->recT[i * E1 + j] = a->recT[i * E0 + j]; // (the picture of the senses under any expert is the row after the last; what followed what is a square)
  const int nsit = a->s.sit < s.sit ? a->s.sit : s.sit; if (nsit > 0) { memcpy(c->sitM, a->sitM, sizeof(float) * (size_t)nsit * 2 * NI); memcpy(c->sitS, a->sitS, sizeof(float) * (size_t)nsit * B4_SITS); memcpy(c->sitS + s.sit * B4_SITS, a->sitS + a->s.sit * B4_SITS, sizeof(float) * B4_SITS); memcpy(c->sitF, a->sitF, sizeof(float) * (size_t)NI); memcpy(c->exSit, a->exSit, sizeof(float) * (size_t)E0); }
  // The weights and what is kept beside each (Adam's moments, which links are there): the experts' own blocks grow, the rest is the same.
  const int seg[5][3] = {{0, 0, a->oWmu}, {a->oWmu, c->oWmu, E0 * NO * H}, {a->oSmu, c->oSmu, E0 * NI * NO}, {a->oBmu, c->oBmu, E0 * NO}, {a->oFmu, c->oFmu, E0 * NI * NO}};
  const float *src[4] = {a->th, a->am, a->av, a->mk}; float *dst[4] = {c->th, c->am, c->av, c->mk};
  for (int v = 0; v < 4; v++) { for (int q = 0; q < 5; q++) memcpy(dst[v] + seg[q][1], src[v] + seg[q][0], sizeof(float) * (size_t)seg[q][2]); memcpy(dst[v] + c->oWv, src[v] + a->oWv, sizeof(float) * (size_t)(a->oFmu - a->oWv)); }
  for (int x = E0; x < E1; x++) for (int o = 0; o < NO; o++) for (int u = 0; u < H; u++) if (a->ua[u] == 0) c->mk[c->oWmu + (x * NO + o) * H + u] = a->mk[a->oWmu + o * H + u]; // a unit not alive has no links in the new places either
  n->base = b->base; n->base.ex = s.ex; n->base.sit = s.sit; n->pendR = b->pendR; n->nCont = b->nCont; n->nDisc = b->nDisc; memcpy(n->disc, b->disc, sizeof n->disc); n->rng = b->rng; n->explore = b->explore; return n;
}
B4 *b4_load_pretrained(const char *path) { B4 *b = b4_load_path(path); if (b) { b4_retune(b, "frz=1,lr=0.0003,fastF=3"); b4_fast_clear(b); } return b; }
B4 *b4_with_sil(B4 *b, int sil) {
  if (b->set.sil > 0 || sil < 1) return NULL; b4_host(b); B4Set s = b->set; s.sil = sil > 64 ? 64 : sil; Rng none = {1}; B4 *n = b4_new(s, NULL, &none);
  memcpy(n->blk, b->blk, sizeof(float) * (size_t)b->k.nKeep); /* what a mind keeps is laid out the same up to the stretches, which come last */ for (int i = b->k.nKeep; i < n->k.nKeep; i++) n->blk[i] = 0;
  n->base = b->base; n->base.sil = s.sil; n->pendR = b->pendR; n->nCont = b->nCont; n->nDisc = b->nDisc; memcpy(n->disc, b->disc, sizeof n->disc); n->rng = b->rng; n->explore = b->explore; return n;
}
void b4_fast_clear(B4 *b) { b4_host(b); const B4K *k = &b->k; for (int i = k->oFmu; i < k->P; i++) { k->th[i] = 0; k->am[i] = 0; k->av[i] = 0; } k->hdr[B4H_FG] = 0; k->hdr[B4H_FGAGE] = 0; k->hdr[B4H_FGSUM] = 0; k->hdr[B4H_FGM0] = 0; k->hdr[B4H_FGM1] = 0; if (b->set.fg > 0 && b->set.ex <= 1) { k->hdr[B4H_FGK] = 0; } if (k->E > 1) for (int i = 0; i < k->E * B4_FGS; i++) k->fgS[i] = 0; /* and what its gate (B4Set fg) had found out about them */ for (int i = 0; i < (b->set.sil > 0 ? b->set.sil + 3 : 0); i++) k->silS[i] = 0; /* and the stretches kept for self-imitation (B4Set sil): they were another problem's */ }
// A mind in a file: its settings, then every float it keeps. The same bytes whichever of the CPU and the GPU last thought with it.
// Mind files. Version 6 (magic BIN6, since the 2026-11-25 cleanup): the header, then B4Set whole (setBytes = its size; a later build that
// appends settings reads the shorter set and keeps its own defaults for the rest), twice (set, base), then the mind as before. Version 5
// (BIN5, before) laid B4Set out with the settings the cleanup removed: b4_set_from5 takes each field by name, and a removed one must have
// its old usual value (it was off), else the file is refused with a message. The mind's floats (blk) are laid out as they were.
// The eye line's version 5 (playmix-brain4-image before its merge, 2026-11-26) had eye3, eyeP between eyeFl and dclip: its files hold 116
// settings (eye on, dclip 0: left out) or 117 (dclip written), where the all-rounder's held 114 or 115 (OLD5's last is dclip) or 120 (cr
// settings, refused), so the length tells them apart; the shorter ones lay B4Set out the same in both.
#define B4_OLD5_N (sizeof OLD5 / sizeof OLD5[0])
static int b4_set_from5(B4Set *s, const unsigned char *raw, uint32_t bytes) {
  *s = b4_set_default(); const size_t n = bytes / 4; const int img = n > B4_OLD5_N; if (img) s->dclip = 0.f; // (the eye line's dclip was 0, off, when its file left it out)
  for (size_t i = 0; i < n && i < B4_OLD5_N + 2; i++) {
    if (img && i + 1 >= B4_OLD5_N) { const size_t off = i + 1 == B4_OLD5_N ? offsetof(B4Set, eye3) : i == B4_OLD5_N ? offsetof(B4Set, eyeP) : offsetof(B4Set, dclip); memcpy((char *)s + off, raw + 4 * i, 4); continue; }
    if (OLD5[i].off != B4_GONE_OFF) memcpy((char *)s + OLD5[i].off, raw + 4 * i, 4);
    else { double v; if (OLD5[i].isInt) { int x; memcpy(&x, raw + 4 * i, 4); v = x; } else { float x; memcpy(&x, raw + 4 * i, 4); v = x; }
      if (b4_gone_ok(OLD5[i].k, strlen(OLD5[i].k), v) != 1) { fprintf(stderr, "brain v4: a version 5 mind file uses the removed setting %s=%g: not loaded (native/findings/brain_v4_clean.md)\n", OLD5[i].k, v); return 0; } } }
  return 1;
}
int b4_save(B4 *b, FILE *f) {
  b4_host(b); const uint32_t magic = 0x364e4942u, setBytes = (uint32_t)sizeof(B4Set), ni = (uint32_t)b->set.ni, no = (uint32_t)b->set.no, keep = (uint32_t)b->k.nKeep;
  return fwrite(&magic, 4, 1, f) == 1 && fwrite(&setBytes, 4, 1, f) == 1 && fwrite(&ni, 4, 1, f) == 1 && fwrite(&no, 4, 1, f) == 1 && fwrite(&b->set, setBytes, 1, f) == 1 && fwrite(&b->base, setBytes, 1, f) == 1 && fwrite(&b->pendR, sizeof b->pendR, 1, f) == 1 && fwrite(&b->nCont, sizeof(int), 2 + B4_DISC_MAX, f) == 2 + B4_DISC_MAX && fwrite(&b->rng.s, sizeof b->rng.s, 1, f) == 1 && fwrite(&b->explore, sizeof b->explore, 1, f) == 1 && fwrite(&keep, 4, 1, f) == 1 && fwrite(b->blk, sizeof(float), keep, f) == keep;
}
B4 *b4_load(FILE *f) {
  uint32_t magic, setBytes, ni, no, keep; B4Set set, base; float pend, explore; int spec[2 + B4_DISC_MAX]; Rng rs;
  if (fread(&magic, 4, 1, f) != 1 || (magic != 0x354e4942u && magic != 0x364e4942u) || fread(&setBytes, 4, 1, f) != 1 || setBytes > (magic == 0x354e4942u ? 4 * (B4_OLD5_N + 2) : sizeof(B4Set)) || setBytes < 64 || fread(&ni, 4, 1, f) != 1 || fread(&no, 4, 1, f) != 1) return NULL;
  set = b4_set_default(); base = set; // a mind saved before the latest settings were added has fewer of them (new ones go at B4Set's end): those it lacks are as usual, which is off
  if (magic == 0x354e4942u) { unsigned char r1[4 * (B4_OLD5_N + 2)], r2[sizeof r1]; if (fread(r1, setBytes, 1, f) != 1 || fread(r2, setBytes, 1, f) != 1 || !b4_set_from5(&set, r1, setBytes) || !b4_set_from5(&base, r2, setBytes)) return NULL; } // version 5: by name
  else if (fread(&set, setBytes, 1, f) != 1 || fread(&base, setBytes, 1, f) != 1) return NULL;
  if (fread(&pend, sizeof pend, 1, f) != 1 || fread(spec, sizeof(int), 2 + B4_DISC_MAX, f) != 2 + B4_DISC_MAX || fread(&rs.s, sizeof rs.s, 1, f) != 1 || fread(&explore, sizeof explore, 1, f) != 1 || fread(&keep, 4, 1, f) != 1) return NULL;
  if (set.ni != (int)ni || set.no != (int)no || set.ni < 1 || set.ni > 65536 || set.no < 1 || set.no > 4096 || set.H < 4 || set.H > 1024 || set.T < 2 || set.T > 512 || set.Z < 1 || set.Z > 256 || set.ep < 0 || set.ep > 4096 || set.sil < 0 || set.sil > 64 || set.ex > 32 || (set.ex > 1 && set.H % set.ex)) return NULL;
  Rng none = {1}; B4 *b = b4_new(set, NULL, &none); const uint32_t tail = b->k.E > 1 ? (uint32_t)(b->k.E * B4_FGS) : 0; /* a mind of several experts saved before each had a gate (B4Set fg) lacks those numbers, the last it keeps: unset */ const uint32_t sgN = (uint32_t)set.ni; /* and one saved before the senses' gains (B4Set gainK) lacks those, which come after: 0, none */ if (((uint32_t)b->k.nKeep != keep && (uint32_t)b->k.nKeep != keep + sgN && (uint32_t)b->k.nKeep != keep + sgN + tail) || fread(b->blk, sizeof(float), keep, f) != keep) { b4_free(b); return NULL; }
  b->base = base; b->pendR = pend; memcpy(&b->nCont, spec, sizeof spec); b->rng = rs; b->explore = explore; return b;
}
// ---- The GPU, if it is there (brain4.h) ----
#if defined(__linux__)
#include <dlfcn.h>
#include <unistd.h>
static struct { int on; int (*blend)(int, const int *, int, int); int (*alloc)(int); void (*free_)(int); int (*upload)(int, const float *); int (*download)(int, float *); int (*run)(int, const int *, const B4Set *, const float *const *, float *const *, int, int); } G4;
int b4_gpu_load(const char *path) {
  if (G4.on) return 1;
  char buf[4096]; const char *env = getenv("BRAIN4_CUDA"); if (!env || !*env) env = getenv("GOD_B4_CUDA");
  if (!path && env && *env) path = env;
  if (!path) { const ssize_t n = readlink("/proc/self/exe", buf, sizeof buf - 32); if (n <= 0) return 0; buf[n] = 0; char *sl = strrchr(buf, '/'); if (!sl) return 0; strcpy(sl + 1, "libgodb4cuda.so"); path = buf; }
  void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
  if (!h) { Dl_info di; if (dladdr((void *)(uintptr_t)b4_gpu_load, &di) && di.dli_fname && strlen(di.dli_fname) < sizeof buf - 32) { strcpy(buf, di.dli_fname); char *sl = strrchr(buf, '/'); if (sl) { strcpy(sl + 1, "libgodb4cuda.so"); h = dlopen(buf, RTLD_NOW | RTLD_LOCAL); path = buf; } } } // beside libbrain4.so (a Python process: the program is python)
  if (!h) return 0;
  int (*dims)(int *, int *, int *) = (int (*)(int *, int *, int *))dlsym(h, "b4g_dims"); int (*init)(void) = (int (*)(void))dlsym(h, "b4g_init");
  int ni = 0, no = 0, sb = 0; if (!dims || !init || !dims(&ni, &no, &sb) || sb != (int)sizeof(B4Set)) { fprintf(stderr, "brain v4: %s was built for another core; the CPU thinks instead\n", path); return 0; }
  if (init() != 0) return 0; // no CUDA GPU
  G4.alloc = (int (*)(int))dlsym(h, "b4g_alloc"); G4.free_ = (void (*)(int))dlsym(h, "b4g_free"); G4.upload = (int (*)(int, const float *))dlsym(h, "b4g_upload"); G4.download = (int (*)(int, float *))dlsym(h, "b4g_download");
  G4.run = (int (*)(int, const int *, const B4Set *, const float *const *, float *const *, int, int))dlsym(h, "b4g_run");
  G4.blend = (int (*)(int, const int *, int, int))dlsym(h, "b4g_blend");
  G4.on = G4.alloc && G4.free_ && G4.upload && G4.download && G4.run; return G4.on;
}
int b4_gpu_on(void) { return G4.on; }
void b4_host(B4 *b) { if (b->onGpu && b->slot >= 0) { if (G4.download(b->slot, b->blk) != 0) abort(); b->onGpu = 0; } }
static void b4_gpu_drop(B4 *b) { if (b->slot >= 0 && G4.on) G4.free_(b->slot); b->slot = -1; }
static double g4Thoughts, g4Launches, g4Ms;
void b4_gpu_stats(double *thoughts, double *launches, double *ms) { *thoughts = g4Thoughts; *launches = g4Launches; *ms = g4Ms; }
void b4_gpu_run(B4 **list, int n) {
  const double t0 = b4_now_ms(); g4Thoughts += n; g4Launches += 1;
  enum { CHUNK = 1024 }; int slots[CHUNK]; B4Set sets[CHUNK]; const float *ins[CHUNK]; float *outs[CHUNK];
  for (int at = 0; at < n; at += CHUNK) { const int m = n - at < CHUNK ? n - at : CHUNK; int inN = 0, outN = 0; // the longest input and output among them: each brain's place in the launch's buffers
    for (int i = 0; i < m; i++) { B4 *b = list[at + i];
      if (b->k.eC3 > 0) { fprintf(stderr, "brain v4: an eye of three layers (eye3) runs on the CPU only for now\n"); abort(); }
      if (b->slot < 0) { b->slot = G4.alloc(b->nF); if (b->slot < 0) { fprintf(stderr, "brain v4: the GPU has no room for another brain\n"); abort(); } b->onGpu = 0; }
      if (!b->onGpu && G4.upload(b->slot, b->blk) != 0) abort();
      slots[i] = b->slot; sets[i] = b->set; ins[i] = b->k.in; outs[i] = b->k.out; { const int a = B4I_FLOATS(b->set.ni, b->set.no), o = B4O_FLOATS(b->set.no); if (a > inN) inN = a; if (o > outN) outN = o; } }
    if (G4.run(m, slots, sets, ins, outs, inN, outN) != 0) abort();
    for (int i = 0; i < m; i++) list[at + i]->onGpu = 1; }
  g4Ms += b4_now_ms() - t0;
}
static int b4_gpu_blend(B4 **list, int n, int off, int cnt) { if (!G4.on || !G4.blend || n > 8192) return 0; int *slots = malloc(sizeof(int) * (size_t)n); if (!slots) abort(); int ok = 1; for (int i = 0; i < n; i++) { if (!list[i]->onGpu || list[i]->slot < 0) ok = 0; slots[i] = list[i]->slot; } if (ok) ok = G4.blend(n, slots, off, cnt) == 0; free(slots); return ok; }
#else
static int b4_gpu_blend(B4 **list, int n, int off, int cnt) { (void)list; (void)n; (void)off; (void)cnt; return 0; }
int b4_gpu_load(const char *path) { (void)path; return 0; }
int b4_gpu_on(void) { return 0; }
void b4_host(B4 *b) { (void)b; }
void b4_gpu_run(B4 **list, int n) { for (int i = 0; i < n; i++) b4_run(list[i]); }
void b4_gpu_stats(double *thoughts, double *launches, double *ms) { *thoughts = *launches = *ms = 0; }
static void b4_gpu_drop(B4 *b) { (void)b; }
#endif
