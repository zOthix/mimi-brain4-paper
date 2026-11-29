// libbrain4's skill library: brain4_skill.h says what it is. Nothing here knows any task.
#include "brain4_skill.h"
#include "brain4.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

B4SSet b4s_set_default(void) { B4SSet s = {16, 8, 2, 3, 8, 32, 64, 0.5f, 0.5f, 2.f, 0.1f, 0.3f, 0.2f, 3.f, 0.5f, 0.9f, 128.f, 0, 0, 0.1f}; s.obsw = 0.5f; s.obsn = 8; s.ok = 0; s.fp = 0; s.snap = 128; s.fpz = 3.f; s.slpW = 1.f; s.slpZ = 3.f; s.slpC = 1; s.base = 16; s.needZ = 5.f; return s; }
int b4s_set_parse(B4SSet *s, const char *t) {
  while (t && *t) { const char *eq = strchr(t, '='); if (!eq) return 0; char nm[16] = {0}; if (eq - t > 15) return 0; memcpy(nm, t, (size_t)(eq - t)); const char *v = eq + 1;
    if (!strcmp(nm, "kinds")) s->kinds = atoi(v); else if (!strcmp(nm, "slots")) s->slots = atoi(v); else if (!strcmp(nm, "len")) s->len = atoi(v); else if (!strcmp(nm, "hz")) s->hz = atoi(v);
    else if (!strcmp(nm, "tries")) s->tries = atoi(v); else if (!strcmp(nm, "win")) s->win = atoi(v); else if (!strcmp(nm, "warm")) s->warm = atoi(v); else if (!strcmp(nm, "rad")) s->rad = (float)atof(v);
    else if (!strcmp(nm, "gam")) s->gam = (float)atof(v); else if (!strcmp(nm, "z")) s->z = (float)atof(v); else if (!strcmp(nm, "marg")) s->marg = (float)atof(v); else if (!strcmp(nm, "use")) s->use = (float)atof(v);
    else if (!strcmp(nm, "tryp")) s->tryp = (float)atof(v); else if (!strcmp(nm, "zd")) s->zd = (float)atof(v); else if (!strcmp(nm, "adm")) s->adm = (float)atof(v); else if (!strcmp(nm, "sure")) s->sure = (float)atof(v); else if (!strcmp(nm, "hold")) s->hold = (float)atof(v); else if (!strcmp(nm, "sel")) s->sel = atoi(v); else if (!strcmp(nm, "floor")) s->floor = (float)atof(v); else if (!strcmp(nm, "obsw")) s->obsw = (float)atof(v); else if (!strcmp(nm, "obsn")) s->obsn = atoi(v); else if (!strcmp(nm, "ok")) s->ok = atoi(v); else if (!strcmp(nm, "fp")) s->fp = atoi(v); else if (!strcmp(nm, "snap")) s->snap = atoi(v); else if (!strcmp(nm, "fpz")) s->fpz = (float)atof(v); else if (!strcmp(nm, "fpp")) s->fpp = atoi(v); else if (!strcmp(nm, "lead")) s->lead = (float)atof(v); else if (!strcmp(nm, "inh")) s->inh = atoi(v); else if (!strcmp(nm, "slp")) s->slp = (float)atof(v); else if (!strcmp(nm, "slpN")) s->slpN = atoi(v); else if (!strcmp(nm, "need")) s->need = atoi(v); else if (!strcmp(nm, "base")) s->base = atoi(v); else if (!strcmp(nm, "needZ")) s->needZ = (float)atof(v); else if (!strcmp(nm, "slpW")) s->slpW = (float)atof(v); else if (!strcmp(nm, "slpZ")) s->slpZ = (float)atof(v); else if (!strcmp(nm, "slpC")) s->slpC = atoi(v); else if (!strcmp(nm, "grow")) s->grow = atoi(v); else if (!strcmp(nm, "abs")) s->abs = atoi(v); else if (!strcmp(nm, "hyp")) s->hyp = (float)atof(v);
    else if (!strcmp(nm, "skip")) { s->skip = 0; const char *p = v; while (*p && *p != ',') { s->skip |= 1u << atoi(p); while (*p && *p != ':' && *p != ',') p++; if (*p == ':') p++; } } // skip=2:3
    else return 0; t = strchr(v, ','); if (t) t++; }
  return 1; }
#define B4S_GT 64                                       // (need) a kind's split sums are kept for each first act apart (the act's token, folded into this many rows)
#define B4S_GS(ni) ((size_t)B4S_GT * (3 * (size_t)(ni) + 3))
static void b4s_fix(B4SSet *s) { if (s->kinds < 1) s->kinds = 1; if (s->kinds > 1024) s->kinds = 1024; if (s->slots < 3) s->slots = 3; if (s->slots > 64) s->slots = 64; if (s->len < 1) s->len = 1; if (s->len > B4S_LMAX) s->len = B4S_LMAX;
  if (s->hz < 0) s->hz = 0; if (s->hz > B4S_PEND - 2 - B4S_LMAX) s->hz = B4S_PEND - 2 - B4S_LMAX; if (s->tries < 2) s->tries = 2; if (s->win < s->tries) s->win = s->tries; if (s->use > 0.98f) s->use = 0.98f; if (s->use < 0) s->use = 0; if (s->tryp < 0) s->tryp = 0; if (s->fp < 0 || s->slots > B4S_FPS || !s->sel) s->fp = 0; if (s->fp > 8) s->fp = 8; if (s->snap < 8) s->snap = 8; if (s->need && (s->ok || s->fp)) s->need = 0; if (s->need && s->base > s->kinds - 2) s->base = s->kinds > 2 ? s->kinds - 2 : 1; if (s->base < 1) s->base = 1; }
void b4s_reset(B4S *s) { const size_t K = (size_t)s->s.kinds; s->nK = 0; s->t = 0; s->cur = -1; memset(s->mu, 0, sizeof(float) * (size_t)s->ni); memset(s->var, 0, sizeof(float) * (size_t)s->ni); memset(s->cen, 0, sizeof(float) * K * (size_t)s->ni);
  memset(s->kn, 0, sizeof(long) * K); memset(s->fm, 0, sizeof(float) * K); memset(s->fv, 0, sizeof(float) * K); memset(s->fn, 0, sizeof(long) * K); memset(s->ep, 0, sizeof(int) * K); memset(s->cal, 0, sizeof(int) * K); memset(s->sk, 0, sizeof(B4SSkill) * K * (size_t)s->s.slots); memset(s->pend, 0, sizeof s->pend); memset(s->open, 0, sizeof s->open); s->kNow = 0; s->otok = s->mytok = -1; s->nSaw = s->nSawFormed = s->nSawRuns = 0; s->nKept = s->nBack = s->nBackOther = 0; if (s->s.fp) { const size_t W = K * (size_t)s->s.fp; memset(s->wd, 0, sizeof(B4SWorld) * W); memset(s->fE, 0, sizeof(float) * K * W); memset(s->fV, 0, sizeof(float) * K * W); memset(s->fC, 0, sizeof(int) * K * W); memset(s->fcool, 0, sizeof(int) * K); memset(s->fpn, 0, sizeof(long) * K); for (size_t q = 0; q < K; q++) s->fEl[q] = 1.f; memset(s->pm, 0, sizeof(float) * K * B4S_FPT); memset(s->pn, 0, sizeof(int) * K * B4S_FPT); for (size_t q = 0; q < K; q++) s->cw[q] = -1; memset(s->lC, 0, sizeof(int) * K); memset(s->lE, 0, sizeof(float) * K); memset(s->lV, 0, sizeof(float) * K); } s->nGen = 0; s->nJoin = s->nGenOff = s->nHyp = 0; for (size_t q = 0; q < K; q++) s->par[q] = -1; memset(s->kid, 0, sizeof(int) * K); memset(s->gs, 0, sizeof(float) * K * B4S_GS(s->ni)); memset(s->gx, 0, sizeof(float) * B4S_PEND * (size_t)s->ni); s->nRoot = 0; s->nSplit = s->nMerge = 0; s->press = 0; s->nSleep = s->nDream = 0;
  s->nCut = s->nUse = s->nTry = s->nFree = s->nDriven = s->nSwitch = s->nCrown = s->nDemote = s->nReturn = s->nFormed = s->nDoubt = s->nRetired = 0; }
B4S *b4s_new(int ni, B4SSet set, uint32_t seed) { B4S *s = calloc(1, sizeof *s); if (!s || ni < 1) { free(s); return NULL; } b4s_fix(&set); s->s = set; s->ni = ni; s->r.s = seed * 2654435761u + 77u; const size_t K = (size_t)set.kinds;
  s->mu = malloc(sizeof(float) * (size_t)ni); s->var = malloc(sizeof(float) * (size_t)ni); s->cen = malloc(sizeof(float) * K * (size_t)ni); s->kn = malloc(sizeof(long) * K); s->fm = malloc(sizeof(float) * K); s->fv = malloc(sizeof(float) * K); s->fn = malloc(sizeof(long) * K); s->ep = malloc(sizeof(int) * K); s->cal = malloc(sizeof(int) * K);
  s->par = malloc(sizeof(int) * K); s->kid = malloc(sizeof(int) * K); s->gs = malloc(sizeof(float) * K * B4S_GS(ni)); s->gx = malloc(sizeof(float) * B4S_PEND * (size_t)ni); if (!s->par || !s->kid || !s->gs || !s->gx) abort();
  s->trace = getenv("B4S_TRACE") != NULL; s->sk = malloc(sizeof(B4SSkill) * K * (size_t)set.slots); if (!s->mu || !s->var || !s->cen || !s->kn || !s->fm || !s->fv || !s->fn || !s->sk) abort(); if (set.fp) { const size_t W = K * (size_t)set.fp; s->wd = malloc(sizeof(B4SWorld) * W); s->fE = malloc(sizeof(float) * K * W); s->fV = malloc(sizeof(float) * K * W); s->fC = malloc(sizeof(int) * K * W); s->fEl = malloc(sizeof(float) * K); s->fcool = malloc(sizeof(int) * K); s->fpn = malloc(sizeof(long) * K); s->pm = malloc(sizeof(float) * K * B4S_FPT); s->pn = malloc(sizeof(int) * K * B4S_FPT); s->cw = malloc(sizeof(int) * K); s->lC = malloc(sizeof(int) * K); s->lE = malloc(sizeof(float) * K); s->lV = malloc(sizeof(float) * K); if (!s->pm || !s->pn || !s->cw || !s->lC || !s->lE || !s->lV) abort(); if (!s->wd || !s->fE || !s->fV || !s->fC || !s->fEl || !s->fcool || !s->fpn) abort(); } b4s_reset(s); return s; }
B4S *b4s_create(int ni, const char *settings, uint32_t seed) { B4SSet set = b4s_set_default(); if (settings && *settings && !b4s_set_parse(&set, settings)) return NULL; return b4s_new(ni, set, seed); }
void b4s_free(B4S *s) { if (!s) return; free(s->mu); free(s->var); free(s->cen); free(s->kn); free(s->fm); free(s->fv); free(s->fn); free(s->ep); free(s->cal); free(s->sk); free(s->wd); free(s->fE); free(s->fV); free(s->fC); free(s->fEl); free(s->fcool); free(s->fpn); free(s->pm); free(s->pn); free(s->cw); free(s->lC); free(s->lE); free(s->lV); free(s->par); free(s->kid); free(s->gs); free(s->gx); free(s); }

// --- save and load: the struct as it is, then every array (the same machine and build; a file of another build is refused by its sizes)
#define B4S_MAGIC 0x42345331u
static int b4s_io(B4S *s, FILE *f, int wr) { const size_t K = (size_t)s->s.kinds, ni = (size_t)s->ni, W = K * (size_t)s->s.fp; int ok = 1;
#define IO(p, n) ok = ok && (wr ? fwrite((p), sizeof *(p), (n), f) : fread((p), sizeof *(p), (n), f)) == (n)
  IO(s->mu, ni); IO(s->var, ni); IO(s->cen, K * ni); IO(s->kn, K); IO(s->fm, K); IO(s->fv, K); IO(s->fn, K); IO(s->ep, K); IO(s->cal, K); IO(s->sk, K * (size_t)s->s.slots); IO(s->par, K); IO(s->kid, K); IO(s->gs, K * B4S_GS(ni)); IO(s->gx, B4S_PEND * ni);
  if (s->s.fp) { IO(s->wd, W); IO(s->fE, K * W); IO(s->fV, K * W); IO(s->fC, K * W); IO(s->fEl, K); IO(s->fcool, K); IO(s->fpn, K); IO(s->pm, K * B4S_FPT); IO(s->pn, K * B4S_FPT); IO(s->cw, K); IO(s->lC, K); IO(s->lE, K); IO(s->lV, K); }
#undef IO
  return ok; }
int b4s_save(const B4S *s, const char *path) { FILE *f = fopen(path, "wb"); if (!f) return 0; const uint32_t head[4] = {B4S_MAGIC, (uint32_t)sizeof(B4S), (uint32_t)sizeof(B4SSkill), (uint32_t)s->ni};
  int ok = fwrite(head, sizeof head, 1, f) == 1 && fwrite(s, sizeof *s, 1, f) == 1 && b4s_io((B4S *)s, f, 1); return fclose(f) == 0 && ok; }
B4S *b4s_load(const char *path) { FILE *f = fopen(path, "rb"); if (!f) return NULL; uint32_t head[4]; B4S img; B4S *s = NULL;
  if (fread(head, sizeof head, 1, f) == 1 && head[0] == B4S_MAGIC && head[1] == sizeof(B4S) && head[2] == sizeof(B4SSkill) && fread(&img, sizeof img, 1, f) == 1 && img.ni == (int)head[3] && (s = b4s_new(img.ni, img.s, 0)) != NULL) {
    B4S keep = *s; *s = img; s->mu = keep.mu; s->var = keep.var; s->cen = keep.cen; s->kn = keep.kn; s->fm = keep.fm; s->fv = keep.fv; s->fn = keep.fn; s->ep = keep.ep; s->cal = keep.cal; s->sk = keep.sk; s->wd = keep.wd; s->fE = keep.fE; s->fV = keep.fV; s->fEl = keep.fEl; s->fC = keep.fC; s->fcool = keep.fcool; s->fpn = keep.fpn; s->pm = keep.pm; s->pn = keep.pn; s->cw = keep.cw; s->lC = keep.lC; s->lE = keep.lE; s->lV = keep.lV; s->par = keep.par; s->kid = keep.kid; s->gs = keep.gs; s->gx = keep.gx; s->trace = keep.trace;
    if (memcmp(&s->s, &keep.s, sizeof keep.s) || !b4s_io(s, f, 0)) { b4s_free(s); s = NULL; } }
  fclose(f); return s; }

// --- the kind: which cluster of the senses this is
static int b4s_skipped(const B4S *s, int i) { return i < 32 && (s->s.skip >> i & 1u); }
static void b4s_seen(B4S *s, const float *x) { s->t++; const float a = 1.f / (float)(s->t < 2000 ? s->t : 2000); for (int i = 0; i < s->ni; i++) { const float d = x[i] - s->mu[i]; s->mu[i] += a * d; s->var[i] = (1.f - a) * (s->var[i] + a * d * d); } }
static float b4s_dist(const B4S *s, int k, const float *x, int *used) { const float *c = s->cen + (size_t)k * (size_t)s->ni; float d = 0; int n = 0; for (int i = 0; i < s->ni; i++) { if (b4s_skipped(s, i) || s->var[i] < 1e-8f) continue; const float e = x[i] - c[i]; d += e * e / (s->var[i] + 1e-4f); n++; } if (used) *used = n; return n ? d / (float)n : d; }
static void b4s_met(B4S *s, int k, const float *x) { float *c = s->cen + (size_t)k * (size_t)s->ni; const long n = ++s->kn[k]; const float a = n < 100 ? 1.f / (float)n : 0.01f; for (int i = 0; i < s->ni; i++) c[i] += a * (x[i] - c[i]); }
static int b4s_half(const B4S *s, int k, const float *x) { int best = -1; float bd = 1e30f; for (int q = 0; q < s->nK; q++) if (s->par[q] == k) { const float d = b4s_dist(s, q, x, NULL); if (d < bd) { bd = d; best = q; } } return best; } // the nearer of a kind's two halves
static int b4s_place(B4S *s) { for (int q = 0; q < s->nK; q++) if (s->par[q] == -2) return q; return s->nK < s->s.kinds ? s->nK++ : -1; } // room for a kind: an emptied place, else a new one
static int b4s_kind(B4S *s, const float *x) {
  if (s->s.ok) { const int k = s->otok + 1 < s->s.kinds ? s->otok + 1 : s->s.kinds - 1; s->nK = s->s.kinds; s->kn[k]++; return k; } // ok: the kind is what the other was last seen to do (0: nothing seen yet)
  if (s->nK == 0) { s->nK = 1; s->nRoot = 1; memcpy(s->cen, x, sizeof(float) * (size_t)s->ni); }
  if (s->s.kinds <= 1 || s->t <= s->s.warm) { s->kn[0]++; return 0; }
  int best = 0, used = 0; float bd = 1e30f;
  for (int k = 0; k < s->nK; k++) { if (s->par[k] != -1) continue; const float d = b4s_dist(s, k, x, &used); if (d < bd) { bd = d; best = k; } } // the coarse kinds (a half is reached through its kind)
  if (used && bd > s->s.rad && s->nRoot < (s->s.need ? s->s.base : s->s.kinds)) { const int par = best, at = b4s_place(s); if (at >= 0) { best = at; s->nRoot++; s->par[best] = -1; s->kid[best] = 0; memcpy(s->cen + (size_t)best * (size_t)s->ni, x, sizeof(float) * (size_t)s->ni); s->kn[best] = 1; if (s->s.slpN > 0) s->press += 4.f; /* a situation never met: as much pressure as the most surprising outcome */
    if (s->s.need) { memset(s->sk + (size_t)best * (size_t)s->s.slots, 0, sizeof(B4SSkill) * (size_t)s->s.slots); s->fm[best] = s->fv[best] = 0; s->fn[best] = 0; memset(s->gs + (size_t)best * B4S_GS(s->ni), 0, sizeof(float) * B4S_GS(s->ni)); }
    if (s->s.inh > 0) { // (inh) a new kind begins with what the nearest kind knows, as a thin record (at most inh tries each): its own tries soon outweigh it
      memcpy(s->sk + (size_t)best * (size_t)s->s.slots, s->sk + (size_t)par * (size_t)s->s.slots, sizeof(B4SSkill) * (size_t)s->s.slots); B4SSkill *q = s->sk + (size_t)best * (size_t)s->s.slots;
      for (int j = 0; j < s->s.slots; j++) { if (q[j].n > s->s.inh) q[j].n = s->s.inh; q[j].uses = 0; q[j].held = 0; q[j].called = 0; q[j].judged = 0; }
      s->fm[best] = s->fm[par]; s->fv[best] = s->fv[par]; s->fn[best] = s->fn[par] < s->s.inh ? s->fn[par] : s->s.inh; }
    return best; } }
  b4s_met(s, best, x); while (s->kid[best]) { const int h = b4s_half(s, best, x); if (h < 0) break; best = h; b4s_met(s, best, x); } // down to the half it is in (every kind on the way has met it)
  return best; }
static int b4s_kind_of(const B4S *s, const float *x) { if (s->s.kinds <= 1 || s->nK < 2) return 0; int best = 0; float bd = 1e30f;
  for (int k = 0; k < s->nK; k++) { if (s->par[k] != -1) continue; const float d = b4s_dist(s, k, x, NULL); if (d < bd) { bd = d; best = k; } }
  while (s->kid[best]) { const int h = b4s_half(s, best, x); if (h < 0) break; best = h; } return best; }
static B4SSkill *b4s_sk(const B4S *s, int k); static int b4s_same(const B4SSkill *q, const uint8_t *tok, int len);
// GROWING BY NEED (need 1; brain4_skill.h). b4s_need: what a settled run brought (against acting freely there, in spreads) is summed against
// where in the kind the run began, for each first act apart; when the two go together along a sense beyond chance (the same act brings
// different things in two parts of the kind) the kind is split there.
static double b4s_worth(const B4S *s, int k, int *tok0) { const B4SSkill *sk = b4s_sk(s, k); int top = -1; for (int j = 0; j < s->s.slots; j++) if (sk[j].st && sk[j].n >= s->s.tries && (top < 0 || sk[j].m > sk[top].m)) top = j; *tok0 = top < 0 ? -1 : sk[top].tok[0] + 256 * sk[top].len; return top >= 0 && sk[top].m > s->fm[k] ? (double)s->kn[k] * (double)(sk[top].m - s->fm[k]) : 0.0; }
static void b4s_merge(B4S *s, int p, int a, int b) { B4SSkill *P = b4s_sk(s, p); const int hs[2] = {a, b}; double fn = 0, fm = 0, fv = 0; // the two halves' records go back into their kind, pooled; the halves' places are emptied
  for (int j = 0; j < s->s.slots; j++) { P[j].n = 0; P[j].m = 0; } // (what the kind held is what its halves began with: their records now stand for it)
  for (int h = 0; h < 2; h++) { const B4SSkill *C = b4s_sk(s, hs[h]); fn += (double)s->fn[hs[h]]; fm += (double)s->fn[hs[h]] * (double)s->fm[hs[h]]; fv += (double)s->fn[hs[h]] * (double)s->fv[hs[h]];
    for (int j = 0; j < s->s.slots; j++) { if (!C[j].st || C[j].n < 1) continue; int at = -1, low = -1; for (int q = 0; q < s->s.slots; q++) { if (P[q].st && b4s_same(P + q, C[j].tok, C[j].len)) { at = q; break; } if (!P[q].st || P[q].n == 0) { if (low < 0 || !P[q].st) low = q; } }
      if (at < 0) { if (low < 0) continue; at = low; P[at] = C[j]; P[at].n = 0; P[at].m = 0; P[at].uses = P[at].held = P[at].called = 0; P[at].judged = 0; }
      const int n = P[at].n + C[j].n; P[at].m = (P[at].m * (float)P[at].n + C[j].m * (float)C[j].n) / (float)n; if (P[at].n == 0) { P[at].v = C[j].v; P[at].mf = C[j].mf; } P[at].n = n > s->s.win ? s->s.win : n; } }
  for (int j = 0; j < s->s.slots; j++) if (P[j].st && P[j].n == 0) memset(P + j, 0, sizeof *P); // (a skill neither half kept)
  if (fn > 0) { s->fm[p] = (float)(fm / fn); s->fv[p] = (float)(fv / fn); s->fn[p] = (long)fn; } s->kid[p] = 0; memset(s->gs + (size_t)p * B4S_GS(s->ni), 0, sizeof(float) * B4S_GS(s->ni));
  for (int h = 0; h < 2; h++) { s->par[hs[h]] = -2; s->kid[hs[h]] = 0; s->kn[hs[h]] = 0; } s->nMerge++; }
static int b4s_evict(B4S *s) { int bp = -1, ba = -1, bb = -1; double bw = 0; // the pair of halves worth least, once both have been met a while
  for (int p = 0; p < s->nK; p++) { if (!s->kid[p] || s->par[p] == -2) continue; int a = -1, b = -1; for (int q = 0; q < s->nK; q++) if (s->par[q] == p) { if (a < 0) a = q; else b = q; } if (a < 0 || b < 0 || s->kid[a] || s->kid[b] || s->kn[a] + s->kn[b] < 4 * (long)s->s.win) continue;
    int ta, tb; double w = b4s_worth(s, a, &ta) + b4s_worth(s, b, &tb); if (ta == tb) w = 0; if (bp < 0 || w < bw) { bp = p; ba = a; bb = b; bw = w; } }
  if (bp < 0) return 0; b4s_merge(s, bp, ba, bb); return 1; }
static void b4s_need(B4S *s, int k, int tok, const float *x, float r) { const int ni = s->ni; float *g = s->gs + (size_t)k * B4S_GS(ni) + (size_t)(tok & (B4S_GT - 1)) * (3 * (size_t)ni + 3); const float *c = s->cen + (size_t)k * (size_t)ni;
  for (int i = 0; i < ni; i++) { const float d = x[i] - c[i]; g[i] += d; g[ni + i] += d * r; g[2 * ni + i] += d * d; } g[3 * ni] += 1; g[3 * ni + 1] += r; g[3 * ni + 2] += r * r;
  const float n = g[3 * ni]; if (n < (float)(2 * s->s.tries) || ((long)n & 3)) return; const float vr = g[3 * ni + 2] - g[3 * ni + 1] * g[3 * ni + 1] / n; if (vr < 1e-6f * n) return;
  int bi = -1; float bt = 0; for (int i = 0; i < ni; i++) { if (b4s_skipped(s, i) || s->var[i] < 1e-8f) continue; const float vx = g[2 * ni + i] - g[i] * g[i] / n; if (vx < 1e-8f * n) continue; const float t = fabsf((g[ni + i] - g[i] * g[3 * ni + 1] / n) / sqrtf(vx * vr)) * sqrtf(n); if (t > bt) { bt = t; bi = i; } }
  if (s->trace && !((long)n & 127)) fprintf(stderr, "b4s need kind %d runs %d best sense %d t %.1f\n", k, (int)n, bi, (double)bt);
  if (bi < 0 || bt < s->s.needZ) return;
  int room = s->s.kinds - s->nK; for (int q = 0; q < s->nK; q++) room += s->par[q] == -2; if (room < 2 && !(b4s_evict(s) && s->par[k] != -2 && !s->kid[k])) { if (room < 2) return; } // (no room and no pair old enough to give up: the split waits)
  room = s->s.kinds - s->nK; for (int q = 0; q < s->nK; q++) room += s->par[q] == -2; if (room < 2 || s->par[k] == -2) return;
  const float mean = c[bi] + g[bi] / n, sd = sqrtf((g[2 * ni + bi] - g[bi] * g[bi] / n) / n); const int inh = s->s.inh > 0 ? s->s.inh : 4;
  for (int h = 0; h < 2; h++) { const int at = b4s_place(s); if (at < 0) return; memcpy(s->cen + (size_t)at * (size_t)ni, c, sizeof(float) * (size_t)ni); s->cen[(size_t)at * (size_t)ni + (size_t)bi] = mean + (h ? -sd : sd); s->par[at] = k; s->kid[at] = 0; s->kn[at] = 8; s->ep[at] = 0; s->cal[at] = 0;
    memcpy(b4s_sk(s, at), b4s_sk(s, k), sizeof(B4SSkill) * (size_t)s->s.slots); B4SSkill *q = b4s_sk(s, at); for (int j = 0; j < s->s.slots; j++) { if (q[j].n > inh) q[j].n = inh; q[j].uses = 0; q[j].held = 0; q[j].called = 0; q[j].judged = 0; }
    s->fm[at] = s->fm[k]; s->fv[at] = s->fv[k]; s->fn[at] = s->fn[k] < inh ? s->fn[k] : inh; memset(s->gs + (size_t)at * B4S_GS(ni), 0, sizeof(float) * B4S_GS(ni)); }
  s->kid[k] = 1; s->nSplit++; if (s->s.slpN > 0) s->press += 4.f; if (s->trace) fprintf(stderr, "b4s split kind %d along sense %d (t %.1f over %d runs)\n", k, bi, (double)bt, (int)n); }

// --- a kind's skills
static void b4s_ev(const B4S *s, const char *what, int k, const B4SSkill *q, float bar) { if (!s->trace) return; fprintf(stderr, "B4S t %ld kind %d %s [", s->t, k, what); for (int j = 0; j < q->len; j++) fprintf(stderr, "%s%d", j ? " " : "", q->tok[j]); fprintf(stderr, "] n %d mean %.3f latest %.3f record %.3f against %.3f\n", q->n, (double)q->m, (double)q->mf, (double)q->rec, (double)bar); }
static B4SSkill *b4s_sk(const B4S *s, int k) { return s->sk + (size_t)k * (size_t)s->s.slots; }
static int b4s_champ(const B4S *s, int k) { const B4SSkill *q = b4s_sk(s, k); for (int i = 0; i < s->s.slots; i++) if (q[i].st == B4S_CHAMP) return i; return -1; }
static float b4s_neff(const B4S *s, long n) { return (float)(n < 1 ? 1 : n > s->s.win ? s->s.win : n); }
static float b4s_var(const B4S *s, int k, const B4SSkill *q) { const float fv = s->fv[k], n = (float)(q->n < s->s.win ? q->n : s->s.win); return (n * q->v + 4.f * fv) / (n + 4.f); } // a spread from few tries leans on the kind's own (as if 4 tries of that spread had been seen first): where outcomes do not vary a lead is sure after 2 tries, where they vary by chance it takes many
// what a challenger must beat: the champion, or where there is none what the mind does freely. Its mean, the variance of that mean, the spread of an outcome.
static void b4s_bar(const B4S *s, int k, float *m, float *vm, float *sd) { const int c = b4s_champ(s, k); if (c >= 0) { const B4SSkill *q = b4s_sk(s, k) + c; const float v = b4s_var(s, k, q); *m = q->m; *vm = v / b4s_neff(s, q->n); *sd = sqrtf(v); }
  else { *m = s->fm[k]; *vm = s->fv[k] / b4s_neff(s, s->fn[k]); *sd = sqrtf(s->fv[k]); } }
static void b4s_stat(const B4S *s, B4SSkill *q, float G) { const float a = 1.f / b4s_neff(s, (long)q->n + 1), d = G - q->m; q->m += a * d; q->v = (1.f - a) * (q->v + a * d * d);
  const float af = 1.f / (float)(q->n + 1 < s->s.tries ? q->n + 1 : s->s.tries); q->mf += af * (G - q->mf); q->n++; }
static void b4s_retire(B4S *s, int k, B4SSkill *q) { s->nRetired++; if (q->fast || q->m > s->fm[k]) { q->st = B4S_RES; if (!q->fast) q->rec = q->m; q->fast = 0; } else memset(q, 0, sizeof *q); } // (one that came back and failed keeps its record)
// a challenger after one more try: does it take the champion's place, stay, or go
static void b4s_judge(B4S *s, int k, int i) { B4SSkill *sk = b4s_sk(s, k), *q = sk + i; const int base = q->fast ? (s->s.tries + 1) / 2 : s->s.tries;
  if (q->n < 2) return;
  float bm, bvm, bsd; b4s_bar(s, k, &bm, &bvm, &bsd); const float lead = q->m - bm, se = sqrtf(b4s_var(s, k, q) / b4s_neff(s, q->n) + bvm);
  if (lead > s->s.marg * bsd + s->s.z * se) { const int c = b4s_champ(s, k); b4s_ev(s, c >= 0 ? "REPLACES the champion" : "CROWNED", k, q, bm); if (c >= 0) { sk[c].st = B4S_RES; if (sk[c].rec < sk[c].m) sk[c].rec = sk[c].m; sk[c].fast = 0; sk[c].sign = s->ep[k]; sk[c].called = s->kn[k]; s->nSwitch++; } else s->nCrown++; q->st = B4S_CHAMP; q->judged = 0; q->born = s->t; q->mf = q->m; { const long cap = (long)s->s.hold; q->held = q->fast ? (q->held < cap ? q->held : cap) : 0; } if (q->rec < q->m) q->rec = q->m; q->fast = 0; return; } // (one that returns is trusted as far as it was, up to half way)
  if (q->n >= 4 * base || (q->n >= base && lead < 0)) b4s_retire(s, k, q); } // not even ahead after its tries, or not surely ahead after four times as many: it goes
// the champion after one more try, and the reserve against it
static void b4s_watch(B4S *s, int k) { B4SSkill *sk = b4s_sk(s, k); int c = b4s_champ(s, k);
  if (c >= 0) { B4SSkill *q = sk + c; const float v = b4s_var(s, k, q); if (q->n >= 2 * s->s.tries && q->m > q->rec) q->rec = q->m; // its record: the best its mean has been
    if (q->n >= 2 * s->s.tries && q->mf < q->m - s->s.zd * sqrtf(v / (float)s->s.tries)) { b4s_ev(s, "champion DOUBTED", k, q, q->mf); q->m = q->mf; q->n = s->s.tries; q->held = 0; s->nDoubt++; s->ep[k]++; } // its latest tries are far under its record: the record is those now
    if (q->n >= s->s.tries && s->fn[k] >= s->s.tries && s->fm[k] - q->m > s->s.marg * sqrtf(s->fv[k]) + s->s.z * sqrtf(v / b4s_neff(s, q->n) + s->fv[k] / b4s_neff(s, s->fn[k]))) { b4s_ev(s, "champion STEPS DOWN", k, q, s->fm[k]); q->st = B4S_RES; if (q->rec < q->m) q->rec = q->m; s->nDemote++; c = -1; s->ep[k]++; q->sign = s->ep[k]; q->called = s->kn[k]; } } // surely worse than acting freely: it steps down
  float bm, bvm, bsd; b4s_bar(s, k, &bm, &bvm, &bsd); if (c < 0 && s->fn[k] < s->s.tries) return;
  int best = -1, busy = 0; for (int i = 0; i < s->s.slots; i++) { if (sk[i].st == B4S_CHAL && sk[i].fast) busy = 1; if (sk[i].st == B4S_RES && (sk[i].sign < s->ep[k] || s->kn[k] - sk[i].called > 16L * s->s.win) && (best < 0 || sk[i].rec > sk[best].rec)) best = i; } if (busy) best = -1; // (each may be called once after each sign that the world changed, or when it has not been called for long; the best by record first, one at a time)
  if (best >= 0) { B4SSkill *q = sk + best; if (q->rec - bm > s->s.marg * bsd + s->s.z * sqrtf(b4s_var(s, k, q) / b4s_neff(s, q->n) + bvm)) { b4s_ev(s, "CALLED BACK from the reserve", k, q, bm); q->st = B4S_CHAL; q->fast = 1; q->judged = 0; q->sign = s->ep[k]; q->n = 0; q->m = 0; q->mf = 0; q->v = 0; q->called = s->kn[k]; s->nReturn++; } } }
static int b4s_same(const B4SSkill *q, const uint8_t *tok, int len) { return q->st != B4S_NONE && q->len == len && !memcmp(q->tok, tok, (size_t)len); }
// --- fingerprints: remembered worlds (a kind's records as they stood while they told its outcomes well), asked at every outcome
static int b4s_w_find(const B4SWorld *w, const uint8_t *tok, int len) { for (int j = 0; j < w->ns; j++) if (w->len[j] == len && !memcmp(w->tok[j], tok, (size_t)len)) return j; return -1; }
static void b4s_w_back(B4S *s, int k, int w);
static void b4s_w_keep(B4S *s, int k, int not) { const B4SSkill *sk = b4s_sk(s, k); const int W = s->s.kinds * s->s.fp; const float u = s->fv[k] + 1e-6f; int n = 0; for (int j = 0; j < s->s.slots; j++) n += sk[j].st && sk[j].n >= s->s.tries; if (n < 1) return;
  int at = -1, old = -1; float bd = 1e30f; // the nearest remembered world of this kind (by the records of the skills both hold); one that is near is this world seen again and is renewed
  int near = -1; float nd = 1e30f; for (int w = k * s->s.fp; w < (k + 1) * s->s.fp; w++) { const B4SWorld *x = s->wd + w; if (w == not) continue; if (!x->used) { if (old < 0) old = w; continue; }
    float d = (s->fm[k] - x->fm) * (s->fm[k] - x->fm) / u; int m = 1; for (int j = 0; j < s->s.slots; j++) if (sk[j].st && sk[j].n >= s->s.tries) { const int q = b4s_w_find(x, sk[j].tok, sk[j].len); if (q >= 0) { d += (sk[j].m - x->m[q]) * (sk[j].m - x->m[q]) / u; m++; } } if (s->s.fpp) for (int t = 0; t < B4S_FPT; t++) if (s->pn[k * B4S_FPT + t] >= 4 && x->pn[t] >= 4) { const float e = s->pm[k * B4S_FPT + t] - x->pm[t]; d += e * e / u; m++; } d /= (float)m; if (m >= (s->s.fpp >= 2 ? 4 : 2) && d < bd) { bd = d; at = w; } if (d < nd) { nd = d; near = w; } }
  if (s->s.fpp >= 2 && not < 0 && at >= 0 && bd <= 0.25f) { long last = -1; for (int w = k * s->s.fp; w < (k + 1) * s->s.fp; w++) if (s->wd[w].used && s->wd[w].at > last) last = s->wd[w].at; if (s->wd[at].at < last) { b4s_w_back(s, k, at); s->wd[at].at = s->t; return; } } // (fpp 2) the present records are near a world older than the latest one kept: that world has come back; it is put back, not overwritten
  if (at < 0 || bd > 0.25f) at = old >= 0 ? old : near; if (at < 0) return; /* (near: this world seen again, renewed; else an empty place; else, all places full, the nearest is renewed: worlds that differ are never pushed out by age) */ B4SWorld *x = s->wd + at; if (!x->used) s->nKept++; memset(x, 0, sizeof *x); x->used = 1; x->kind = k; x->at = s->t; x->fm = s->fm[k]; x->fv = s->fv[k]; if (s->s.fpp) { memcpy(x->pm, s->pm + k * B4S_FPT, sizeof x->pm); memcpy(x->pn, s->pn + k * B4S_FPT, sizeof x->pn); }
  for (int j = 0; j < s->s.slots; j++) if (sk[j].st && sk[j].n >= s->s.tries) { const int q = x->ns++; x->len[q] = sk[j].len; memcpy(x->tok[q], sk[j].tok, B4S_LMAX); x->m[q] = sk[j].m; x->v[q] = sk[j].v; x->n[q] = sk[j].n; }
  for (int q = 0; q < s->s.kinds; q++) { s->fE[(size_t)q * (size_t)W + (size_t)at] = 0; s->fV[(size_t)q * (size_t)W + (size_t)at] = 0; s->fC[(size_t)q * (size_t)W + (size_t)at] = 0; } }
static void b4s_w_back(B4S *s, int k, int w) { B4SSkill *sk = b4s_sk(s, k); const B4SWorld *x = s->wd + w; const int W = s->s.kinds * s->s.fp; s->nBack++; if (x->kind != k) s->nBackOther++;
  if (s->trace) fprintf(stderr, "B4S t %ld kind %d a remembered world (of kind %d, from t %ld) is PUT BACK: it told the latest outcomes better by %.2f\n", s->t, k, x->kind, x->at, (double)-s->fE[(size_t)k * (size_t)W + (size_t)w]);
  for (int q = 0; q < x->ns; q++) { int i = -1; for (int j = 0; j < s->s.slots; j++) if (b4s_same(sk + j, x->tok[q], x->len[q])) { i = j; break; }
    if (i < 0) { for (int j = 0; j < s->s.slots && i < 0; j++) if (sk[j].st == B4S_NONE) i = j; if (i < 0) { for (int j = 0; j < s->s.slots; j++) if (b4s_w_find(x, sk[j].tok, sk[j].len) < 0 && (i < 0 || sk[j].m < sk[i].m)) i = j; } if (i < 0) continue; memset(sk + i, 0, sizeof *sk); sk[i].st = B4S_CHAL; sk[i].len = x->len[q]; memcpy(sk[i].tok, x->tok[q], B4S_LMAX); sk[i].born = s->t; }
    sk[i].m = sk[i].mf = x->m[q]; sk[i].v = x->v[q]; sk[i].n = x->n[q] < s->s.tries ? x->n[q] : s->s.tries; } // (its records as they were, held as lightly as a few tries: what it meets now soon outweighs them)
  for (int j = 0; j < s->s.slots; j++) if (sk[j].st && b4s_w_find(x, sk[j].tok, sk[j].len) < 0 && sk[j].n > s->s.tries) sk[j].n = s->s.tries; // (the skills that world did not hold: their records, of the world that just ended, are held lightly too)
  if (s->s.fpp) for (int t = 0; t < B4S_FPT; t++) { float *pm = s->pm + k * B4S_FPT + t; int *pn = s->pn + k * B4S_FPT + t; if (x->pn[t] >= 4) *pm = x->pm[t]; if (*pn > s->s.tries) *pn = s->s.tries; }
  s->fm[k] = x->fm; if (s->fn[k] > s->s.tries) s->fn[k] = s->s.tries; s->fcool[k] = 2 * s->s.tries; s->fEl[k] = 1.f; for (int q = 0; q < W; q++) { s->fE[(size_t)k * (size_t)W + (size_t)q] = 0; s->fV[(size_t)k * (size_t)W + (size_t)q] = 0; s->fC[(size_t)k * (size_t)W + (size_t)q] = 0; } }
// (fpp 3) the present world of a kind is a remembered one, frozen; the others are asked against it, never against records that adapt
static void b4s_w_write(B4S *s, int k, int at) { const B4SSkill *sk = b4s_sk(s, k); const int W = s->s.kinds * s->s.fp; B4SWorld *x = s->wd + at; if (!x->used) s->nKept++; memset(x, 0, sizeof *x); x->used = 1; x->kind = k; x->at = s->t; x->fm = s->fm[k]; x->fv = s->fv[k]; x->e0 = s->fEl[k]; memcpy(x->pm, s->pm + k * B4S_FPT, sizeof x->pm); memcpy(x->pn, s->pn + k * B4S_FPT, sizeof x->pn);
  for (int j = 0; j < s->s.slots; j++) if (sk[j].st && sk[j].n >= s->s.tries) { const int q = x->ns++; x->len[q] = sk[j].len; memcpy(x->tok[q], sk[j].tok, B4S_LMAX); x->m[q] = sk[j].m; x->v[q] = sk[j].v; x->n[q] = sk[j].n; }
  for (int q = 0; q < s->s.kinds; q++) { s->fE[(size_t)q * (size_t)W + (size_t)at] = 0; s->fV[(size_t)q * (size_t)W + (size_t)at] = 0; s->fC[(size_t)q * (size_t)W + (size_t)at] = 0; } }
static void b4s_w_ref(B4S *s, int k, int c) { const int W = s->s.kinds * s->s.fp; s->cw[k] = c; s->lE[k] = s->lV[k] = 0; s->lC[k] = 0; for (int q = 0; q < W; q++) { s->fE[(size_t)k * (size_t)W + (size_t)q] = 0; s->fV[(size_t)k * (size_t)W + (size_t)q] = 0; s->fC[(size_t)k * (size_t)W + (size_t)q] = 0; } }
static void b4s_w_look3(B4S *s, int k) { const B4SSkill *sk = b4s_sk(s, k); const int c = s->cw[k]; int n = 0; for (int j = 0; j < s->s.slots; j++) n += sk[j].st && sk[j].n >= s->s.tries; if (n < 1) return;
  if (c >= 0) { const float var = s->lV[k] - s->lE[k] * s->lE[k]; if (s->lC[k] < 16) return;
    if (s->lE[k] > -0.03f) { b4s_w_write(s, k, c); b4s_w_ref(s, k, c); if (s->trace) fprintf(stderr, "B4S t %ld kind %d the present world is renewed\n", s->t, k); return; } // the present world still tells the outcomes as well as the records do: it is this world, renewed
    if (!(s->lE[k] < -s->s.fpz * sqrtf((var > 0 ? var : 0) / 16.f) - 0.1f)) return; } // the records tell them better, but not surely: nothing is written while the world may be changing
  int at = -1; float bd = 1e30f; const float u = s->fv[k] + 1e-6f; // the records surely tell the outcomes better than the present world (or there is none): a new place (an empty one; else the one nearest to the records)
  for (int w = k * s->s.fp; w < (k + 1) * s->s.fp; w++) { const B4SWorld *x = s->wd + w; if (w == c) continue; if (!x->used) { at = w; break; } float d = 0; int m = 0; for (int t = 0; t < B4S_FPT; t++) if (s->pn[k * B4S_FPT + t] >= 4 && x->pn[t] >= 4) { const float e = s->pm[k * B4S_FPT + t] - x->pm[t]; d += e * e / u; m++; } d = m ? d / (float)m : 1e29f; if (d < bd) { bd = d; at = w; } }
  if (at < 0) return; if (s->trace) fprintf(stderr, "B4S t %ld kind %d the records go to a new place %d: the present world (%d) told the latest outcomes worse by %.2f\n", s->t, k, at, c, (double)-s->lE[k]); b4s_w_write(s, k, at); b4s_w_ref(s, k, at); }
static void b4s_w_ask3(B4S *s, int k, const uint8_t *tok, float G, float live) { const int W = s->s.kinds * s->s.fp, t = tok[0] < B4S_FPT ? tok[0] : B4S_FPT - 1, c = s->cw[k]; const float u = s->fv[k] + 1e-6f, eL = (G - live) * (G - live) / u; s->fEl[k] += (eL - s->fEl[k]) / 32.f;
  float eR = eL; if (c >= 0) { const B4SWorld *x = s->wd + c; const float mr = x->pn[t] >= 4 ? x->pm[t] : x->fm; eR = (G - mr) * (G - mr) / u; const float d = eL - eR; s->lC[k]++; const float a = 1.f / (float)(s->lC[k] < 16 ? s->lC[k] : 16); s->lE[k] += a * (d - s->lE[k]); s->lV[k] += a * (d * d - s->lV[k]); }
  float *E = s->fE + (size_t)k * (size_t)W, *V = s->fV + (size_t)k * (size_t)W; int *C = s->fC + (size_t)k * (size_t)W; int best = -1;
  for (int w = 0; w < W; w++) { const B4SWorld *x = s->wd + w; if (!x->used || w == c || x->pn[t] < 4) continue; const float d = (G - x->pm[t]) * (G - x->pm[t]) / u - eR; C[w]++; const float a = 1.f / (float)(C[w] < 16 ? C[w] : 16); E[w] += a * (d - E[w]); V[w] += a * (d * d - V[w]); const float var = V[w] - E[w] * E[w];
    if (C[w] >= 16 && E[w] < -s->s.fpz * sqrtf((var > 0 ? var : 0) / 16.f) - 0.1f && (best < 0 || E[w] < E[best])) best = w; }
  if (s->fcool[k] > 0) { s->fcool[k]--; best = -1; }
  if (best >= 0) { b4s_w_back(s, k, best); b4s_w_ref(s, k, s->wd[best].kind == k ? best : -1); }
  else if (++s->fpn[k] % s->s.snap == 0) b4s_w_look3(s, k); }
// an outcome G of a run in kind k (tok, len; len 0: only a free run): every remembered world is asked; live: what the present records said
static void b4s_w_ask(B4S *s, int k, const uint8_t *tok, int len, int isSkill, float G, float live, float freeWas) { const int W = s->s.kinds * s->s.fp; const float u = s->fv[k] + 1e-6f; if (s->fn[k] < 4) return; if (s->s.fpp >= 3) { b4s_w_ask3(s, k, tok, G, live); return; }
  const float eL = (G - live) * (G - live) / u; s->fEl[k] += (eL - s->fEl[k]) / 32.f; float *E = s->fE + (size_t)k * (size_t)W, *V = s->fV + (size_t)k * (size_t)W; int *C = s->fC + (size_t)k * (size_t)W; int best = -1;
  for (int w = 0; w < W; w++) { const B4SWorld *x = s->wd + w; if (!x->used) continue; int q = -1; float mw; if (s->s.fpp) { const int t = tok[0] < B4S_FPT ? tok[0] : B4S_FPT - 1; if (x->pn[t] < 4) continue; mw = x->pm[t]; } else { q = isSkill ? b4s_w_find(x, tok, len) : -1; if (isSkill && q < 0) continue; mw = q >= 0 ? x->m[q] : x->fm; } (void)freeWas;
    const float d = (G - mw) * (G - mw) / u - eL; C[w]++; const float a = 1.f / (float)(C[w] < 16 ? C[w] : 16); E[w] += a * (d - E[w]); V[w] += a * (d * d - V[w]); const float var = V[w] - E[w] * E[w]; // the lead of this world over the present records on the latest outcomes, and how sure it is
    if (C[w] >= 16 && E[w] < -s->s.fpz * sqrtf((var > 0 ? var : 0) / 16.f) - 0.1f && (best < 0 || E[w] < E[best])) best = w; }
  if (s->fcool[k] > 0) { s->fcool[k]--; best = -1; }
  if (best >= 0) { if (s->fEl[k] < 1.5f) b4s_w_keep(s, k, best); b4s_w_back(s, k, best); } // (what the present records are is remembered first, if it is worth it)
  else if (++s->fpn[k] % s->s.snap == 0 && s->fEl[k] < 1.5f) b4s_w_keep(s, k, -1); }
// (grow) chunks that grow: the run u and the run that ended as it began, both skills of the kind, as one longer run with its own outcome
static void b4s_join(B4S *s, const B4SRun *u) { const int k = u->kind, L = u->plen + u->len; B4SSkill *sk = b4s_sk(s, k); uint8_t tok[B4S_LMAX]; memcpy(tok, u->ptok, u->plen); memcpy(tok + u->plen, u->tok, (size_t)u->len);
  const float G = ((float)u->plen * u->pGa + (float)u->len * u->Ga) / (float)L + (u->G - u->Ga); int i = -1, a = -1, b = -1; // what a thought of the two brought, and what followed the second
  for (int j = 0; j < s->s.slots; j++) { if (b4s_same(sk + j, tok, L)) i = j; if (b4s_same(sk + j, u->ptok, u->plen)) a = j; if (b4s_same(sk + j, u->tok, u->len)) b = j; }
  if (i < 0) { if (a < 0 || b < 0 || sk[a].n < s->s.tries || sk[b].n < s->s.tries || sk[a].m <= s->fm[k] || sk[b].m <= s->fm[k]) return; float bm, bvm, bsd; b4s_bar(s, k, &bm, &bvm, &bsd); if (!(s->fn[k] >= 4 && G > bm + s->s.adm * bsd)) return; // only skills are joined (each tried, each paying more than acting freely), and only when the two together ended over the best record here
    int at = -1; for (int j = 0; j < s->s.slots && at < 0; j++) if (sk[j].st == B4S_NONE) at = j; if (at < 0) { for (int j = 0; j < s->s.slots; j++) if (j != a && j != b && sk[j].st == B4S_CHAL && sk[j].n >= s->s.tries && sk[j].m < sk[a].m && sk[j].m < sk[b].m && (at < 0 || sk[j].m < sk[at].m)) at = j; } if (at < 0) return; // (room: an empty place, else the weakest tried skill that pays less than both parts)
    B4SSkill *q = sk + at; memset(q, 0, sizeof *q); q->st = B4S_CHAL; q->len = (uint8_t)L; memcpy(q->tok, tok, (size_t)L); q->born = s->t; s->nJoin++; i = at; b4s_ev(s, "JOINED from two skills", k, q, G); }
  b4s_stat(s, sk + i, G); sk[i].uses++; }
// (abs) abstraction from two successes: the best of kind k is also the best of another kind: kept as a skill for every kind
static void b4s_general(B4S *s, int k, const B4SSkill *q) { if (q->n < s->s.tries) return; for (int g = 0; g < s->nGen; g++) if (s->gen[g].len == q->len && !memcmp(s->gen[g].tok, q->tok, q->len)) { s->gen[g].m += 0.25f * (q->m - s->gen[g].m); return; }
  if (s->nGen >= 8) return; for (int o = 0; o < s->nK; o++) { if (o == k) continue; const int c = b4s_champ(s, o); if (c < 0) continue; const B4SSkill *p = b4s_sk(s, o) + c; if (p->n >= s->s.tries && p->len == q->len && !memcmp(p->tok, q->tok, q->len)) { const int g = s->nGen++; s->gen[g].len = q->len; memcpy(s->gen[g].tok, q->tok, B4S_LMAX); s->gen[g].m = 0.5f * (p->m + q->m); b4s_ev(s, "the best of two kinds: a skill for EVERY kind", k, q, p->m); return; } } }
static void b4s_offer(B4S *s, int k) { B4SSkill *sk = b4s_sk(s, k); for (int g = 0; g < s->nGen; g++) { int has = 0, at = -1; for (int j = 0; j < s->s.slots; j++) { if (b4s_same(sk + j, s->gen[g].tok, s->gen[g].len)) has = 1; if (at < 0 && sk[j].st == B4S_NONE) at = j; } if (has || at < 0) continue;
    B4SSkill *q = sk + at; memset(q, 0, sizeof *q); q->st = B4S_CHAL; q->len = s->gen[g].len; memcpy(q->tok, s->gen[g].tok, B4S_LMAX); q->born = s->t; q->om = s->gen[g].m; q->on = s->s.obsn; s->nGenOff++; } } // (as a seen record: it counts in the draw as obsw x obsn tries of that mean, and its own tries here confirm or drop it)
// a run's outcome is known
static void b4s_settle(B4S *s, B4SRun *u) { u->on = 0; if (u->pos < u->len) return; const int k = u->kind; B4SSkill *sk = b4s_sk(s, k); const float G = u->G, freeWas = s->fm[k]; int i = -1;
  if (s->s.need && u >= s->pend && u < s->pend + B4S_PEND && !s->kid[k] && s->par[k] != -2 && s->fv[k] > 0) { float r = (G - s->fm[k]) / sqrtf(s->fv[k] + 1e-6f); r = r > 4.f ? 4.f : r < -4.f ? -4.f : r; b4s_need(s, k, u->tok[0], s->gx + (size_t)(u - s->pend) * (size_t)s->ni, r); if (s->kid[k]) return; } // (the run that split its kind is not counted in it: the halves begin from the kind's record)
  if (s->s.slpN > 0) { const int own = u->mode != B4S_FREE && u->skill >= 0; const float ex = own ? sk[u->skill].m : s->fm[k], z = fabsf(G - ex) / sqrtf(s->fv[k] + 1e-6f); s->press += (z < 4.f ? z : 4.f) / b4s_neff(s, (own ? (long)sk[u->skill].n : s->fn[k]) + 1); } // sleep pressure: how much this outcome is NEW: how far it was from what its record told, in spreads, over the tries the record already stands on (a record's first tries weigh whole, a ripe record's latest hardly: a calibrated record is surprised by 0.8 spreads at every try for ever, which would be a schedule and not a pressure)
  if (u->mode != B4S_FREE && u->skill >= 0 && b4s_same(sk + u->skill, u->tok, u->len)) i = u->skill;
  else { float bm, bvm, bsd; b4s_bar(s, k, &bm, &bvm, &bsd); const float fmWas = s->fm[k]; const long fnWas = s->fn[k];
    { const float a = 1.f / b4s_neff(s, s->fn[k] + 1), d = G - s->fm[k]; s->fm[k] += a * d; s->fv[k] = (1.f - a) * (s->fv[k] + a * d * d); s->fn[k]++; }
    for (int j = 0; j < s->s.slots; j++) if (b4s_same(sk + j, u->tok, u->len)) { i = j; break; }
    if (i < 0 && fnWas >= 4 && G > fmWas && G > bm + s->s.adm * bsd) { // a free run that ended above what is usual here: a new challenger, where there is room (an empty place, else the weakest of the reserve)
      int at = -1; for (int j = 0; j < s->s.slots && at < 0; j++) if (sk[j].st == B4S_NONE) at = j;
      if (at < 0 && s->s.sel) { for (int j = 0; j < s->s.slots; j++) if (sk[j].st == B4S_CHAL && sk[j].n >= s->s.tries && (at < 0 || sk[j].m < sk[at].m)) at = j; }
      else if (at < 0) { for (int j = 0; j < s->s.slots; j++) if (sk[j].st == B4S_RES && (at < 0 || sk[j].rec < sk[at].rec)) at = j; int nres = 0; for (int j = 0; j < s->s.slots; j++) nres += sk[j].st == B4S_RES; if (nres < 2) at = -1; } // (the best of the reserve is kept)
      if (at >= 0) { B4SSkill *q = sk + at; memset(q, 0, sizeof *q); q->st = B4S_CHAL; q->len = (uint8_t)u->len; memcpy(q->tok, u->tok, (size_t)u->len); q->born = s->t; s->nFormed++; i = at; } } }
  if (s->s.grow && s->s.sel && u->plen > 0 && u->plen + u->len <= B4S_LMAX) { b4s_join(s, u); sk = b4s_sk(s, k); }
  if (s->s.fp && s->s.fpp) { const int t = u->tok[0] < B4S_FPT ? u->tok[0] : B4S_FPT - 1; float *pm = s->pm + k * B4S_FPT + t; int *pn = s->pn + k * B4S_FPT + t; // (fpp) every run, whatever it was, is an outcome of its first act: the worlds are asked on it, then the present profile learns it
    b4s_w_ask(s, k, u->tok, u->len, 0, G, *pn >= 2 ? *pm : freeWas, freeWas); pn = s->pn + k * B4S_FPT + t; pm = s->pm + k * B4S_FPT + t; (*pn)++; *pm += (G - *pm) / (float)(*pn < 32 ? *pn : 32); }
  else if (s->s.fp) { if (i >= 0 && sk[i].n > 0) b4s_w_ask(s, k, sk[i].tok, sk[i].len, 1, G, sk[i].m, freeWas); else if (u->mode == B4S_FREE) b4s_w_ask(s, k, u->tok, 0, 0, G, freeWas, freeWas); }
  if (i < 0) return; B4SSkill *q = sk + i; b4s_stat(s, q, G); q->uses++; if (q->st == B4S_CHAMP) q->held++;
  if (s->s.sel && s->s.hyp > 0 && q->n >= 2 * s->s.tries && q->mf < q->m - s->s.hyp * sqrtf(b4s_var(s, k, q) / (float)s->s.tries)) { b4s_ev(s, "a sure record FAILED: it is its latest tries now", k, q, q->mf); q->m = q->mf; q->n = s->s.tries; s->nHyp++; }
  if (s->s.sel) { int top = -1; for (int j = 0; j < s->s.slots; j++) if (sk[j].st && sk[j].n >= s->s.tries && (top < 0 || sk[j].m > sk[top].m)) top = j; // the generic rule: no judging; the one with the best record is called the champion, for looking at it only
    if (top >= 0 && sk[top].st != B4S_CHAMP) { int had = 0; for (int j = 0; j < s->s.slots; j++) if (sk[j].st == B4S_CHAMP) { sk[j].st = B4S_CHAL; had = 1; } b4s_ev(s, "now the best", k, sk + top, 0); sk[top].st = B4S_CHAMP; sk[top].held = 0; if (had) s->nSwitch++; else s->nCrown++; if (s->s.abs) b4s_general(s, k, sk + top); } return; }
  if (q->st == B4S_CHAL) b4s_judge(s, k, i);
  b4s_watch(s, k); }
static void b4s_credit(B4S *s, float r, int close) { for (int j = 0; j < B4S_PEND; j++) { B4SRun *u = &s->pend[j]; if (!u->on) continue; if (u->age < u->len) { u->G += r / (float)u->len; u->Ga += r / (float)u->len; } else { u->w *= s->s.gam; u->G += u->w * r; } u->age++; if (u->age >= u->len + s->s.hz || close) { if (j == s->cur) { if (u->pos < u->len) { if (close) { u->on = 0; s->cur = -1; } continue; } s->cur = -1; } b4s_settle(s, u); } } }

int b4s_pick(B4S *s, const float *x, float reward) {
  if (s->t > 0) b4s_credit(s, reward, 0);
  b4s_seen(s, x);
  const int k = b4s_kind(s, x); B4SSkill *sk = b4s_sk(s, k); if (s->s.abs && s->s.sel && s->nGen && s->kn[k] == 1) b4s_offer(s, k); const int c = b4s_champ(s, k); s->kNow = k; int plen = 0; uint8_t ptok[B4S_LMAX] = {0}; float pGa = 0;
  if (s->cur >= 0) { B4SRun *u = &s->pend[s->cur];
    if (u->on && u->pos < u->len && u->kind != k && u->pos > 0) { u->G *= (float)u->len / (float)u->pos; u->Ga *= (float)u->len / (float)u->pos; u->len = u->pos; u->mode = B4S_FREE; u->skill = -1; s->nCut++; } // the situation became another kind in the middle of a run: the run ends here (a skill is for its kind) and counts as the shorter run it was
    if (u->on && u->pos < u->len) { if (u->mode == B4S_FREE) return -1; s->nDriven++; return b4s_sk(s, u->kind)[u->skill].tok[u->pos]; } if (s->s.grow && u->on && u->kind == k && u->len > 0 && u->pos >= u->len && u->age == u->len) { plen = u->len; memcpy(ptok, u->tok, B4S_LMAX); pGa = u->Ga; } s->cur = -1; }
  int slot = -1; for (int j = 0; j < B4S_PEND; j++) if (!s->pend[j].on) { slot = j; break; } if (slot < 0) return -1;
  B4SRun *u = &s->pend[slot]; memset(u, 0, sizeof *u); u->on = 1; u->kind = k; u->skill = -1; u->w = 1; s->cur = slot; if (s->s.need) memcpy(s->gx + (size_t)slot * (size_t)s->ni, x, sizeof(float) * (size_t)s->ni); u->plen = (uint8_t)plen; memcpy(u->ptok, ptok, B4S_LMAX); u->pGa = pGa;
  if (s->s.sel) { // the generic rule, "more reward, more it tries that": every skill of the kind, and acting freely, draws a value from what its record allows (its mean, as unsure as its tries are few); the highest draw is done. Acting freely always keeps a share (floor).
    int pick = -1; double bv = -1e30; if (s->fn[k] >= 4 && rng_next(&s->r) >= (double)s->s.floor) { bv = (double)s->fm[k] + rng_gauss(&s->r) * sqrt((double)s->fv[k] / (double)b4s_neff(s, s->fn[k]));
      for (int j = 0; j < s->s.slots; j++) if (sk[j].st) { const double c = (double)s->s.obsw * (double)(sk[j].on < s->s.obsn ? sk[j].on : s->s.obsn), nn = sk[j].n > 0 ? (double)b4s_neff(s, sk[j].n) : 0.0; if (nn + c <= 0) continue; if (s->s.lead > 0 && !(sk[j].n >= 2 && (double)sk[j].m - (double)s->fm[k] > (double)s->s.lead * sqrt((double)b4s_var(s, k, sk + j) / nn + (double)s->fv[k] / (double)b4s_neff(s, s->fn[k])))) continue; // (c: what its seen record counts for, in tries)
        const double v = (nn * (double)sk[j].m + c * (double)sk[j].om) / (nn + c) + rng_gauss(&s->r) * sqrt((double)b4s_var(s, k, sk + j) / (nn + c)); if (v > bv) { bv = v; pick = j; } } }
    if (pick < 0) { u->mode = B4S_FREE; u->len = 1 + rng_int(&s->r, s->s.len); s->nFree++; return -1; }
    u->mode = sk[pick].st == B4S_CHAMP ? B4S_USE : B4S_TRY; u->skill = pick; u->len = sk[pick].len; if (u->mode == B4S_USE) s->nUse++; else s->nTry++; if (sk[pick].on > 0) s->nSawRuns++; s->nDriven++; return sk[pick].tok[0]; }
  int ch = -1; for (int j = 0; j < s->s.slots; j++) if (sk[j].st == B4S_CHAL && (ch < 0 || sk[j].fast > sk[ch].fast || (sk[j].fast == sk[ch].fast && sk[j].n < sk[ch].n))) ch = j;
  const double sure = c >= 0 ? (double)sk[c].held / ((double)sk[c].held + (double)s->s.hold) : 0; // how settled the champion is: 0 when new or doubted, toward 1 as it holds
  const double p = rng_next(&s->r), pUse = c >= 0 ? (double)s->s.use + ((double)s->s.sure > s->s.use ? ((double)s->s.sure - s->s.use) * sure : 0) : 0, pTry = ch >= 0 ? (c >= 0 ? (double)s->s.tryp * (sk[ch].fast ? 2 : 1 - 0.75 * sure) : 0.5) : 0;
  if (p < pUse) { u->mode = B4S_USE; u->skill = c; u->len = sk[c].len; s->nUse++; }
  else if (p < pUse + (pUse + pTry > 0.97 ? 0.97 - pUse : pTry)) { u->mode = B4S_TRY; u->skill = ch; u->len = sk[ch].len; s->nTry++; }
  else { u->mode = B4S_FREE; u->len = 1 + rng_int(&s->r, s->s.len); s->nFree++; return -1; }
  s->nDriven++; return sk[u->skill].tok[0]; }
// --- learning from others (b4s_saw): the runs another was seen to make, their outcomes for it, into my own records as seen tries
static void b4s_seen_run(B4S *s, const B4SRun *u) { const int k = u->kind; B4SSkill *sk = b4s_sk(s, k); const float G = u->G; int i = -1; s->nSaw++;
  for (int j = 0; j < s->s.slots; j++) if (b4s_same(sk + j, u->tok, u->len)) { i = j; break; }
  if (i < 0) { float bm, bvm, bsd; b4s_bar(s, k, &bm, &bvm, &bsd); if (!(s->fn[k] >= 4 && G > s->fm[k] && G > bm + s->s.adm * bsd)) return; // as for a run of my own: only what ended above what is usual here becomes a skill
    int at = -1; for (int j = 0; j < s->s.slots && at < 0; j++) if (sk[j].st == B4S_NONE) at = j;
    if (at < 0) { for (int j = 0; j < s->s.slots; j++) if (sk[j].st == B4S_CHAL && sk[j].n == 0 && sk[j].om < G && (at < 0 || sk[j].om < sk[at].om)) at = j; } // (room: a seen skill never tried whose seen record is lower)
    if (at < 0 && s->s.sel) { for (int j = 0; j < s->s.slots; j++) if (sk[j].st == B4S_CHAL && sk[j].n >= s->s.tries && sk[j].on == 0 && (at < 0 || sk[j].m < sk[at].m)) at = j; if (at >= 0 && sk[at].m >= G) at = -1; } // (or the weakest tried skill of my own, if what was seen is over it)
    if (at < 0) return; B4SSkill *q = sk + at; memset(q, 0, sizeof *q); q->st = B4S_CHAL; q->len = (uint8_t)u->len; memcpy(q->tok, u->tok, (size_t)u->len); q->born = s->t; s->nSawFormed++; i = at; b4s_ev(s, "SEEN in another, kept", k, q, G); }
  B4SSkill *q = sk + i; q->on++; q->om += (G - q->om) / (float)(q->on < s->s.obsn ? q->on : s->s.obsn); }
void b4s_other(B4S *s, int tok) { s->otok = tok < 0 ? -1 : tok > 254 ? 254 : tok; }
void b4s_saw(B4S *s, const float *obs, int tok, float reward) {
  for (int j = 0; j < B4S_PEND; j++) { B4SRun *u = &s->open[j]; if (!u->on) continue; if (u->pos == 0) continue; if (u->age < u->len) u->G += reward / (float)u->len; else { u->w *= s->s.gam; u->G += u->w * reward; } u->age++;
    if (u->age >= u->len + s->s.hz) { u->on = 0; if (u->pos >= u->len) b4s_seen_run(s, u); } }
  b4s_other(s, tok >= 0 ? tok : s->otok);
  if (tok < 0) { for (int j = 0; j < B4S_PEND; j++) if (s->open[j].on && s->open[j].pos < s->open[j].len) s->open[j].on = 0; return; } // nothing I could do was seen: the runs still being made end unfinished
  const int k = s->s.ok ? (s->mytok + 1 < s->s.kinds ? s->mytok + 1 : s->s.kinds - 1) : obs ? b4s_kind_of(s, obs) : s->kNow; // its situation: (ok) what I was doing; the kind of what it sensed; else mine now
  for (int L = 1; L <= s->s.len; L++) { int slot = -1; for (int j = 0; j < B4S_PEND; j++) if (!s->open[j].on) { slot = j; break; } if (slot < 0) break; B4SRun *u = &s->open[slot]; memset(u, 0, sizeof *u); u->on = 1; u->kind = k; u->len = L; u->w = 1; }
  for (int j = 0; j < B4S_PEND; j++) { B4SRun *u = &s->open[j]; if (u->on && u->pos < u->len) u->tok[u->pos++] = (uint8_t)(tok > 255 ? 255 : tok); } }
void b4s_took(B4S *s, int tok) { s->mytok = tok < 0 ? -1 : tok > 254 ? 254 : tok; if (s->cur < 0) return; B4SRun *u = &s->pend[s->cur]; if (!u->on || u->pos >= u->len) return;
  if (u->mode != B4S_FREE && b4s_sk(s, u->kind)[u->skill].tok[u->pos] != (uint8_t)tok) { u->mode = B4S_FREE; u->skill = -1; } // it did something else: the run is the mind's own
  u->tok[u->pos++] = (uint8_t)(tok < 0 ? 0 : tok > 255 ? 255 : tok); }
void b4s_end(B4S *s, float reward) { b4s_credit(s, reward, 1); s->cur = -1; }

// --- with a libbrain4 mind
int b4s_token(const B4 *b) { if (b->nDisc > 0) { int tok = 0, mul = 1; for (int g = 0; g < b->nDisc; g++) { tok += mul * b4_act_choice(b, g); mul *= b->disc[g]; } return tok > 255 ? 255 : tok; }
  const float *a = b->k.out; const int no = b->set.no; const float an = atan2f(no > 1 ? a[1] : 0.f, a[0]); int c = (int)floorf((an + 3.14159265f) / (2 * 3.14159265f) * 8); c = c < 0 ? 0 : c > 7 ? 7 : c; return no > 2 ? c + 8 * (a[2] > 0) : c; }
const float *b4s_step(B4S *s, B4 *b, const float *obs, float reward, int done) {
  if (done) { b4s_end(s, reward); const float *r = b4_step(b, obs, reward, 1); if (s->s.slp > 0 && s->press >= s->s.slp) b4s_sleep(s, b); return r; } // an end is a safe pause: it sleeps there when enough that is new has gathered
  double val[32]; const uint32_t mask = b4s_drive(b, b4s_pick(s, obs, reward), val);
  b4_feed(b, obs, (double)reward, 0, 0, (double)b->explore, &b->rng, mask, mask ? val : NULL); b4_run(b);
  b4s_took(s, b4s_token(b)); return b->k.out; }
uint32_t b4s_drive(const B4 *b, int tok, double *val) { uint32_t mask = 0; memset(val, 0, sizeof(double) * 32);
  if (tok >= 0) { if (b->nDisc > 0) { int at = b->nCont, t = tok; for (int g = 0; g < b->nDisc; g++) { const int o = at + t % b->disc[g]; if (o < 32) { mask |= 1u << o; val[o] = 1; } t /= b->disc[g]; at += b->disc[g]; } }
    else { const int no = b->set.no; const float an = -3.14159265f + ((float)(tok & 7) + 0.5f) * 2 * 3.14159265f / 8; mask = 1u; val[0] = 0.9 * cos(an); if (no > 1) { mask |= 2u; val[1] = 0.9 * sin(an); } if (no > 2) { mask |= 4u; val[2] = tok & 8 ? 0.9 : -0.9; } } }
  return mask; }

int b4s_kinds(const B4S *s) { return s->nK; }
const B4SSkill *b4s_champion(const B4S *s, int k) { if (k < 0 || k >= s->nK) return NULL; const int c = b4s_champ(s, k); return c < 0 ? NULL : b4s_sk(s, k) + c; }
// SLEEP (slpN over 0; the user: memory that grows all its existence, consolidated in sleep; sleep by the amount of NEW experience, never by a
// schedule). The library is the store: situations (kinds), what was done there and what it brought. Asleep, slpN times, a kind is drawn by its
// worth (how often it is met times how far its best skill leads acting freely there) and the mind is taught that skill directly (b4_imitate): on
// the kind's centre as the senses, each of the skill's acts is made likelier and the other acts less, by the skill's lead over acting freely in
// spreads (times slpW). With slpC, a skill of that kind that brought LESS than acting freely is made less likely the same way (its first act,
// when it is not the best skill's). A dream driven through the mind as a waking act taught nothing (every act brought the same: no difference
// to learn from; native/findings/brain_v4_stack.md section 4). Nothing of the store or of the mind's life changes; the pressure starts again.
int b4s_sleep(B4S *s, B4 *b) { s->press = 0; if (s->s.slpN <= 0 || s->nK < 1) return 0; int n = 0; double tot = 0, totU = 0, *w = calloc((size_t)2 * (size_t)s->nK, sizeof(double)), *u = w ? w + s->nK : NULL; int *top = malloc(sizeof(int) * (size_t)s->nK); const int no = b->set.no; float *prev = malloc(sizeof(float) * (size_t)no); if (!w || !top || !prev) { free(w); free(top); free(prev); return 0; }
  for (int k = 0; k < s->nK; k++) { const B4SSkill *sk = b4s_sk(s, k); top[k] = -1; if (s->kid[k] || s->par[k] == -2) continue; for (int j = 0; j < s->s.slots; j++) if (sk[j].st && sk[j].n >= s->s.tries && (top[k] < 0 || sk[j].m > sk[top[k]].m)) top[k] = j;
    if (top[k] >= 0 && sk[top[k]].m - s->fm[k] > s->s.slpZ * sqrtf(sk[top[k]].v / (float)sk[top[k]].n + s->fv[k] / (float)(s->fn[k] > 0 ? s->fn[k] : 1))) { w[k] = (double)s->kn[k] * (double)(sk[top[k]].m - s->fm[k]); tot += w[k]; } else if (s->s.slpC) { u[k] = (double)s->kn[k]; totU += u[k]; } } // (only a lead that is sure, by slpZ standard errors, is dreamt of: a thin record written into the weights narrows what the mind then tries)
  for (int d = 0; d < s->s.slpN && tot > 0; d++) { double x = rng_next(&s->r) * tot; int k = 0; while (k < s->nK - 1 && (x -= w[k]) >= 0) k++; while (w[k] <= 0 && k > 0) k--; if (w[k] <= 0) continue;
    const B4SSkill *sk = b4s_sk(s, k), *q = sk + top[k]; const float *c = s->cen + (size_t)k * (size_t)s->ni, sd = sqrtf(s->fv[k] + 1e-6f); double val[32];
    memcpy(prev, b->k.out, sizeof(float) * (size_t)no); // (what it last did awake comes before a skill's first act)
    for (int j = 0; j < q->len; j++) { const uint32_t mask = b4s_drive(b, q->tok[j], val); b4_imitate(b, c, mask, val, prev, (double)(s->s.slpW * (q->m - s->fm[k]) / sd));
      for (int o = 0; o < no && o < 32; o++) if (mask >> o & 1u) prev[o] = (float)val[o]; else if (b->nDisc > 0 && o >= b->nCont) prev[o] = -1.f; }
    if (s->s.slpC) { int cnt = 0, pick = -1; for (int j = 0; j < s->s.slots; j++) if (j != top[k] && sk[j].st && sk[j].n >= s->s.tries && sk[j].m < s->fm[k] && sk[j].tok[0] != q->tok[0] && rng_next(&s->r) * ++cnt < 1.0) pick = j;
      if (pick >= 0) { const uint32_t mask = b4s_drive(b, sk[pick].tok[0], val); b4_imitate(b, c, mask, val, b->k.out, (double)(s->s.slpW * (sk[pick].m - s->fm[k]) / sd)); } }
    if (s->s.slpC && totU > 0) { double y = rng_next(&s->r) * totU; int k2 = 0; while (k2 < s->nK - 1 && (y -= u[k2]) >= 0) k2++; while (u[k2] <= 0 && k2 > 0) k2--; // and a kind where nothing is sure yet (drawn by how often it is met) is kept open: what is learned for one situation must not close the others
      if (u[k2] > 0) b4_imitate(b, s->cen + (size_t)k2 * (size_t)s->ni, 0, NULL, b->k.out, (double)s->s.slpW); }
    n++; }
  free(w); free(top); free(prev); s->nSleep++; s->nDream += n; return n; }
long b4s_count(const B4S *s, int w) { if (w == 27) return s->nSplit; if (w == 28) return s->nMerge; if (w == 29) { long n = 0; for (int k = 0; k < s->nK; k++) n += !s->kid[k] && s->par[k] != -2; return n; } if (w == 24) return s->nSleep; if (w == 25) return s->nDream; if (w == 26) return (long)s->press; const long v[24] = {s->nUse, s->nTry, s->nFree, s->nDriven, s->nSwitch, s->nCrown, s->nDemote, s->nReturn, s->nFormed, s->nDoubt, s->nRetired, s->t, s->nK, s->nCut, s->nSaw, s->nSawFormed, s->nSawRuns, s->nKept, s->nBack, s->nBackOther, s->nJoin, s->nGen, s->nGenOff, s->nHyp}; return w >= 0 && w < 24 ? v[w] : -1; }
void b4s_print(const B4S *s, FILE *f) { static const char *nm[4] = {"-", "CHAMPION", "challenger", "reserve"};
  fprintf(f, "SKILLS thoughts %ld kinds %d runs use %ld try %ld free %ld driven %ld | switches %ld crowned %ld demoted %ld returned %ld formed %ld doubted %ld retired %ld\n", s->t, s->nK, s->nUse, s->nTry, s->nFree, s->nDriven, s->nSwitch, s->nCrown, s->nDemote, s->nReturn, s->nFormed, s->nDoubt, s->nRetired);
  for (int k = 0; k < s->nK; k++) { fprintf(f, "  kind %d met %ld free mean %.3f sd %.3f (%ld)\n", k, s->kn[k], (double)s->fm[k], sqrt((double)s->fv[k]), s->fn[k]); const B4SSkill *sk = b4s_sk(s, k);
    for (int i = 0; i < s->s.slots; i++) if (sk[i].st) { fprintf(f, "    %-10s [", nm[sk[i].st]); for (int j = 0; j < sk[i].len; j++) fprintf(f, "%s%d", j ? " " : "", sk[i].tok[j]); fprintf(f, "] tries %d mean %.3f sd %.3f record %.3f uses %ld\n", sk[i].n, (double)sk[i].m, sqrt((double)sk[i].v), (double)sk[i].rec, sk[i].uses); } } }
int b4s_describe(const B4S *s, char *buf, int n) { if (!buf || n < 2) return 0; int at = 0; buf[0] = 0;
  for (int k = 0; k < s->nK && at < n - 1; k++) { const int c = b4s_champ(s, k); if (c < 0) continue; const B4SSkill *q = b4s_sk(s, k) + c; at += snprintf(buf + at, (size_t)(n - at), "%s%d:", at ? " " : "", k); for (int j = 0; j < q->len && at < n - 1; j++) at += snprintf(buf + at, (size_t)(n - at), "%s%d", j ? "-" : "", q->tok[j]); if (at < n - 1) at += snprintf(buf + at, (size_t)(n - at), "(%.2f,%ld)", (double)q->m, q->held); }
  return at < n ? at : n - 1; }
