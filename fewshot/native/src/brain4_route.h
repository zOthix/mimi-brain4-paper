// libbrain4's module router (generic; off unless asked). Specialist parts beside a mind, and the mind chooses when each is used:
// every routed module has one output more of the mind's (after its acts, in the order named), and that output is the module's gate,
// thought by thought: g = bias + half the output, kept in 0..1. The gate output is learned by the mind's own gradient as any act is
// (its noise tries, reward decides; under frz it adapts within a life as acts do, by the fast links). bias is the gate at birth (the
// output starts near 0): a heritable number a gate, to be set by a gene or an editor. The module's effect is mixed in by the caller:
// dst = base + g (with - base), where base is what happens without the module and with what happens with it.
//   B4R r; b4r_parse(&r, "body=0.5,epi=0.2");            // names and biases; a second module is one more name
//   B4Set s = b4_set_for(obs_dim, act_dim + r.n);          // the mind has a gate output a module
//   float g = b4r_gate(&r, b4r_find(&r, "body"), out, act_dim); ... b4r_mix(g, base, with, n, dst); ... b4r_mean(&r, m)
#ifndef BRAIN4_ROUTE_H
#define BRAIN4_ROUTE_H
#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#define B4R_MAX 8
#define B4RG_NF 8 // the most numbers a learned gate (b4r_learn) reads
typedef struct B4R { int n; char name[B4R_MAX][16]; float bias[B4R_MAX], force[B4R_MAX]; /* force under 0: the mind's own gate; else held there (a probe) */ double sum[B4R_MAX]; long cnt[B4R_MAX];
  int pick[B4R_MAX], pt[B4R_MAX], parm[B4R_MAX], pn[B4R_MAX][2], pblk[B4R_MAX]; struct B4R *gw; /* whose learned gates these are (b4r_learn): itself, or the one many lives share */ int ghold, gnf, gt[B4R_MAX], gon[B4R_MAX]; float glr, gtau0, gtau1, ghalf; double gW[B4R_MAX][B4RG_NF], ge[B4R_MAX][B4RG_NF], gadv[B4R_MAX], grms; long gupd; uint32_t grng;
  int idle[B4R_MAX], pkeep[B4R_MAX], thin; float marg; double pacc[B4R_MAX], pm[B4R_MAX][2]; /* b4r_pick: the block's length (0: off), thoughts into it, the arm now (1: the module), blocks an arm, blocks so far, the block's reward, each arm's reward a thought */ } B4R;
static inline int b4r_find(const B4R *r, const char *name) { for (int m = 0; m < r->n; m++) if (!strcmp(r->name[m], name)) return m; return -1; }
// "body=0.5,epi=0.2": 0 if not read. Called again on a parsed router with force=1: the values are held gates for modules already named.
static inline int b4r_read(B4R *r, const char *t, int force) {
  if (!force) { memset(r, 0, sizeof *r); for (int m = 0; m < B4R_MAX; m++) r->force[m] = -1.f; }
  while (t && *t) { const char *eq = strchr(t, '='); if (!eq || eq == t || eq - t > 15) return 0; char nm[16] = {0}; memcpy(nm, t, (size_t)(eq - t)); const float v = (float)atof(eq + 1);
    if (force) { const int m = b4r_find(r, nm); if (m < 0) return 0; if (force == 2) { r->pick[m] = (int)v; r->parm[m] = 1; } else r->force[m] = v; } else { if (r->n >= B4R_MAX || b4r_find(r, nm) >= 0) return 0; memcpy(r->name[r->n], nm, 16); r->bias[r->n++] = v; }
    t = strchr(eq, ','); if (t) t++; }
  return 1; }
static inline int b4r_parse(B4R *r, const char *text) { return b4r_read(r, text, 0); }
// A chooser within the life, by the life's own reward (no one else's choice): "body=600" makes module body all or nothing for blocks
// of 600 thoughts. The first block has it, the second not; then each block takes the arm whose reward a thought was higher (a running
// mean, 0.3 a block), and every fifth block the other one, so that neither is forgotten. Call b4r_reward with each thought's reward.
static inline int b4r_pick(B4R *r, const char *text) { return b4r_read(r, text, 2); }
// b4r_active(r, m, 0): the module has nothing to give at this thought (the body map has found no moved sense): its gate is 0 and its
// blocks stand still, so no block is spent choosing where there is no choice. b4r_pick_set: marg over 0: the arm is left only for one
// whose reward a thought is higher by that share (no changes between equals; each change costs); thin: the other arm is tried at
// blocks 4, 8, 16, ... instead of every fifth.
static inline void b4r_active(B4R *r, int m, int on) { r->idle[m] = !on; }
static inline void b4r_pick_set(B4R *r, float marg, int thin) { r->marg = marg; r->thin = thin; }
static inline void b4r_reward(B4R *r, float rew) { for (int m = 0; m < r->n; m++) if (r->pick[m] > 0 && !r->idle[m]) { r->pacc[m] += rew; if (++r->pt[m] < r->pick[m]) continue;
    const int a = r->parm[m]; const double x = r->pacc[m] / r->pick[m]; r->pm[m][a] = r->pn[m][a] ? r->pm[m][a] + 0.3 * (x - r->pm[m][a]) : x; r->pn[m][a]++; r->pacc[m] = 0; r->pt[m] = 0; const int b = ++r->pblk[m];
    if (b == 1) r->parm[m] = 0; else { int best = r->pm[m][1] >= r->pm[m][0]; if (r->marg > 0) { const int cur = r->pblk[m] > 2 ? r->pkeep[m] : best; const double d = r->pm[m][!cur] - r->pm[m][cur], sc = 0.5 * ((r->pm[m][0] < 0 ? -r->pm[m][0] : r->pm[m][0]) + (r->pm[m][1] < 0 ? -r->pm[m][1] : r->pm[m][1])); best = d > r->marg * sc ? !cur : cur; } r->pkeep[m] = best; const int tryit = r->thin ? (b >= 4 && (b & (b - 1)) == 0) : b % 5 == 4; r->parm[m] = tryit ? !best : best; } } }
// The gate of module m at this thought (out: the mind's outputs; its acts first), counted for b4r_mean.
static inline float b4r_gate(B4R *r, int m, const float *out, int act_dim) { float g = r->force[m] >= 0 ? r->force[m] : r->idle[m] ? 0.f : r->pick[m] > 0 ? (float)r->parm[m] : r->bias[m] + 0.5f * out[act_dim + m]; g = g < 0 ? 0 : g > 1 ? 1 : g; r->sum[m] += g; r->cnt[m]++; return g; }
static inline void b4r_mix(float g, const float *base, const float *with, int n, float *dst) { for (int i = 0; i < n; i++) dst[i] = base[i] + g * (with[i] - base[i]); }
static inline double b4r_mean(const B4R *r, int m) { return r->cnt[m] ? r->sum[m] / (double)r->cnt[m] : 0; }
// The learned gate (v2): all or nothing, held for `hold` thoughts, and learned by the life's reward as the mind's own acts are, with
// its own rate and no decay. For a module m: p = 1 / (1 + exp(-(W x) / tau)) over the numbers x the caller gives (the module's own
// state, what the mind's gate output says, 1 first), the gate is 1 with chance p, and when its hold ends W += lr A (g - p) x / tau,
// with A the sum of the mind's own surprise at the reward over the hold (delta: its value's error), in units of its usual size. This
// is the likelihood-ratio gradient of a hard choice: the world lies between the gate and the reward, so nothing can be differentiated
// through it (no straight-through path exists here). tau falls from tau0 to tau1, halving every `half` updates. A module that is idle
// (b4r_active) holds its gate at 0, and those thoughts neither count nor teach. b4r_learn(r, hold, lr, nf, seed): r's gates are
// learned ones, its own; b4r_share(r, owner): r uses and teaches owner's W (many lives, one learner). W is born so that p = bias.
static inline void b4r_learn(B4R *r, int hold, float lr, int nf, uint32_t seed) { r->ghold = hold; r->glr = lr; r->gnf = nf > B4RG_NF ? B4RG_NF : nf; r->gtau0 = 2.f; r->gtau1 = 0.5f; r->ghalf = 2000.f; r->grms = 0; r->gupd = 0; r->grng = seed | 1u; r->gw = r;
  for (int m = 0; m < r->n; m++) { memset(r->gW[m], 0, sizeof r->gW[m]); const float b = r->bias[m] < 0.01f ? 0.01f : r->bias[m] > 0.99f ? 0.99f : r->bias[m]; r->gW[m][0] = r->gtau0 * log(b / (1 - b)); } }
static inline void b4r_share(B4R *r, B4R *owner, uint32_t seed) { r->gw = owner; r->grng = seed | 1u; }
static inline float b4r_tau(const B4R *w) { const float t = w->gtau0 * powf(0.5f, (float)w->gupd / w->ghalf); return t < w->gtau1 ? w->gtau1 : t; }
static inline double b4r_p(const B4R *w, int m, const float *x) { double z = 0; for (int k = 0; k < w->gnf; k++) z += w->gW[m][k] * x[k]; z /= b4r_tau(w); return 1. / (1. + exp(z < -30 ? 30 : z > 30 ? -30 : -z)); }
static inline float b4r_gate2(B4R *r, int m, const float *x, float delta) { B4R *w = r->gw ? r->gw : r; float g;
  if (r->force[m] >= 0) g = r->force[m]; else if (r->idle[m]) g = 0;
  else { w->grms += 0.001 * ((double)delta * delta - w->grms); r->gadv[m] += delta;
    if (r->gt[m] == 0) { if (r->gon[m] >= 0 && r->cnt[m] > 0 && w->glr > 0) { double A = r->gadv[m] / (sqrt((double)w->ghold * (w->grms > 1e-12 ? w->grms : 1e-12))); A = A > 3 ? 3 : A < -3 ? -3 : A; for (int k = 0; k < w->gnf; k++) w->gW[m][k] += w->glr * A * r->ge[m][k]; w->gupd++; }
      const double p = b4r_p(w, m, x); const float tau = b4r_tau(w); r->grng = r->grng * 1664525u + 1013904223u; r->gon[m] = (double)(r->grng >> 8) / 16777216. < p; for (int k = 0; k < w->gnf; k++) r->ge[m][k] = (r->gon[m] - p) * x[k] / tau; r->gadv[m] = 0; }
    r->gt[m] = (r->gt[m] + 1) % w->ghold; g = (float)r->gon[m]; }
  r->sum[m] += g; r->cnt[m]++; return g; }
static inline int b4r_gates_save(const B4R *r, const char *path) { FILE *f = fopen(path, "w"); if (!f) return 0; fprintf(f, "b4rg %d %d %ld %.9g\n", r->n, r->gnf, r->gupd, r->grms); for (int m = 0; m < r->n; m++) { fprintf(f, "%s", r->name[m]); for (int k = 0; k < r->gnf; k++) fprintf(f, " %.9g", r->gW[m][k]); fprintf(f, "\n"); } return fclose(f) == 0; }
static inline int b4r_gates_load(B4R *r, const char *path) { FILE *f = fopen(path, "r"); if (!f) return 0; int n, nf, ok = fscanf(f, "b4rg %d %d %ld %lf", &n, &nf, &r->gupd, &r->grms) == 4 && n == r->n && nf == r->gnf; for (int m = 0; ok && m < n; m++) { char nm[64]; ok = fscanf(f, "%63s", nm) == 1 && !strcmp(nm, r->name[m]); for (int k = 0; ok && k < nf; k++) ok = fscanf(f, "%lf", &r->gW[m][k]) == 1; } fclose(f); return ok; }
#endif
