// libbrain4's rules of thumb (native/findings/brain_rules.md; generic, header only, off unless asked). A small layer beside the mind,
// in the manner of brain4_fmem.h: nothing of any task is in it, no sense is named, no link of the mind is touched. It sees what the mind
// senses and what it is brought, keeps a table keyed by what is sensed (every sense but those the caller leaves out, each rounded to steps
// of 2/q), and gives the mind, beside its reward:
//   nov   novelty: nov / sqrt(times this key was sensed).                              (Strehl & Littman 2008; Bellemare et al. 2016)
// The other rules it held (ws win-stay, ls lose-shift, try, step stepping stones, lp learning progress, cost effort, surp the step
// following surprise; with mix, tell, hold and their numbers) were removed in the 2026-11-25 cleanup (native/findings/brain_v4_clean.md):
// none was on in any line, none won. nov is the one the site demo uses (nov=0.1 beside the full brain). A settings text that names a
// removed one at its old value is taken (old scripts), at any other value refused. With nov at 0 the reward passes to the last bit.
//   B4U *u = b4u_new(obs_dim, act_dim, set); each thought: r = b4u_feel(u, obs, reward_of_last_act, 0); act = mind(obs, r); b4u_sent(u, act).
#ifndef BRAIN4_RULE_H
#define BRAIN4_RULE_H
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
typedef struct B4USet { float q, nov; int slots; uint32_t skip; } B4USet;
typedef struct B4U { B4USet s; int ni, no; uint32_t *tag, *vis; int have, cur; long t, nEvict; double shaped; } B4U;
static inline B4USet b4u_set_default(void) { B4USet s; memset(&s, 0, sizeof s); s.q = 10.f; s.slots = 32768; return s; }
static inline int b4u_set_parse(B4USet *s, const char *t) {
  static const struct { const char *k; float v; } gone[] = {{"ws", 0}, {"ls", 0}, {"try", 0}, {"step", 0}, {"lp", 0}, {"cost", 0}, {"surp", 0}, {"wsN", 3}, {"lsN", 1}, {"rate", 1}, {"lam", 0.7f}, {"beta", 0.3f},
    {"still", 0.2f}, {"stepA", 0.2f}, {"stepG", 0.95f}, {"stepL", 0.8f}, {"surpMax", 3}, {"surpF", 0.05f}, {"surpS", 0.0005f}, {"near", 1}, {"keep", 0.9995f}, {"tell", 0}, {"hold", 256}, {"surpLo", 0}, {"mix", 2}, {NULL, 0}};
  while (t && *t) { const char *eq = strchr(t, '='); if (!eq) return 0; char nm[16] = {0}; if (eq - t > 15) return 0; memcpy(nm, t, (size_t)(eq - t)); const char *v = eq + 1; const float x = (float)atof(v);
    if (!strcmp(nm, "q")) s->q = x; else if (!strcmp(nm, "nov")) s->nov = x; else if (!strcmp(nm, "slots")) s->slots = atoi(v);
    else { int hit = 0; for (int i = 0; gone[i].k; i++) if (!strcmp(nm, gone[i].k)) { if (x != gone[i].v) { fprintf(stderr, "brain v4 rules: %s was removed in the 2026-11-25 cleanup (native/findings/brain_v4_clean.md)\n", nm); return 0; } hit = 1; } if (!hit) return 0; }
    t = strchr(v, ','); if (t) t++; }
  return 1; }
static inline void b4u_reset(B4U *u) { const size_t S = (size_t)u->s.slots; memset(u->tag, 0, 4 * S); memset(u->vis, 0, 4 * S); u->have = 0; u->cur = -1; u->t = 0; u->nEvict = 0; u->shaped = 0; }
static inline B4U *b4u_new(int ni, int no, B4USet s) { B4U *u = calloc(1, sizeof *u); if (!u) return NULL; if (s.slots < 16) s.slots = 16; u->s = s; u->ni = ni; u->no = no; const size_t S = (size_t)s.slots;
  u->tag = malloc(4 * S); u->vis = malloc(4 * S); if (!u->tag || !u->vis) abort(); b4u_reset(u); return u; }
static inline void b4u_free(B4U *u) { if (!u) return; free(u->tag); free(u->vis); free(u); }
static inline uint32_t b4u_key(const B4U *u, const float *x) { uint32_t h = 2166136261u; for (int i = 0; i < u->ni; i++) { if (i < 32 && (u->s.skip >> i & 1)) continue; const int v = (int)lrintf(x[i] * u->s.q * 0.5f); h = (h ^ (uint32_t)(v + 1000)) * 16777619u; h ^= h >> 13; } return h | 1u; }
static inline int b4u_slot(B4U *u, uint32_t key, int make) { const int i = (int)((key >> 1) % (uint32_t)u->s.slots); // (B3: the key is odd; its other bits pick the slot)
  if (u->tag[i] == key) return i;
  if (!make) return -1; if (u->tag[i]) u->nEvict++; u->tag[i] = key; u->vis[i] = 0; return i; }
// Before the mind's thought: returns the reward the mind is to be given. perr: not read (it fed the removed lp).
static inline float b4u_feel(B4U *u, const float *x, float rew, float perr) { (void)perr; float r = rew;
  if (u->s.nov == 0) { u->have = 1; return r; }
  const int i = b4u_slot(u, b4u_key(u, x), 1);
  if (u->vis[i] < 0xFFFFFFFFu) u->vis[i]++;
  r += u->s.nov / sqrtf((float)u->vis[i]);
  u->cur = i; u->shaped += (double)(r - rew); u->have = 1; return r; }
// The act the world was given (after anything else beside the mind has had its say).
static inline void b4u_sent(B4U *u, const float *a) { (void)a; u->t++; }
#endif
