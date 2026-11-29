// libbrain4's thinking ticks (brain4_think.h).
#include "brain4_think.h"
#include <stdlib.h>
#include <string.h>
struct B4T { B4TSet s; int ni, na, n; float *x, *in; long acts, ticks, pauses; }; // n: thoughts into the pause in hand; x: the mind's senses; in: its last inner outputs
B4TSet b4t_set_default(void) { B4TSet s = {4, 4, 0.002f, 0.3f}; return s; }
int b4t_set_parse(B4TSet *s, const char *text) { if (!text) return 1; char buf[256]; strncpy(buf, text, sizeof buf - 1); buf[sizeof buf - 1] = 0;
  char *sv_ = NULL; /* strtok_r: the parse may run in a life's thread (self-v2's B24, a per-life strtok race) */ for (char *p = strtok_r(buf, ",", &sv_); p; p = strtok_r(NULL, ",", &sv_)) { char *e = strchr(p, '='); if (!e) return 0; *e = 0; const double v = atof(e + 1);
    if (!strcmp(p, "M")) s->M = (int)v; else if (!strcmp(p, "K")) s->K = (int)v; else if (!strcmp(p, "cost")) s->cost = (float)v; else if (!strcmp(p, "thr")) s->thr = (float)v; else return 0; }
  s->M = s->M < 0 ? 0 : s->M > 64 ? 64 : s->M; s->K = s->K < 0 ? 0 : s->K; return 1; }
B4T *b4t_new(int obs_dim, int act_dim, B4TSet set) { B4T *t = calloc(1, sizeof(B4T)); if (!t) return NULL; t->s = set; t->ni = obs_dim; t->na = act_dim;
  t->x = calloc((size_t)(obs_dim + set.M + 1), sizeof(float)); t->in = calloc((size_t)(set.M + 1), sizeof(float)); if (!t->x || !t->in) { b4t_free(t); return NULL; } return t; }
void b4t_free(B4T *t) { if (!t) return; free(t->x); free(t->in); free(t); }
void b4t_reset(B4T *t) { memset(t->in, 0, sizeof(float) * (size_t)(t->s.M + 1)); t->n = 0; t->acts = t->ticks = t->pauses = 0; }
int b4t_obs_dim(const B4T *t) { return t->ni + t->s.M + 1; }
int b4t_act_dim(const B4T *t) { return t->na + t->s.M + 1; }
int b4t_pausing(const B4T *t) { return t->n; }
void b4t_counts(const B4T *t, long *acts, long *ticks, long *pauses) { if (acts) *acts = t->acts; if (ticks) *ticks = t->ticks; if (pauses) *pauses = t->pauses; }
const float *b4t_in(B4T *t, const float *obs, float *reward) { memcpy(t->x, obs, sizeof(float) * (size_t)t->ni); memcpy(t->x + t->ni, t->in, sizeof(float) * (size_t)t->s.M);
  t->x[t->ni + t->s.M] = t->s.K > 0 ? (float)t->n / (float)t->s.K : 0.f; if (t->n > 0 && reward) *reward = -t->s.cost; return t->x; }
int b4t_out(B4T *t, const float *out, float *act) { memcpy(t->in, out + t->na, sizeof(float) * (size_t)t->s.M);
  if (t->n < t->s.K && out[t->na + t->s.M] > t->s.thr) { if (t->n == 0) t->pauses++; t->n++; t->ticks++; return 0; }
  memcpy(act, out, sizeof(float) * (size_t)t->na); t->n = 0; t->acts++; return 1; }
