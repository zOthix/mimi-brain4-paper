// libbrain4's memory of what was shown: brain4_shown.h says what it is. Nothing here knows any task.
#include "brain4_shown.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
B4W *b4w_new(int ni, int cap, int k, float lr, float conf) { B4W *m = calloc(1, sizeof *m); if (!m || ni < 1 || cap < 1) { free(m); return NULL; } m->ni = ni; m->cap = cap; m->k = k < 1 ? 1 : k; m->lr = lr; m->conf = conf;
  m->x = malloc(sizeof(float) * (size_t)cap * (size_t)ni); m->w = malloc(sizeof(float) * (size_t)ni); m->q = malloc(sizeof(float) * (size_t)ni); m->trust = malloc(sizeof(float) * (size_t)cap); m->tok = malloc(sizeof(int) * (size_t)cap); m->at = malloc(sizeof(long) * (size_t)cap); m->g = malloc(sizeof(float) * 2 * (size_t)ni);
  if (!m->g || !m->x || !m->w || !m->q || !m->trust || !m->tok || !m->at) abort(); b4w_reset(m); return m; }
void b4w_free(B4W *m) { if (!m) return; free(m->raw); free(m->qraw); free(m->tri); free(m->hasRaw); free(m->x); free(m->w); free(m->q); free(m->trust); free(m->tok); free(m->at); free(m->g); free(m); }
void b4w_clear(B4W *m) { m->n = 0; m->hasQ = 0; m->qHas = 0; m->triOn = 0; }
void b4w_raw(B4W *m, int nr) { free(m->raw); free(m->qraw); free(m->tri); free(m->hasRaw); m->raw = m->qraw = m->tri = NULL; m->hasRaw = NULL; m->nr = nr > 0 ? nr : 0; m->qHas = 0; m->triOn = 0; if (!m->nr) return;
  m->raw = malloc(sizeof(float) * (size_t)m->cap * (size_t)nr); m->qraw = malloc(sizeof(float) * (size_t)nr); m->tri = malloc(sizeof(float) * 3 * (size_t)nr); m->hasRaw = calloc((size_t)m->cap, 1); if (!m->raw || !m->qraw || !m->tri || !m->hasRaw) abort(); }
void b4w_see(B4W *m, const float *raw) { if (!m->nr || !m->hasQ) return; memcpy(m->qraw, raw, sizeof(float) * (size_t)m->nr); m->qHas = 1; }
int b4w_cmp(const B4W *m, const float **q, const float **right, const float **other) { if (!m->nr || !m->triOn) return 0; *q = m->tri; *right = m->tri + m->nr; *other = m->tri + 2 * m->nr; return m->triOn; }
void b4w_rekey(B4W *m, void (*key)(void *ctx, const float *raw, float *out), void *ctx) { if (!m->nr) return; for (int e = 0; e < m->n; e++) if (m->hasRaw[e]) key(ctx, m->raw + (size_t)e * (size_t)m->nr, m->x + (size_t)e * (size_t)m->ni); if (m->hasQ && m->qHas) key(ctx, m->qraw, m->q); }
void b4w_reset(B4W *m) { b4w_clear(m); m->t = 0; for (int d = 0; d < m->ni; d++) { m->w[d] = 1.f; m->g[d] = m->g[m->ni + d] = 0; } m->gn = 0; m->nWrite = m->nSame = m->nAsk = m->nAns = m->nFail = m->nSharp = m->nDoubt = m->nNew = 0; }
static float b4w_dist(const B4W *m, const float *a, const float *b) { float s = 0; for (int d = 0; d < m->ni; d++) { const float e = a[d] - b[d]; s += m->w[d] * e * e; } return s; }
#define B4W_HORIZON 20000                                // the comparisons a sense's mean is over at most
#define B4W_SAME(m) (1e-6f * (float)(m)->ni)             // as near as can be: the same situation
// the reading: the k nearest entries (and all as near as the nearest) vote by trust over distance; conf: 1 less the nearest's distance over that of the nearest entry of another act
int b4w_peek(const B4W *m, const float *key, float *conf, int *entry, float *dist) { if (conf) *conf = 0; if (entry) *entry = -1; if (m->n < 1) return -1;
  int best = -1, kk = m->k < m->n ? m->k : m->n, top[16]; float bd = 1e30f, td[16]; if (kk > 16) kk = 16; int nt = 0; const float same = B4W_SAME(m);
  float *dd = malloc(sizeof(float) * (size_t)m->n); if (!dd) return -1;
  for (int e = 0; e < m->n; e++) { float d = b4w_dist(m, key, m->x + (size_t)e * (size_t)m->ni); if (m->hl > 0) d *= 1.f + (float)(m->t - m->at[e]) / m->hl; if (m->stale > 0) d /= m->trust[e]; dd[e] = d; if (d < bd) { bd = d; best = e; }
    int at = nt; while (at > 0 && td[at - 1] > d) at--; if (at < kk) { const int end = nt < kk ? nt : kk - 1; for (int j = end; j > at; j--) { td[j] = td[j - 1]; top[j] = top[j - 1]; } td[at] = d; top[at] = e; if (nt < kk) nt++; } }
  int ans = m->tok[best];
  { // the vote: over the acts of the k nearest, and of every entry as near as the nearest
    int at[64], na = 0; float sc[64]; 
    for (int e = 0; e < m->n; e++) { int in = dd[e] <= bd + same; for (int j = 0; j < nt && !in; j++) in = top[j] == e; if (!in) continue; int a = -1; for (int j = 0; j < na; j++) if (at[j] == m->tok[e]) a = j; if (a < 0) { if (na >= 64) continue; a = na++; at[a] = m->tok[e]; sc[a] = 0; } sc[a] += m->trust[e] / (dd[e] + same); }
    int top1 = 0; for (int j = 1; j < na; j++) if (sc[j] > sc[top1]) top1 = j; ans = at[top1]; }
  float bo = 1e30f, bs = 1e30f; int be = best; for (int e = 0; e < m->n; e++) { if (m->tok[e] != ans) { if (dd[e] < bo) bo = dd[e]; } else if (dd[e] < bs) { bs = dd[e]; be = e; } }
  free(dd); if (conf) *conf = bo >= 1e30f ? 1.f : bo > 0 ? 1.f - bs / bo : 0.f; if (entry) *entry = be; if (dist) *dist = bs; return ans; }
int b4w_recall(B4W *m, const float *key, float *conf) { float c = 0; memcpy(m->q, key, sizeof(float) * (size_t)m->ni); m->hasQ = 1; m->nAsk++; const int a = b4w_peek(m, key, &c, NULL, NULL); if (conf) *conf = c; if (a < 0 || c < m->conf) return -1; m->nAns++; return a; }
void b4w_shown(B4W *m, const float *key, int tok, float sure) { m->triOn = 0; if (tok < 0) return; const int own = !key && m->nr && m->qHas; /* the situation asked about, and kept as sensed */ if (!key) { if (!m->hasQ) return; key = m->q; } m->t++; const size_t ni = (size_t)m->ni; const float same = B4W_SAME(m);
  int ew = -1; float dw = 0; const int said = b4w_peek(m, key, NULL, &ew, &dw);
  int er = -1; float dr = 1e30f; for (int e = 0; e < m->n; e++) if (m->tok[e] == tok) { const float d = b4w_dist(m, key, m->x + (size_t)e * ni); if (d < dr) { dr = d; er = e; } }
  if (said >= 0 && said != tok) { m->nFail++; // why it failed
    if (dw <= same) { m->trust[ew] *= 0.5f; m->nDoubt++; } // the same situation with another act: the old entry is doubted, not deleted
    else { if (er < 0) m->nNew++; if (m->stale > 0 && ew >= 0) { m->trust[ew] *= m->stale; if (m->trust[ew] < 1e-6f) m->trust[ew] = 1e-6f; m->nDoubt++; } } } // (stale) the entry that misled it is trusted less                           // nothing kept holds this act: a new thing
  // the senses compared, at a failure and at a success alike (from failures alone the weights only follow each failure's chance, and
  // reading got worse: s.6g): the nearest entry with the act shown against the nearest with another act (at a failure, the one that
  // misled it). A sense in which the other is farther than the right one tells them apart; each sense keeps the mean of that over
  // the latest comparisons, and its weight is exp(lr x that mean), the weights' mean 1.
  if ((m->lr > 0 || own) && er >= 0 && dr > same) { int eo = -1; float dO = 1e30f; if (said >= 0 && said != tok && dw > same) eo = ew; else for (int e = 0; e < m->n; e++) if (m->tok[e] != tok) { const float d = b4w_dist(m, key, m->x + (size_t)e * ni); if (d < dO) { dO = d; eo = e; } }
    if (eo >= 0 && own && m->hasRaw[er] && m->hasRaw[eo] && !(m->ownT && said >= 0 && said != tok && dr > dw)) { const size_t nr = (size_t)m->nr, by = sizeof(float) * nr; memcpy(m->tri, m->qraw, by); memcpy(m->tri + nr, m->raw + (size_t)er * nr, by); memcpy(m->tri + 2 * nr, m->raw + (size_t)eo * nr, by); m->triOn = said >= 0 && said != tok ? 2 : 1; } // (b4w_raw) the comparison, as three situations, for whoever makes the key
    if (eo >= 0 && m->lr > 0) { const float *xw = m->x + (size_t)eo * ni, *xr = m->x + (size_t)er * ni; float *g2 = m->g + ni;
      if (m->gn < B4W_HORIZON) m->gn++; const float rate = 1.f / (float)m->gn; double sum = 0;
      for (size_t d = 0; d < ni; d++) { const float a = key[d] - xw[d], b = key[d] - xr[d], c = a * a - b * b; m->g[d] += rate * (c - m->g[d]); g2[d] += rate * (c * c - g2[d]); const float var = g2[d] - m->g[d] * m->g[d];
        float v = m->gn < 8 || var <= 1e-12f ? 1.f : expf(m->lr * m->g[d] / sqrtf(var)); v = v < 0.02f ? 0.02f : v > 50.f ? 50.f : v; m->w[d] = v; sum += v; } // (in units of the sense's own spread of it: a loud sense that tells nothing stays at 1)
      const float sc = (float)((double)ni / sum); for (size_t d = 0; d < ni; d++) m->w[d] *= sc; m->nSharp++; } }
  if (er >= 0 && dr <= same) { m->trust[er] = m->trust[er] > sure ? m->trust[er] : sure; m->at[er] = m->t; m->nSame++; return; } // held already: made fresh
  int at = m->n; if (at >= m->cap) { at = 0; for (int e = 1; e < m->n; e++) if (m->trust[e] < m->trust[at] || (m->trust[e] == m->trust[at] && m->at[e] < m->at[at])) at = e; } else m->n++;
  if (m->nr) { m->hasRaw[at] = (char)own; if (own) memcpy(m->raw + (size_t)at * (size_t)m->nr, m->qraw, sizeof(float) * (size_t)m->nr); }
  memcpy(m->x + (size_t)at * ni, key, sizeof(float) * ni); m->tok[at] = tok; m->trust[at] = sure > 0 ? sure : 1e-3f; m->at[at] = m->t; m->nWrite++; }
int b4w_io(B4W *m, FILE *f, int wr) { int ok = 1; const size_t ni = (size_t)m->ni, cap = (size_t)m->cap; long head[13] = {m->n, m->hasQ, m->t, m->nWrite, m->nSame, m->nAsk, m->nAns, m->nFail, m->nSharp, m->nDoubt, m->nNew, m->cap, m->gn};
#define IO(p, n) ok = ok && (wr ? fwrite((p), sizeof *(p), (n), f) : fread((p), sizeof *(p), (n), f)) == (n)
  IO(head, (size_t)13); if (!wr) { if (!ok || head[11] != m->cap || head[0] < 0 || head[0] > m->cap) return 0; m->n = (int)head[0]; m->hasQ = (int)head[1]; m->t = head[2]; m->nWrite = head[3]; m->nSame = head[4]; m->nAsk = head[5]; m->nAns = head[6]; m->nFail = head[7]; m->nSharp = head[8]; m->nDoubt = head[9]; m->nNew = head[10]; m->gn = (int)head[12]; }
  if (!wr && m->nr) { memset(m->hasRaw, 0, cap); m->qHas = 0; m->triOn = 0; }
  IO(m->x, cap * ni); IO(m->w, ni); IO(m->q, ni); IO(m->trust, cap); IO(m->tok, cap); IO(m->at, cap); IO(m->g, 2 * ni);
#undef IO
  return ok; }
