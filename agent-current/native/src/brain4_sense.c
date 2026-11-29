// Sense-making (brain4_sense.h; native/findings/brain_v4_sense.md).
#include "brain4_sense.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int b4sm_set_parse(B4SMSet *s, const char *text) {
  if (!text) return 1; int ok = 1; const char *p = text;
  while (*p) { char key[16]; int kl = 0; while (*p && *p != '=' && *p != ',' && kl < 15) key[kl++] = *p++; key[kl] = 0; if (*p != '=') { ok = 0; while (*p && *p != ',') p++; if (*p) p++; continue; } p++; const double v = strtod(p, (char **)&p); if (*p == ',') p++;
#define K(nm) if (!strcmp(key, #nm)) s->nm = (__typeof__(s->nm))v; else
    K(sm) K(sch) K(S) K(W) K(C) K(nmin) K(npri) K(keep) K(zk) K(zs) K(dsp) K(lose) K(evK) K(mk) K(per) K(out) K(act) K(cur) K(cmin) K(res) K(mrg) K(npb) K(rlr) K(rx) K(dmin) K(deep) K(nul) ok = 0;
#undef K
  }
  if (s->S < 1) s->S = 1; if (s->S > 16) s->S = 16; if (s->W < 4) s->W = 4; if (s->C < 16) s->C = 16; if (s->nmin < 2) s->nmin = 2; if (s->npri < 1) s->npri = 1; if (s->npb < 2) s->npb = 2;
  return ok;
}
int b4sm_event(const B4SM *m, int ch, int up) { (void)m; return ch * 2 + (up ? 1 : 0); }
int b4sm_event_act(const B4SM *m, int j) { return 2 * m->nCh + j; }
static int kind_of(const B4SM *m, int e) { return e >= 2 * m->nCh ? 4 : e >= 2 * m->nObs ? 2 + (e & 1) : (e & 1); } // sense off/on, outcome down/up, own act
static int tol_of(int d) { return d / 16; }
static float chance_of(const B4SM *m, int y, int tol) { const double q = (double)(m->cnt[y] + 1) / (double)(m->t + 2), p = 1. - pow(1. - (q < 1. ? q : 0.999), 2 * tol + 1); return (float)(p < 0.999 ? p : 0.999); } // (nul) the chance Y falls in a window of 2 tol + 1 thoughts by luck
B4SM *b4sm_new(int obs_dim, int act_dim, const char *sense) {
  B4SM *m = calloc(1, sizeof *m); if (!m) abort(); const B4SMSet d = B4SM_SET_DEFAULT; m->set = d; if (sense && *sense && !b4sm_set_parse(&m->set, sense)) fprintf(stderr, "brain v4 sense: some settings weren't read: %s\n", sense);
  m->nObs = obs_dim; m->nAct = act_dim; m->nCh = obs_dim + 1; m->nE = 2 * m->nCh + act_dim; m->lead = m->leadWas = -1;
  if (!m->set.sm) return m;
  const size_t nc = (size_t)m->nCh, C = (size_t)m->set.C, no = (size_t)obs_dim;
  m->prev = calloc(nc, sizeof(float)); m->usual = calloc(nc, sizeof(float)); m->level = calloc(nc, sizeof(float)); m->x = calloc(no + 2 * (size_t)m->set.S, sizeof(float)); m->obsWas = calloc(no, sizeof(float));
  m->sh = calloc(C * no, sizeof(float)); m->sm = calloc(C * no, sizeof(float)); m->sx = calloc(C * no, sizeof(float)); m->lastT = malloc(sizeof(long) * (size_t)m->nE); m->cnt = calloc((size_t)m->nE, sizeof(long)); m->hitNow = calloc((size_t)m->nE, 1); m->ln = calloc(C, sizeof(B4SMLink)); m->actLast = malloc(sizeof(long) * (size_t)(act_dim > 0 ? act_dim : 1)); for (int j = 0; j < act_dim; j++) m->actLast[j] = -1000000; m->actPrev = -1000000; memset(m->leadRing, -1, sizeof m->leadRing); m->care = malloc(sizeof(float) * (size_t)m->nE); for (int e = 0; e < m->nE; e++) m->care[e] = 1.f; m->sc = calloc((size_t)(act_dim > 0 ? act_dim : 1) * (size_t)m->nE, sizeof(double)); m->sD = calloc((size_t)(act_dim > 0 ? act_dim : 1) * (size_t)m->nE, sizeof(long));
  for (int e = 0; e < m->nE; e++) m->lastT[e] = -1000000;
  m->hitBy = malloc(sizeof(int) * (size_t)m->nE); for (int e = 0; e < m->nE; e++) m->hitBy[e] = -1;
  for (int q = 0; q < B4SM_NPB; q++) m->pb[q].link = -1; if (m->set.res) { m->rmu = calloc(no ? no : 1, sizeof(float)); m->rf = calloc(no ? no : 1, sizeof(float)); for (int q = 0; q < B4SM_NPB; q++) m->pb[q].w = calloc(2 * (no + (size_t)(act_dim > 0 ? act_dim : 1) + 1), sizeof(float)); }
  for (int s = 0; s < 16; s++) m->slotLast[s] = -2000000;
  m->nW = (m->set.C + 63) / 64; m->bmDue = calloc((size_t)m->nW, sizeof(uint64_t)); m->bmX = calloc((size_t)m->nW * (size_t)m->nE, sizeof(uint64_t));
  m->ixH = 1; while (m->ixH < 2 * m->set.C) m->ixH <<= 1; m->ixHead = malloc(sizeof(int) * (size_t)m->ixH); for (int q = 0; q < m->ixH; q++) m->ixHead[q] = -1; m->ixNext = malloc(sizeof(int) * C); m->ixPrev = malloc(sizeof(int) * C); m->ixKey = malloc(sizeof(int) * C); for (size_t q = 0; q < C; q++) m->ixKey[q] = -1; m->dh = malloc(sizeof(int) * C); m->ndh = 0; m->freeLo = 0;
  if (m->set.deep) { m->hist = calloc((size_t)m->nE * B4SM_HIST, sizeof(long)); m->hn = calloc((size_t)m->nE, sizeof(int)); }
  return m;
}
B4SM *b4sm_create(int obs_dim, int act_dim, const char *sense, const char *settings, uint32_t seed) {
  B4SM *m = b4sm_new(obs_dim, act_dim, sense); m->b = b4_create(obs_dim + (m->set.sm ? 2 * m->set.S : 0), act_dim + (m->set.sm && m->set.act ? 1 : 0), settings, seed); /* (act) one output more: "test" */ if (!m->b) { b4sm_free(m); return NULL; } return m;
}
void b4sm_free(B4SM *m) { if (!m) return; if (m->b) b4_free(m->b); free(m->prev); free(m->usual); free(m->level); free(m->x); free(m->obsWas); free(m->sh); free(m->sm); free(m->sx); free(m->lastT); free(m->cnt); free(m->hitNow); free(m->ln); free(m->actLast); free(m->care); free(m->sc); free(m->sD); free(m->rmu); free(m->rf); for (int q = 0; q < B4SM_NPB; q++) free(m->pb[q].w); free(m->hitBy); free(m->bmDue); free(m->bmX); free(m->ixHead); free(m->ixNext); free(m->ixPrev); free(m->ixKey); free(m->dh); free(m->hist); free(m->hn); free(m); }
static int cond_holds(const B4SMLink *l, const float *o) { return l->cc < 0 || (l->cdir ? o[l->cc] > l->cthr : o[l->cc] < l->cthr); }
// The index (exact: link_find and link_make give what their full scans gave; only faster). A place not free is chained under the
// hash of its (X, Y); link_find walks that chain and keeps the lowest place that matches, as the scan from place 0 did. The refuted
// places sit in a heap by (born, place): the oldest refuted, ties to the lowest place, as the scan's strict "<" chose.
#define BM_SET(a, i) ((a)[(i) >> 6] |= 1ull << ((i) & 63))
#define BM_CLR(a, i) ((a)[(i) >> 6] &= ~(1ull << ((i) & 63)))
// a walk over the set bits of a (nW words) in rising place order, the word read again after each place (so a place changed by the body is seen as a full scan saw it)
#define BM_EACH(a, i) for (int w_ = 0, b_ = -1; w_ < m->nW; w_++, b_ = -1) for (uint64_t r_ = (a)[w_]; r_ && ((b_ = __builtin_ctzll(r_)), (i = w_ * 64 + b_), 1); r_ = b_ >= 63 ? 0 : (a)[w_] & (~0ull << (b_ + 1)))
static void due_set(B4SM *m, int i, long v) { m->ln[i].due = v; if (v >= 0) BM_SET(m->bmDue, i); else BM_CLR(m->bmDue, i); }
static int ix_h(const B4SM *m, int x, int y) { return (int)(((unsigned)x * 2654435761u ^ (unsigned)y * 40503u) & (unsigned)(m->ixH - 1)); }
static void ix_out(B4SM *m, int i) { const int k = m->ixKey[i]; if (k < 0) return; BM_CLR(m->bmX + (size_t)m->ln[i].x * (size_t)m->nW, i); const int p = m->ixPrev[i], n = m->ixNext[i]; if (p >= 0) m->ixNext[p] = n; else m->ixHead[k] = n; if (n >= 0) m->ixPrev[n] = p; m->ixKey[i] = -1; }
static void ix_in(B4SM *m, int i) { BM_SET(m->bmX + (size_t)m->ln[i].x * (size_t)m->nW, i); const int k = ix_h(m, m->ln[i].x, m->ln[i].y); m->ixKey[i] = k; m->ixPrev[i] = -1; m->ixNext[i] = m->ixHead[k]; if (m->ixHead[k] >= 0) m->ixPrev[m->ixHead[k]] = i; m->ixHead[k] = i; }
static int dh_less(const B4SM *m, int a, int b) { const long ba = m->ln[a].born, bb = m->ln[b].born; return ba < bb || (ba == bb && a < b); }
static void dh_push(B4SM *m, int i) { int q = m->ndh++; m->dh[q] = i; while (q > 0) { const int p = (q - 1) / 2; if (!dh_less(m, m->dh[q], m->dh[p])) break; const int t = m->dh[p]; m->dh[p] = m->dh[q]; m->dh[q] = t; q = p; } }
static int dh_pop(B4SM *m) { const int top = m->dh[0]; m->dh[0] = m->dh[--m->ndh]; int q = 0; for (;;) { const int a = 2 * q + 1, b = a + 1; int s = q; if (a < m->ndh && dh_less(m, m->dh[a], m->dh[s])) s = a; if (b < m->ndh && dh_less(m, m->dh[b], m->dh[s])) s = b; if (s == q) break; const int t = m->dh[s]; m->dh[s] = m->dh[q]; m->dh[q] = t; q = s; } return top; }
static void to_dead(B4SM *m, int i) { m->ln[i].st = B4SM_DEAD; dh_push(m, i); } // (a refuted place leaves DEAD only when link_make reuses it, as the heap's top)
static void to_free(B4SM *m, int i) { m->ln[i].st = B4SM_FREE; ix_out(m, i); if (i < m->freeLo) m->freeLo = i; }
static int slot_for(B4SM *m, int i) { // a kept link's slot: its schema's; else one no kept link speaks through; else the one whose link hit longest ago
  B4SMLink *l = &m->ln[i]; const int S = m->set.S;
  if (m->set.sch) { const int kx = kind_of(m, l->x), ky = kind_of(m, l->y); for (int q = 0; q < m->nSch; q++) { const B4SMSchema *s = &m->sch[q]; if (s->kx == kx && s->ky == ky && abs(s->d - l->d) * 4 <= s->d) { l->sc = q; m->sch[q].uses++; return s->slot; } } }
  int live[16] = {0}; for (int j = 0; j < m->set.C; j++) if (m->ln[j].st == B4SM_KEPT && j != i) live[m->ln[j].slot] = 1;
  int best = -1; for (int s = 0; s < S; s++) if (!live[s] && (best < 0 || m->slotLast[s] < m->slotLast[best])) best = s; // (the slot unused longest: what the core lately learned to read is not written over)
  if (best < 0) { best = 0; for (int s = 1; s < S; s++) if (m->slotLast[s] < m->slotLast[best]) best = s; for (int j = 0; j < m->set.C; j++) if (m->ln[j].st == B4SM_KEPT && j != i && m->ln[j].slot == best) { to_dead(m, j); m->undone++; } } // (none free: the stalest gives way)
  if (m->set.sch && m->nSch < B4SM_SCH) { B4SMSchema *s = &m->sch[m->nSch]; s->kx = kind_of(m, l->x); s->ky = kind_of(m, l->y); s->d = l->d; s->slot = best; s->uses = 1; l->sc = m->nSch++; }
  return best;
}
static int link_find(const B4SM *m, int x, int y, int d, int cc, int cdir) { int best = -1; for (int j = m->ixHead[ix_h(m, x, y)]; j >= 0; j = m->ixNext[j]) { const B4SMLink *l = &m->ln[j]; if ((best < 0 || j < best) && l->st != B4SM_FREE && l->x == x && l->y == y && l->cc == cc && (cc < 0 || l->cdir == cdir) && abs(l->d - d) <= tol_of(l->d)) best = j; } return best; } // (the lowest matching place, as a scan from 0)
static int link_make(B4SM *m, int x, int y, int d, int cc, int cdir, float cthr) { // a place for a new guess: a free one, the oldest refuted, the weakest tested candidate; -1: none
  int at = -1; long ob = 0; float wz = 2.f; const int C = m->set.C;
  (void)ob; for (int j = m->freeLo; j < C && at < 0; j++) if (m->ln[j].st == B4SM_FREE) at = j; m->freeLo = at < 0 ? C : at + 1;
  if (at < 0 && m->ndh > 0) at = dh_pop(m);
  if (at < 0) { for (int j = 0; j < C; j++) if (m->ln[j].st == B4SM_CAND && m->ln[j].n >= 2 && !m->ln[j].split && m->ln[j].z < wz) { at = j; wz = m->ln[j].z; } }
  if (at < 0) return -1;
  ix_out(m, at); BM_CLR(m->bmDue, at); B4SMLink *l = &m->ln[at]; memset(l, 0, sizeof *l); l->st = B4SM_CAND; l->x = x; l->y = y; l->d = d; l->cc = cc; l->cdir = cdir; l->cthr = cthr; l->slot = -1; l->sc = -1; l->born = m->t; l->due = -1; l->lastHit = -1000000; ix_in(m, at); if (m->dgOn) m->dgMade[m->dgB][d > m->set.W]++;
  memset(m->sh + (size_t)at * (size_t)m->nObs, 0, sizeof(float) * (size_t)m->nObs); memset(m->sm + (size_t)at * (size_t)m->nObs, 0, sizeof(float) * (size_t)m->nObs);
  if (m->set.sch) { const int kx = kind_of(m, x), ky = kind_of(m, y); for (int q = 0; q < m->nSch; q++) if (m->sch[q].kx == kx && m->sch[q].ky == ky && abs(m->sch[q].d - d) * 4 <= m->sch[q].d) { l->pri = 1; break; } }
  m->made++; return at;
}
static int link_split(B4SM *m, int i) { // learn why: the sense whose value at X tells this link's hits from its misses becomes a child link's condition; 1 when a child was made
  B4SMLink *l = &m->ln[i]; const int no = m->nObs; const float *sh = m->sh + (size_t)i * (size_t)no, *sm = m->sm + (size_t)i * (size_t)no; if (l->cc >= 0 || l->split || l->h < 2 || l->n - l->h < 2) return 0;
  int bc = -1; float bd = m->set.dsp, mh = 0, mm = 0; for (int c = 0; c < no; c++) { const float a = sh[c] / (float)l->h, b = sm[c] / (float)(l->n - l->h), df = fabsf(a - b); if (df >= bd) { bd = df; bc = c; mh = a; mm = b; } }
  if (bc < 0 || link_find(m, l->x, l->y, l->d, bc, mh > mm) >= 0) return 0;
  const int x = l->x, y = l->y, d = l->d, pri = l->pri, ch = link_make(m, x, y, d, bc, mh > mm, 0.5f * (mh + mm)); if (ch < 0 || ch == i) return 0; (void)pri; m->ln[ch].pri = 1; /* (the parent already showed the link: the child has only its condition to show) */ m->ln[i].split = 1; m->splits++; return 1;
}
static void prob_end(B4SM *m, int i);
static void link_keep(B4SM *m, int i, int hit, float share) { B4SMLink *l = &m->ln[i]; prob_end(m, i); l->st = B4SM_KEPT; l->r = share; l->r0 = share > 0.95f ? 0.95f : share; l->miss = 0; l->nk = 0; l->keptAt = m->t; l->slot = slot_for(m, i); m->slotLast[l->slot] = m->t; m->kept++;
  if (m->set.mrg && hit && m->lastT[l->y] == m->t) { m->hitNow[l->y] = 1; m->hitBy[l->y] = i; } } // (mrg) a cue that reaches the bar at the same thought finds the event explained, and merges
static void prob_end(B4SM *m, int i) { B4SMLink *l = &m->ln[i]; if (l->pbi) { m->pb[l->pbi - 1].link = -1; l->pbi = 0; } }
static int prob_begin(B4SM *m, int i) { B4SMLink *l = &m->ln[i]; if (l->pbi) return 1; int q = 0; while (q < B4SM_NPB && m->pb[q].link >= 0) q++; if (q == B4SM_NPB) return 0; m->pb[q].link = i; m->pb[q].fl = 0; m->pb[q].n = 0; for (int k = 0; k < 2; k++) m->pb[q].sse[k] = m->pb[q].sst[k] = m->pb[q].mu[k] = 0; memset(m->pb[q].w, 0, sizeof(float) * 2 * (size_t)(m->nObs + (m->nAct > 0 ? m->nAct : 1) + 1)); l->pbi = q + 1; return 1; }
static void link_keep(B4SM *m, int i, int hit, float share);
static void link_judge(B4SM *m, int i, int hit, float share) { // (res, s.17) at the keep bar: is its message (the rise and the pulse its slot would give) already in the senses?
  B4SMLink *l = &m->ln[i]; const int q = l->pbi - 1; for (int k = 0; k < 2; k++) l->dup[k] = m->pb[q].sst[k] > 1e-9 ? (float)(1. - m->pb[q].sse[k] / m->pb[q].sst[k]) : 0.f; prob_end(m, i); m->probed++;
  if (l->dup[0] >= m->set.rx && l->dup[1] >= m->set.rx) { to_dead(m, i); m->redund++; return; } // the senses already give both: nothing new to tell the core; remembered as refuted
  link_keep(m, i, hit, share); }
static void link_tested(B4SM *m, int i, int hit) {
  B4SMLink *l = &m->ln[i]; const int no = m->nObs; float *sh = m->sh + (size_t)i * (size_t)no, *sm = m->sm + (size_t)i * (size_t)no; const float *sx = m->sx + (size_t)i * (size_t)no;
  l->n++; l->h += hit; if (m->dgOn && l->st == B4SM_KEPT) m->dg[m->dgB][l->d > m->set.W][l->keptAt < m->dgSwT][hit]++; for (int c = 0; c < no; c++) (hit ? sh : sm)[c] += sx[c]; if (hit) { l->lastHit = m->t; if (l->st == B4SM_KEPT) m->slotLast[l->slot] = m->t; }
  const int tol = tol_of(l->d); float p0 = (float)(m->cnt[l->y] + 1) / (float)(m->t + 2) * (float)(2 * tol + 1); if (m->set.nul) p0 = chance_of(m, l->y, tol); else if (p0 > 0.5f) p0 = 0.5f;
  l->z = ((float)l->h - (float)l->n * p0) / sqrtf((float)l->n * p0 * (1.f - p0) + 1e-6f); const float share = (float)l->h / (float)l->n;
  if (l->pbi) m->pb[l->pbi - 1].fl++; // (res) one more of its predictions watched by the model of its message
  if (l->st == B4SM_PROB) { if (m->pb[l->pbi - 1].fl < m->set.npb) return; if (share >= m->set.keep && l->z >= m->set.zk) link_judge(m, i, hit, share); else { l->st = B4SM_CAND; prob_end(m, i); } return; } // on probation: at the bar, waiting until enough was watched
  if (m->set.res && l->st == B4SM_CAND) { if (l->n >= 3 && share >= m->set.keep) prob_begin(m, i); else prob_end(m, i); } // a guess that may come to be kept: its message is watched from now on
  if (l->st == B4SM_KEPT) { l->nk++; l->r += 0.15f * ((float)hit - l->r); l->miss = hit ? 0 : l->miss + 1; if ((l->nk >= m->set.nmin && l->r < m->set.lose) || (m->set.out && powf(1.f - l->r0, (float)l->miss) < 0.01f)) { // (out: misses its own record makes a surprise, Yu & Dayan 2005: with a record of 0.95, two in a row)
    m->undone++; l->slot = -1; if (link_split(m, i)) l->st = B4SM_CAND; else to_dead(m, i); } return; } // a kept link that stopped predicting is taken out again; first it asks why (a split on what differed)
  if (l->n >= (l->pri ? m->set.npri : m->set.nmin) && share >= m->set.keep && l->z >= m->set.zk) { if (m->set.res) { if (!prob_begin(m, i)) return; /* (no room to watch its message: it waits as a guess) */ if (m->pb[l->pbi - 1].fl < m->set.npb) { l->st = B4SM_PROB; return; } link_judge(m, i, hit, share); return; } link_keep(m, i, hit, share); return; }
  if (l->n >= m->set.nmin && l->z >= m->set.zs && share < m->set.keep && link_split(m, i)) return;
  if (l->n >= 4 && l->h == 0) { if (m->set.act && l->x >= 2 * m->nCh) to_dead(m, i); else to_free(m, i); m->dropped++; } // ((act) an own act's guess is tested only by clean tries: four of them with nothing are remembered as refuted) // (too little to remember it by: it may be guessed again)
  else if ((l->n >= 2 * m->set.nmin && l->z < 1.f) || l->n >= 8 * m->set.nmin) { to_dead(m, i); m->dropped++; }
}
// (mrg, s.17) a guess whose prediction came true at the thought a kept link already predicted the same event: a co-hit. It carries the
// same signal as that link; when it meets the keep rule with its co-hits counted it is kept into that link's slot (one feature for the cause).
static void link_cohit(B4SM *m, int i) {
  B4SMLink *l = &m->ln[i]; const int g = m->hitBy[l->y]; if (g < 0 || g == i || m->ln[g].st != B4SM_KEPT || m->ln[g].slot < 0 || m->ln[g].x == l->x) return; l->co++;
  const int n = l->n + l->co, h = l->h + l->co, tol = tol_of(l->d); float p0 = (float)(m->cnt[l->y] + 1) / (float)(m->t + 2) * (float)(2 * tol + 1); if (m->set.nul) p0 = chance_of(m, l->y, tol); else if (p0 > 0.5f) p0 = 0.5f;
  const float z = ((float)h - (float)n * p0) / sqrtf((float)n * p0 * (1.f - p0) + 1e-6f), share = (float)h / (float)n;
  if (n >= (l->pri ? m->set.npri : m->set.nmin) && share >= m->set.keep && z >= m->set.zk) { prob_end(m, i); l->st = B4SM_KEPT; l->r = share; l->r0 = share > 0.95f ? 0.95f : share; l->miss = 0; l->nk = 0; l->keptAt = m->t; l->slot = m->ln[g].slot; l->sc = m->ln[g].sc; l->mg = 1; l->z = z; m->slotLast[l->slot] = m->t; m->merged++; } // (it speaks through a slot whose message was already judged: no probation of its own)
}
void b4sm_observe(B4SM *m, const float *obs, float reward, int lead, float *slots) {
  if (!m->set.sm) return; const int no = m->nObs, nc = m->nCh, C = m->set.C, S = m->set.S; const long t = m->t; int ev[64], nev = 0; long evT[64]; m->lostNow = 0;
  // 1. notice: events (a change larger than usual, away from the usual level); the own act's event belongs to the thought before
  if (m->set.act && lead >= 0 && lead < m->nAct && t > 0) { m->actPrev = m->actLast[lead]; m->actLast[lead] = t - 1; m->leadRing[(t - 1) & 127] = (int8_t)lead; } // (act) when this act last led before now
  if (lead >= 0 && lead != m->leadWas && t > 0) { ev[nev] = b4sm_event_act(m, lead); evT[nev++] = t - 1; } m->leadWas = lead;
  for (int c = 0; c < nc; c++) { const float x = c < no ? obs[c] : reward, dx = x - m->prev[c], ad = fabsf(dx); const float a = t < 100 ? 1.f / (float)(t + 1) : 0.01f;
    if (t > 0 && ad > m->set.evK * m->usual[c] && ad > 1e-3f && fabsf(x - m->level[c]) > fabsf(m->prev[c] - m->level[c]) && nev < 64) { ev[nev] = b4sm_event(m, c, dx > 0); evT[nev++] = t; }
    if (t > 0) m->usual[c] += a * (ad - m->usual[c]); m->level[c] += a * (x - m->level[c]); m->prev[c] = x; }
  for (int q = 0; q < nev; q++) { m->lastT[ev[q]] = evT[q]; m->cnt[ev[q]]++; m->hitNow[ev[q]] = 0; m->hitBy[ev[q]] = -1; }
  if (m->set.act) { m->nEvNow = 0; for (int q = 0; q < nev; q++) if (ev[q] < 2 * nc) m->evNow[m->nEvNow++] = ev[q];
    // (act) explaining away: an event that a kept link from an own act gives, with that act done about its lag ago, is explained, whether or not a prediction was in flight (so it starts no new guesses and counts for no other cue)
    for (int q = 0; q < nev; q++) { const int y = ev[q]; if (y >= 2 * nc) continue; for (int i = 0; i < C && !m->hitNow[y]; i++) { const B4SMLink *l = &m->ln[i]; if (l->st != B4SM_KEPT || l->y != y || l->x < 2 * nc || l->d + tol_of(l->d) + 1 > 120) continue; const int j = l->x - 2 * nc; for (long u = evT[q] - l->d - tol_of(l->d) - 1; u <= evT[q] - l->d + tol_of(l->d) + 1; u++) if (u >= 0 && m->leadRing[u & 127] == j) { m->hitNow[y] = 1; m->hitBy[y] = i; break; } } } }
  // 2. test: predictions in flight that are met or overdue
  for (int pass = 0; pass < 2; pass++) { int i; BM_EACH(m->bmDue, i) { B4SMLink *l = &m->ln[i]; if ((pass ? l->st != B4SM_CAND && l->st != B4SM_PROB : l->st != B4SM_KEPT) || l->due < 0) continue; const int tol = tol_of(l->d); // (only the places with a prediction in flight, in place order) // kept links first: what they predicted is explained
    if (m->lastT[l->y] >= l->due - tol && m->lastT[l->y] <= l->due + tol) { due_set(m, i, -1); if (pass && m->lastT[l->y] == t && m->hitNow[l->y]) { if (m->set.mrg) link_cohit(m, i); continue; } /* blocking (Kamin 1969): an outcome a kept link already predicted teaches nothing about another cue ((mrg) but it shows the cue carries the same signal) */ if (!pass && m->lastT[l->y] == t) { m->hitNow[l->y] = 1; m->hitBy[l->y] = i; } link_tested(m, i, 1); }
    else if (t >= l->due + tol) { due_set(m, i, -1); link_tested(m, i, 0); } } }
  // 3. each event starts the predictions of the links it is the X of (one in flight a link)
  for (int q = 0; q < nev; q++) { const float *o = evT[q] == t ? obs : m->obsWas; int i; BM_EACH(m->bmX + (size_t)ev[q] * (size_t)m->nW, i) { B4SMLink *l = &m->ln[i]; /* (only the places whose X this event is) */ if ((l->st != B4SM_CAND && l->st != B4SM_KEPT && l->st != B4SM_PROB) || l->x != ev[q] || l->due >= 0 || !cond_holds(l, o)) continue; if (m->set.act && ev[q] >= 2 * nc && m->actPrev > evT[q] - l->d + tol_of(l->d)) continue; /* (act) an own act repeated before its consequence could have come is not a new trial (what follows may answer the earlier one) */ due_set(m, i, evT[q] + l->d); l->x0 = evT[q]; memcpy(m->sx + (size_t)i * (size_t)no, o, sizeof(float) * (size_t)no); } }
  // 4. a surprise (an event of a sense or the outcome that no kept link predicted): look back, guess
  for (int q = 0; q < nev; q++) { const int y = ev[q]; if (y >= 2 * nc) continue; if (m->hitNow[y]) { m->explained++; continue; } m->surprises++; if (m->dgOn) m->dgSur[m->dgB]++; int made = 0, seen[2][64], ns = 0;
    for (int back = 0; back < m->rn && made < m->set.mk; back++) { const int ri = (m->rp - 1 - back + 2 * B4SM_RING) % B4SM_RING, x = m->ring[ri].e; const long d = evT[q] - m->ring[ri].t; if (d > m->set.W) break; if (d < 2 || d < m->set.dmin || x == y) continue;
      int k = 0; for (int u = 0; u < ns; u++) if (seen[0][u] == x) k = ++seen[1][u]; if (!k && ns < 64) { seen[0][ns] = x; seen[1][ns++] = 1; k = 1; } if (k > m->set.per) continue; // (the newest few of each kind)
      if (link_find(m, x, y, (int)d, -1, 0) >= 0) continue; if (link_make(m, x, y, (int)d, -1, 0, 0) >= 0) made++; }
    if (m->set.deep && !made) { const long T = evT[q]; long lo = m->set.W; // (deep) nothing new within W: on back through the memory by cue, band by band, while the surprise has no new guess
      while (!made && lo < T) { const long hi = 2 * lo; for (int x = 0; x < m->nE; x++) { if (x == y) continue; const int nh = m->hn[x] < B4SM_HIST ? m->hn[x] : B4SM_HIST; int k = 0;
          for (int u = 0; u < nh && k < m->set.per; u++) { const long d = T - m->hist[(size_t)x * B4SM_HIST + (size_t)((m->hn[x] - 1 - u) % B4SM_HIST)]; if (d <= lo) continue; if (d > hi) break; k++; if (d < m->set.dmin) continue;
            if (link_find(m, x, y, (int)d, -1, 0) >= 0) continue; if (link_make(m, x, y, (int)d, -1, 0, 0) >= 0) made++; } } lo = hi; }
      m->deepMade += made; if (!made) { m->lost++; m->lostNow = 1; if (m->dgOn) m->dgLost[m->dgB]++; } } }
  if (m->set.deep) for (int q = 0; q < nev; q++) m->hist[(size_t)ev[q] * B4SM_HIST + (size_t)(m->hn[ev[q]]++ % B4SM_HIST)] = evT[q];
  for (int q = 0; q < nev; q++) { m->ring[m->rp].e = ev[q]; m->ring[m->rp].t = evT[q]; m->rp = (m->rp + 1) % B4SM_RING; if (m->rn < B4SM_RING) m->rn++; }
  // 5. the kept links' slots: a rise from X to the thought before Y is due, and a pulse there
  if (slots) { memset(slots, 0, sizeof(float) * 2 * (size_t)S); int i; BM_EACH(m->bmDue, i) { const B4SMLink *l = &m->ln[i]; if (l->st != B4SM_KEPT || l->due < 0 || l->slot < 0) continue; const long el = t - l->x0 + 1; if (el < 1 || el > l->d) continue; const float v = (float)el / (float)l->d; if (m->dgOn) m->dgUse[l->d > m->set.W][l->keptAt < m->dgSwT]++; if (v > slots[2 * l->slot]) slots[2 * l->slot] = v; if (el == l->d) slots[2 * l->slot + 1] = 1.f; } }
  // (res, s.17) the links on probation: the rise and the pulse each one's slot would give now, predicted from this thought's senses (less their running means) and the last act by a normalised delta rule; its error is counted before the step (what the senses give without having seen this thought) over the later half of the probation
  if (m->set.res) { const int na = m->nAct > 0 ? m->nAct : 1, la = lead >= 0 && lead < m->nAct ? lead : -1, nw = no + na + 1; float nf = 1.01f + (la >= 0 ? 0.09f : 0.f); for (int i = 0; i < no; i++) { m->rf[i] = obs[i] - m->rmu[i]; nf += m->rf[i] * m->rf[i]; } // (the constant enters at 0.1 and the act at 0.3, and the step is shared over 1 + the inputs: in a thought with no sense on, the model barely moves, so it cannot follow a slow rise by itself)
    for (int q = 0; q < B4SM_NPB; q++) { if (m->pb[q].link < 0) continue; const B4SMLink *l = &m->ln[m->pb[q].link]; if (l->pbi != q + 1 || (l->st != B4SM_CAND && l->st != B4SM_PROB)) { m->pb[q].link = -1; continue; } /* (the guess was dropped or its place reused) */ float v[2] = {0, 0}; if (l->due >= 0) { const long el = t - l->x0 + 1; if (el >= 1 && el <= l->d) { v[0] = (float)el / (float)l->d; v[1] = el == l->d; } }
      for (int k = 0; k < 2; k++) { float *w = m->pb[q].w + k * nw, p = 0.1f * w[no + na]; for (int i = 0; i < no; i++) p += w[i] * m->rf[i]; if (la >= 0) p += 0.3f * w[no + la]; const float e = v[k] - p; if (2 * m->pb[q].fl >= m->set.npb) { m->pb[q].sse[k] += (double)e * e; m->pb[q].sst[k] += ((double)v[k] - m->pb[q].mu[k]) * ((double)v[k] - m->pb[q].mu[k]); }
        m->pb[q].mu[k] += ((double)v[k] - m->pb[q].mu[k]) / (double)(m->pb[q].n + 1); const float g = m->set.rlr * e / nf; for (int i = 0; i < no; i++) w[i] += g * m->rf[i]; if (la >= 0) w[no + la] += 0.3f * g; w[no + na] += 0.1f * g; } m->pb[q].n++; }
    for (int i = 0; i < no; i++) m->rmu[i] += (t < 100 ? 1.f / (float)(t + 1) : 0.01f) * (obs[i] - m->rmu[i]); }
  if (no > 0) memcpy(m->obsWas, obs, sizeof(float) * (size_t)no); m->t++;
}
// Stage 4, acting to test a guess (B4SMSet act). Curiosity as information gain (Gottlieb, Oudeyer et al. 2013): what one clean test
// of an own act is expected to tell about the guesses whose X it is, each guess a Beta(h + 1, n - h + 1) belief about its hit share
// (the mutual information of the next outcome and that share). An intervention (Gopnik et al. 2004; Pearl's do): the act is held
// back until it has been quiet for the longest lag among those guesses, done once, and held back again until their predictions
// resolve. The brain starts one by its "test" output; the module only picks which act the test is of (the most informative).
static double digam(double x) { double r = 0; while (x < 6) { r -= 1 / x; x += 1; } const double f = 1 / (x * x); return r + log(x) - 0.5 / x - f * (1. / 12 - f * (1. / 120 - f / 252)); }
static double bald(double a, double b) { const double p = a / (a + b), hp = -(p * log(p) + (1 - p) * log(1 - p)), eh = -(p * (digam(a + 1) - digam(a + b + 1)) + (1 - p) * (digam(b + 1) - digam(a + b + 1))); return hp > eh ? hp - eh : 0; }
double b4sm_gain(const B4SM *m, int j, int y, long *lagMax) { double g = 0; long D = 0; const int x = b4sm_event_act(m, j); for (int i = 0; i < m->set.C; i++) { const B4SMLink *l = &m->ln[i]; if ((l->st != B4SM_CAND && l->st != B4SM_KEPT) || l->x != x || l->due >= 0 || (y >= 0 && l->y != y)) continue; g += bald(l->h + 1, l->n - l->h + 1); const long d = l->d + tol_of(l->d) + 1; if (d > D) D = d; } if (lagMax) *lagMax = D; return g; }
int b4sm_plan(B4SM *m, int wantTest, int *doAct, int *holdAct) {
  *doAct = -1; *holdAct = -1; if (!m->set.sm || !m->set.act) return 0; const long now = m->t - 1; // (the act chosen now is the one b4sm_observe hears of at its next call, as of thought now)
  if (m->xp == 0) { if (!wantTest) return 0; const int nE = m->nE, x0 = 2 * m->nCh; int bj = -1, by = -1; double bg = 0; memset(m->sc, 0, sizeof(double) * (size_t)m->nAct * (size_t)nE); memset(m->sD, 0, sizeof(long) * (size_t)m->nAct * (size_t)nE);
    for (int i = 0; i < m->set.C; i++) { const B4SMLink *l = &m->ln[i]; if ((l->st != B4SM_CAND && l->st != B4SM_KEPT) || l->x < x0 || l->due >= 0) continue; const int q = (l->x - x0) * nE + l->y; m->sc[q] += bald(l->h + 1, l->n - l->h + 1); const long d = l->d + tol_of(l->d) + 1; if (d > m->sD[q]) m->sD[q] = d; }
    for (int j = 0; j < m->nAct; j++) for (int y = 0; y < nE; y++) { if (m->care[y] < m->set.cmin) continue; const double g = m->sc[j * nE + y] * (double)m->care[y]; if (g > bg) { bg = g; bj = j; by = y; } } // the competing guesses about one event from one act: the family whose test tells most about what matters most
    if (bj < 0) return 0; { int bh = -1; long bd = 0; for (int i = 0; i < m->set.C; i++) { const B4SMLink *l = &m->ln[i]; if ((l->st != B4SM_CAND && l->st != B4SM_KEPT) || l->x != x0 + bj || l->y != by || l->due >= 0) continue; const long d = l->d + tol_of(l->d) + 1; if (l->h > bh || (l->h == bh && d > bd)) { bh = l->h; bd = d; } } m->sD[bj * nE + by] = bd; } // the quiet is as long as the lag of the family's best-supported guess (none with a hit yet: the longest)
    m->xj = bj; m->xy = by; m->xD = m->sD[bj * nE + by]; m->xIG = (float)bg; m->xp = 1; m->exps++; if (bj < 8) m->xByAct[bj]++; m->xDsum += m->xD; }
  if (m->xp == 1) { if (now - m->actLast[m->xj] > m->xD) { m->xp = 2; m->xDoAt = now; *doAct = m->xj; return 1; } *holdAct = m->xj; return 1; }
  if (now > m->xDoAt + m->xD) { m->xp = 0; m->expDone++; m->relief += m->set.cur * m->xIG; return 0; } // resolved: the relief is felt at the next thought
  *holdAct = m->xj; return 1;
}
const float *b4sm_step(B4SM *m, const float *obs, float reward, int done) {
  if (!m->set.sm) return b4_step(m->b, obs, reward, done);
  memcpy(m->x, obs, sizeof(float) * (size_t)m->nObs); b4sm_observe(m, obs, reward, m->lead, m->x + m->nObs);
  if (m->set.act) { int doA, holdA; b4sm_plan(m, m->wantTest, &doA, &holdA); uint32_t mask = 0; double val[32] = {0}; const int NA = m->nAct; // the intervention's acts are driven, so the brain learns them as its own
    if (doA >= 0) { for (int q = 0; q <= NA && q < 32; q++) { mask |= 1u << q; val[q] = q == doA ? 0.999 : -0.999; } } else if (holdA >= 0 && holdA < 32) { mask = 1u << holdA; val[holdA] = -0.999; }
    const float r = reward + m->relief; m->relief = 0; b4_feed(m->b, m->x, (double)r, done != 0, done != 0, (double)m->b->explore, &m->b->rng, mask, mask ? val : NULL); b4_run(m->b); if (done) { m->lead = -1; m->wantTest = 0; return NULL; }
    { const float v = b4_value(m->b), dv = fabsf(v - m->vWas); m->vWas = v; if (m->t > 1) { m->dvUsual += 0.01f * (dv - m->dvUsual); for (int q = 0; q < m->nEvNow; q++) m->care[m->evNow[q]] += 0.05f * (dv / (m->dvUsual + 1e-6f) - m->care[m->evNow[q]]); } } // care: how much this thought's events moved what it expects to feel, against the usual
    const float *a = m->b->k.out; int j = 0; for (int q = 1; q < NA; q++) if (a[q] > a[j]) j = q; m->lead = j; m->wantTest = a[NA] > a[j]; return a; }
  const float *a = b4_step(m->b, m->x, reward, done); if (a) { int j = 0; for (int q = 1; q < m->nAct; q++) if (a[q] > a[j]) j = q; m->lead = j; } else m->lead = -1;
  return a;
}
