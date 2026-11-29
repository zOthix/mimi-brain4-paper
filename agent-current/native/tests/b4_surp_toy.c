// M3 toy (native/findings/brain_v4_m3.md): chg-toy-b's streams, seeds and bars run through S (src/brain4_surp.h, the change detector carried
// from chg without its own predictor; no core here, so no surprise: the alarms are change and novelty only, as in chg). Was rule chg-toy (native/findings/brain_v4_change.md s.3.1): the change detector (src/brain4_chg.h) on streams of 4 sense groups where
// one group changes (a tone moves, a new image, the noise's mean shifts) or only gets noisier (or back), and a group that wanders and
// never changes. Beside it, the global surprise alarm of the library's rule (b4s_sfeel: fast 1/16 over slow 2000 by 3 se, cool 256).
// usage: b4_chg_probe [seeds=8] [life=40000] [settings]
#include "brain4_surp.h"
#include <stdint.h>
typedef struct { uint64_t s; } R;
static double ru(R *r) { r->s ^= r->s << 13; r->s ^= r->s >> 7; r->s ^= r->s << 17; return (double)(r->s >> 11) * (1.0 / 9007199254740992.0); }
static float rn(R *r) { double a = ru(r), b = ru(r); if (a < 1e-300) a = 1e-300; return (float)(sqrt(-2 * log(a)) * cos(6.283185307179586 * b)); }
enum { NT = 32, NI = 64, NN = 16, NS = 8, D = NT + NI + NN + NS, MAXE = 256, MAXA = 8192 };
typedef struct { long t; int kind, g; } Ev; typedef struct { long t; int g, k; } Al;
static int score(const Ev *ev, int ne, const Al *al, int na, long life, int grouped, double *o) { // o: true, hits(right group), right first, lat sum..., null, fa null, stationary thoughts, fa stationary
  int lat[MAXE], nl = 0; for (int e = 0; e < ne; e++) { if (ev[e].kind >= 3) continue; o[0]++; long first = -1; int fg = -1, hitT = -1;
    for (int a = 0; a < na; a++) if (al[a].t >= ev[e].t && al[a].t <= ev[e].t + 100) { if (first < 0) { first = al[a].t; fg = al[a].g; } if (hitT < 0 && (!grouped || al[a].g == ev[e].g)) hitT = (int)(al[a].t - ev[e].t); }
    if (hitT >= 0) { o[1]++; lat[nl++] = hitT; } if (first >= 0) { o[2] += !grouped || fg == ev[e].g; o[9]++; } }
  for (int a = 0; a < na; a++) { int expl = 0, nul = 0; for (int e = 0; e < ne; e++) { const long d = al[a].t - ev[e].t; if (ev[e].kind < 3 && d >= 0 && d <= 100) expl = 1; if (ev[e].kind >= 3 && d >= 0 && d <= 200) nul = 1; } if (expl) continue; if (nul) o[5]++; else o[7]++; }
  for (int e = 0; e < ne; e++) o[4] += ev[e].kind >= 3;
  long stat = 0; for (long t = 2000; t < life; t += 1) { int in = 0; for (int e = 0; e < ne; e++) { const long d = t - ev[e].t; if (d >= 0 && d <= (ev[e].kind < 3 ? 100 : 200)) { in = 1; break; } } stat += !in; } o[6] += (double)stat;
  for (int i = 1; i < nl; i++) for (int j = i; j > 0 && lat[j] < lat[j - 1]; j--) { int z = lat[j]; lat[j] = lat[j - 1]; lat[j - 1] = z; }
  o[3] += nl ? lat[nl / 2] : 999; return nl; }
int main(int argc, char **argv) {
  const int seeds = argc > 1 ? atoi(argv[1]) : 8; const long life = argc > 2 ? atol(argv[2]) : 40000; B4QSet set = b4q_set_default(); if (argc > 3 && !b4q_set_parse(&set, argv[3])) { fprintf(stderr, "bad settings\n"); return 2; }
  const int st[4] = {0, NT, NT + NI, NT + NI + NN}, ln[4] = {NT, NI, NN, NS}; const char *gn[4] = {"tone", "image", "noise", "state"};
  double A[10] = {0}, Bz[10] = {0}; int allLat[64], nLat = 0; long kindHit[3][3] = {{0}}; double tauSum[4] = {0}, thC[4] = {0}, thN[4] = {0}; long alK[4][2] = {{0}}, hitK[4][2] = {{0}}, faG[4][2] = {{0}}; double p0s[4][2] = {{0}}; static long diag[4][2][5][5];
  for (int sd = 0; sd < seeds; sd++) { R r = {0x9E3779B97F4A7C15ull ^ (uint64_t)(sd + 1) * 0xD1B54A32D192ED03ull}; for (int i = 0; i < 10; i++) ru(&r);
    B4Q *sq = b4q_new(&set, D, 4, st, ln); B4X *x = sq->x; float obs[D], img[NI], m[NN], sv[NS] = {0}, sig[3] = {1, 1, 1}; int c = 8; for (int i = 0; i < NI; i++) img[i] = ru(&r) < 0.5 ? -0.5f : 0.5f; for (int i = 0; i < NN; i++) m[i] = 0;
    Ev ev[MAXE]; int ne = 0; Al al[MAXA], bl[MAXA]; int na = 0, nb = 0; long next = 2000 + (long)(ru(&r) * 800);
    double bM = 0, bV = 0, bF = 0; long bN = 0; int bCool = 0;
    for (long t = 0; t < life; t++) {
      if (t == next && ne < MAXE) { const int k = (int)(ru(&r) * 6) % 6; Ev e = {t, k, k < 3 ? k : k - 3};
        if (k == 0) { int n; do n = (int)(ru(&r) * NT) % NT; while (abs(n - c) < 6); c = n; } else if (k == 1) { for (int i = 0; i < NI; i++) img[i] = ru(&r) < 0.5 ? -0.5f : 0.5f; }
        else if (k == 2) { for (int i = 0; i < NN; i++) m[i] += ru(&r) < 0.5 ? -0.75f : 0.75f; } else sig[k - 3] = sig[k - 3] > 1.5f ? 1.f : 2.f;
        ev[ne++] = e; next = t + 800 + (long)(ru(&r) * 800); }
      for (int i = 0; i < NT; i++) { const float d = (float)(i - c); obs[i] = expf(-d * d / (2.f * 1.5f * 1.5f)) + 0.3f * sig[0] * rn(&r); }
      for (int i = 0; i < NI; i++) obs[NT + i] = img[i] + 0.3f * sig[1] * rn(&r);
      for (int i = 0; i < NN; i++) obs[NT + NI + i] = m[i] + sig[2] * rn(&r);
      for (int i = 0; i < NS; i++) { sv[i] = 0.98f * sv[i] + 0.2f * rn(&r); obs[NT + NI + NN + i] = sv[i]; }
      b4q_see(sq, obs, 0.f, NULL, NULL);
      if (x->alarmG >= 0 && t >= 2000 && na < MAXA) { al[na].t = t; al[na].g = x->alarmG; al[na].k = x->alarmK; na++; }
      // the global surprise alarm (baseline)
      double E = 0; for (int g = 0; g < 4; g++) E += x->g[g].e * x->g[g].n; E /= D; if (t > 1) { const long n = ++bN; const double ab = 1.0 / (double)(n < 2000 ? n : 2000), d = E - bM; bM += ab * d; bV = (1 - ab) * (bV + ab * d * d); if (n == 1) bF = E; else bF += (E - bF) / 16.0;
        const int hi = n >= 256 && (bF - bM) / sqrt((bV > 1e-12 ? bV : 1e-12) * (1 / 16.0) / (2 - 1 / 16.0)) > 3.0; if (bCool > 0) bCool--; else if (hi) { if (t >= 2000 && nb < MAXA) { bl[nb].t = t; bl[nb].g = -1; bl[nb].k = 0; nb++; } bCool = 256; bF = bM; } } }
    if (getenv("CHG_DIAG")) for (int q = 0; q < na; q++) { long lt = -1, ln = -1; int expl = 0; for (int e = 0; e < ne; e++) { const long d = al[q].t - ev[e].t; if (d < 0) continue; if (ev[e].kind < 3 && d <= 100) expl = 1; if (ev[e].g == al[q].g) { if (ev[e].kind < 3) lt = d; else ln = d; } }
      if (!expl) { const int bt = lt < 0 ? 4 : lt <= 300 ? 0 : lt <= 1000 ? 1 : lt <= 3000 ? 2 : 3, bn = ln < 0 ? 4 : ln <= 300 ? 0 : ln <= 1000 ? 1 : ln <= 3000 ? 2 : 3; diag[al[q].g][al[q].k - 1][bt][bn]++; } }
    for (int q = 0; q < na; q++) { int expl = 0, nul = 0; for (int e = 0; e < ne; e++) { const long d = al[q].t - ev[e].t; if (ev[e].kind < 3 && d >= 0 && d <= 100) expl = 1; if (ev[e].kind >= 3 && d >= 0 && d <= 200) nul = 1; } if (!expl) faG[al[q].g][nul]++; }
    double a[10] = {0}, b[10] = {0}; score(ev, ne, al, na, life, 1, a); score(ev, ne, bl, nb, life, 0, b);
    for (int e = 0; e < ne; e++) if (ev[e].kind < 3) { for (int q = 0; q < na; q++) if (al[q].t >= ev[e].t && al[q].t <= ev[e].t + 100 && al[q].g == ev[e].g) { kindHit[ev[e].kind][al[q].k]++; if (nLat < 64) allLat[nLat++] = (int)(al[q].t - ev[e].t); break; } }
    for (int i = 0; i < 10; i++) { A[i] += a[i]; Bz[i] += b[i]; }
    for (int g = 0; g < 4; g++) { tauSum[g] += B4X_TAU[x->g[g].b]; thC[g] += expf(x->g[g].lthC); thN[g] += expf(x->g[g].lthN); for (int k = 0; k < 2; k++) { alK[g][k] += x->g[g].nAl[k]; hitK[g][k] += x->g[g].nHit[k]; p0s[g][k] += x->g[g].p0[k]; } }
    printf("CHGTOY seed %d true %.0f hit %.0f right %.0f/%.0f medlat %.0f null %.0f faNull %.0f faStat %.0f in %.0f thoughts | base hit %.0f faNull %.0f faStat %.0f\n", sd, a[0], a[1], a[2], a[9], a[3], a[4], a[5], a[7], a[6], b[1], b[5], b[7]);
    b4q_free(sq); }
  for (int g = 0; g < 4; g++) printf("CHGGRP %s tau %.1f thC %.2f thN %.2f chance %.2f %.2f alarms change %ld (confirmed %ld) novelty %ld (confirmed %ld) false: near null %ld elsewhere %ld\n", gn[g], tauSum[g] / seeds, thC[g] / seeds, thN[g] / seeds, p0s[g][0] / seeds, p0s[g][1] / seeds, alK[g][0], hitK[g][0], alK[g][1], hitK[g][1], faG[g][1], faG[g][0]);
  if (getenv("CHG_DIAG")) for (int g = 0; g < 4; g++) for (int k = 0; k < 2; k++) { printf("CHGDIAG %s %s false alarms by time since this group's last true event (<=300,<=1000,<=3000,more,none) x last null event:", gn[g], k ? "novelty" : "change"); for (int i = 0; i < 5; i++) { printf(" |"); for (int j = 0; j < 5; j++) printf(" %ld", diag[g][k][i][j]); } printf("\n"); }
  for (int k = 0; k < 3; k++) printf("CHGKIND %s first right-group alarm: change %ld novelty %ld\n", gn[k], kindHit[k][1], kindHit[k][2]);
  for (int i = 1; i < nLat; i++) for (int j = i; j > 0 && allLat[j] < allLat[j - 1]; j--) { int z = allLat[j]; allLat[j] = allLat[j - 1]; allLat[j - 1] = z; }
  const double hit = A[0] ? A[1] / A[0] : 0, right = A[9] ? A[2] / A[9] : 0, lat = nLat ? allLat[nLat / 2] : 999, fan = A[4] ? A[5] / A[4] : 0, fas = A[6] ? 1000 * A[7] / A[6] : 0;
  printf("CHGTOY ALL hit %.3f right %.3f medlat %.0f faNull %.3f/event faStat %.3f/1000 | base hit %.3f faNull %.3f faStat %.3f\n", hit, right, lat, fan, fas, Bz[0] ? Bz[1] / Bz[0] : 0, Bz[4] ? Bz[5] / Bz[4] : 0, Bz[6] ? 1000 * Bz[7] / Bz[6] : 0);
  const int pass = hit >= 0.90 && right >= 0.90 && lat <= 25 && fan <= 0.15 && fas <= 0.5;
  printf("VERDICT chg-toy %s (bars: hit>=0.90 right>=0.90 medlat<=25 faNull<=0.15 faStat<=0.5)\n", pass ? "PASS" : "FAIL"); return 0; }
