// The router's top layer (native/findings/brain_choose.md): a chooser among whole minds within one life, by the life's own reward.
// Lives only; nothing is raised here. Each candidate is a mind file with its own way of living (its settings, a second way, a body
// map, its in-mind module gate held, learned or chosen by b4r_pick, or the thinking channel of brain4_think.h). One mind acts at a
// thought. The life starts with one block of `blk` thoughts for each candidate in the order given, then every block takes the
// candidate whose reward a thought was highest (a running mean, 0.3 a block: b4r_pick's rule for more than two arms), left only for
// one better by the share `marg`, and the others are tried again, one at a time in turn, at blocks 4, 8, 16, ... after that
// (thin=1; every fifth block with thin=0; never with commit=1). A mind that is not acting is not stepped: its state, fast links and
// window stay as they were, and the reward of its last act is given to it at its next thought. The body maps of the minds that are
// not acting go on learning from the acts that were sent (gate 0: brain4_body.h; they learn from movement only), which costs nothing.
// With one candidate this is that mind's plain life: the same numbers as b4_gym_lib's (the modes arm; for a thinking mind the v4 arm
// on the CPU). CPU only, so the same bits on any machine.
// usage: B4C_MINDS=a,b,c MIND_a=file.b4 SET_a=settings [W2_a= BODY_a= ROUTE_a= RFORCE_a= RPICK_a= RPSET_a= RKEY_a= RV2_a= RV2FILE_a=
//        THINK_a= QUIET_a= XI_a=] b4_choose --fams list --n 64 --life 12000 --seed0 S --threads T [--pick "blk=500,marg=0.1,thin=1,commit=0"]
// The chooser across lives (section 5 of the findings; --prior FILE with --pick "sense=200,k=24,pmarg=0.05,z=2,dmax=0"): the life
// starts on the candidate named first (the default) and for `sense` thoughts keeps a picture of what it senses (for each of the gym's
// senses: its mean size, how much it varies, how much it changes from one thought to the next; no name of a family or task is read).
// Then it looks into a memory of earlier lives (FILE: made by --mem, below): the k lives whose pictures were nearest, and what each
// candidate earned a thought in those same worlds. It leaves the default once, for the candidate that earned most there, only when that
// one was ahead of the default by the share pmarg (the mean over the k of the difference over the size) and by z standard errors;
// with dmax over 0 it also stays when the k nearest are further than dmax (nothing alike was lived). Then that mind lives the rest.
// The chooser that goes on remembering (section 7; --pick "sense=200,live=1,ucb=1,rs=2" with --prior FILE, --live-load F, --live-save F):
// every life it lives is added to its memory (the picture of its start, the mind that lived it, what it earned a thought). The lives of
// a block are lived rs to a family at a time, in order, and each chooses from the lives before its round. A choice: the lives "like
// this one" are those of the first memory and of its own nearer than twice the fourth nearest (0.08 at least); among them, each mind's
// lives and mean earnings (a world of the first memory counts once for every mind). A mind never lived in a world like this is lived
// (in turn); else the mind whose mean plus ucb standard errors of it is highest. So a kind of world it knows is given the mind that
// earned most there, and in a new kind it tries each mind and comes to know it. No name of a family or a task is read.
// adj=1 (the default): what a mind earns is read at this life's own picture (a straight line through the lives like it: live_choose);
// adj=0: each mind's plain mean.
// val=1,th=0.7 (section 9): what a life is worth to the chooser is not its reward a thought but how much of the life it had the
// problem in hand: the life's reward in NW stretches, and the share of them that earned at least th of what the best stretches (the
// 90th percentile) of the lives like it earned, whoever lived them. Still its own reward only.
// --mem 1: makes the memory. Every world is lived once by each candidate alone (its plain life, the same numbers as its single arm);
// a line a world:  MEM fam seed R <reward a thought, each candidate> E <efficiency, each> F <the picture under each candidate at each of
// MEMK's thoughts>. The chooser reads R and F only (fam and E are for the tables of the findings).
// Prints b4_gym's GYM lines and GYMSCORE, and for each family  PICK fam share <a share of thoughts each> kept <lives that ended on each> changes <a life>.
#include "brain4.h"
#include "brain4_plan.h"
#include "brain4_modes.h"
#include "brain4_body.h"
#include "brain4_route.h"
#include "brain4_think.h"
#include "brain4_fmem.h"
#include "brain4_rule.h"
#include "gym.h"
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define MAXC 8
#define MAXF 96
typedef struct CandCfg { char name[32]; const char *mind, *set, *way2; B4R R; int rv2, rbody, rkey, hasBody, thon, quiet; float xi; B4YSet bs; B4TSet ths; B4PSet pset; int hasF, fmat; B4FSet fms; } CandCfg; // hasF, fms: FMEM_<name>, a place-act memory (brain4_fmem.h) between this candidate's acts and the world, only while it acts
static CandCfg CF[MAXC]; static int NC; static B4MSet MSET; static const double NOISE = 0.25;
typedef struct Cand { B4M *m; B4 *b; B4T *th; B4Y *y; B4R rt; Rng r; float pend; B4F *fm; } Cand;
typedef struct Pick { int n, blk, thin, commit, t, arm, nblk, keep, turn, cnt[MAXC], changes; float marg; double acc, m[MAXC]; } Pick;
static Pick PICK0 = {0, 500, 1, 0, 0, 0, 0, 0, 0, {0}, 0, 0.1f, 0, {0}};
// The picture of what a life senses at its start, and the memory of earlier lives (the chooser across lives).
static void die(const char *a, const char *b);
#define NFEAT (3 * GYM_NOBS)
#define NMKMAX 8
static int NMK = 3, MEMK[NMKMAX] = {100, 200, 400}; // the thoughts at which the memory keeps a picture, rising (B4C_MEMK="10,25,100" sets them; a memory says its own in its header, and sense must be one of them)
typedef struct Feat { double s1[GYM_NOBS], s2[GYM_NOBS], sa[GYM_NOBS], sd[GYM_NOBS]; float prev[GYM_NOBS]; int n; } Feat;
static void feat_add(Feat *F, const float *o) { for (int c = 0; c < GYM_NOBS; c++) { F->s1[c] += o[c]; F->s2[c] += (double)o[c] * o[c]; F->sa[c] += fabs(o[c]); if (F->n) F->sd[c] += fabs(o[c] - F->prev[c]); F->prev[c] = o[c]; } F->n++; }
static void feat_out(const Feat *F, float *out) { const double n = F->n > 0 ? F->n : 1; for (int c = 0; c < GYM_NOBS; c++) { const double m = F->s1[c] / n, v = F->s2[c] / n - m * m; out[c] = (float)(F->sa[c] / n); out[GYM_NOBS + c] = (float)sqrt(v > 0 ? v : 0); out[2 * GYM_NOBS + c] = (float)(F->sd[c] / (n > 1 ? n - 1 : 1)); } }
#define NW 60 // a life's reward kept as so many stretches (val=1)
static int VAL; static float VTH = 0.7f, *MEMS; // val=1: what a life is worth is the share of its stretches that earned at least th of what the best stretches of lives like it earned (how much of the life it had the problem in hand), not its reward a thought; MEMS: MEMN x MAXC x NW
static int cmpf(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return x < y ? -1 : x > y; }
static float groove(const float *w, float top) { if (top <= 0) return 0; int c = 0; for (int i = 0; i < NW; i++) c += w[i] >= VTH * top; return (float)c / NW; }
static int MEMMODE, SENSE, PK = 24, MEMN; static float PMARG = 0.05f, PZ = 2.f, PDMAX = 0.f, *MEMF, *MEMR, MEMW[NFEAT]; // MEMF: MEMN pictures (under the default, at SENSE thoughts); MEMR: MEMN x NC rewards a thought, in the candidates' order; MEMW: 1 over each number's spread in the memory
static void mem_load(const char *path) { FILE *f = fopen(path, "r"); if (!f) { printf("missing input %s\n", path); exit(66); } int ki = 0, fk = 3; /* which of the memory's pictures is the one at SENSE thoughts, and how many it keeps: read from its header */
  size_t cap = 1 << 22; char *ln = malloc(cap); int col[MAXC], nm = 0, cnt = 0, room = 0; char names[MAXC][32];
  while (fgets(ln, (int)cap, f)) { char *sv, *w = strtok_r(ln, " \n", &sv); if (!w) continue;
    if (!strcmp(w, "MEMHDR")) { nm = 0; strtok_r(NULL, " \n", &sv); /* minds */ for (w = strtok_r(NULL, " \n", &sv); w && strcmp(w, "|") && nm < MAXC; w = strtok_r(NULL, " \n", &sv)) snprintf(names[nm++], 32, "%s", w); { char *k = strtok_r(NULL, " \n", &sv); if (k && !strcmp(k, "K")) { ki = -1; fk = 0; for (k = strtok_r(NULL, " \n", &sv); k && strcmp(k, "|"); k = strtok_r(NULL, " \n", &sv)) { if (atoi(k) == SENSE) ki = fk; fk++; } if (ki < 0) die("sense is not one of this memory's thoughts:", path); } } for (int q = 0; q < NC; q++) { col[q] = -1; for (int z = 0; z < nm; z++) if (!strcmp(names[z], CF[q].name)) col[q] = z; if (col[q] < 0) die("the memory has no lives of", CF[q].name); } continue; }
    if (strcmp(w, "MEM") || !nm) continue; if (cnt == room) { room = room ? room * 2 : 1024; MEMF = realloc(MEMF, sizeof(float) * (size_t)room * NFEAT); MEMR = realloc(MEMR, sizeof(float) * (size_t)room * MAXC); MEMS = realloc(MEMS, sizeof(float) * (size_t)room * MAXC * NW); }
    strtok_r(NULL, " \n", &sv); strtok_r(NULL, " \n", &sv); strtok_r(NULL, " \n", &sv); /* the family's name and the seed are not kept; "R" */ float r[MAXC]; for (int z = 0; z < nm; z++) r[z] = (float)atof(strtok_r(NULL, " \n", &sv)); for (int z = 0; z <= nm; z++) strtok_r(NULL, " \n", &sv); /* "E" and the efficiencies: not kept */ strtok_r(NULL, " \n", &sv); /* "F" */
    for (int z = 0; z < nm; z++) for (int q = 0; q < fk; q++) for (int c = 0; c < NFEAT; c++) { w = strtok_r(NULL, " \n", &sv); if (!w) die("a short line in the memory", path); if (z == col[0] && q == ki) MEMF[(size_t)cnt * NFEAT + c] = (float)atof(w); }
    for (int q = 0; q < NC; q++) MEMR[(size_t)cnt * MAXC + q] = r[col[q]];
    w = strtok_r(NULL, " \n", &sv); if (w && !strcmp(w, "W")) { for (int z = 0; z < nm; z++) { int to = -1; for (int q = 0; q < NC; q++) if (col[q] == z) to = q; for (int c = 0; c < NW; c++) { w = strtok_r(NULL, " \n", &sv); if (!w) die("a short line in the memory", path); if (to >= 0) MEMS[((size_t)cnt * MAXC + to) * NW + c] = (float)atof(w); } } } else if (VAL) die("val=1 needs a memory with the lives' stretches (made by this build):", path);
    cnt++; }
  fclose(f); free(ln); MEMN = cnt; if (MEMN < PK) die("the memory holds fewer lives than k:", path);
  for (int c = 0; c < NFEAT; c++) { double m = 0, v = 0; for (int i = 0; i < MEMN; i++) m += MEMF[(size_t)i * NFEAT + c]; m /= MEMN; for (int i = 0; i < MEMN; i++) { const double d = MEMF[(size_t)i * NFEAT + c] - m; v += d * d; } const double sd = sqrt(v / MEMN); MEMW[c] = (float)(1. / (sd > 0.05 ? sd : 0.05)); } }
// The chooser that watches as long as it needs (section 16; --pick "seq=1,k=32,zk=2,cut=1.5,tmin=20" with --prior FILE, a memory that
// keeps a picture at several thoughts, B4C_MEMK). The life starts on the default. At each of the memory's thoughts it takes the
// picture so far and the k remembered worlds nearest to it at that same thought. (a) How alike: the mean distance to those k, over the
// mean of what those k worlds have to their own k nearest (1: as near as remembered worlds are to each other). (b) Among those k, the
// mind that earned most and the one after it: the mean of the difference over the size, and its standard error. If it is alike
// (at most cut) and the first is ahead of the second by zk standard errors, the first lives the rest of the life (it may be the
// default) and the watching ends. If it is not alike and tmin thoughts have passed, the watching ends and the default stays: a kind
// of world it has not lived. Else it watches on to the next of the memory's thoughts; after the last, the default stays.
// Section 17 (all off by default): cut2=C2, a hand-over away from the default needs the likeness ratio at most C2; two=1, the same
// mind must be clear at two checks running; vsdef=1, a mind other than the default must be clear of the default itself, not of the second;
// tr=S,trz=Z, a trial: after a hand-over away from the default, S stretches (LIFE/60 thoughts each) on that mind, and back to the
// default for the rest of the life if it earned less a stretch than the remembered default did there less Z of their spread.
// Section 18 (rw=1,rwn=N,rwz=Z,rwcut=C; off by default): the watching goes on after the hand-over. The life is cut into windows as long
// as the memory's last thought (160). At the end of every window that one mind acted through, the picture of that window is compared
// with what remembered worlds looked like under that same mind in their first such window: the k nearest (ties as above); if they are
// alike (the ratio at most rwcut) and another mind earned more there than the acting one by rwz standard errors, that mind is
// proposed. The same mind proposed at rwn windows running takes the life over (its state as it was when it last acted, or new);
// anything else (not alike, not clear, the acting mind the best there) ends the run of proposals. rwb=1: every hand-over made this
// way doubles the windows the next one needs (N, 2N, 4N, ... to 32N), so a life cannot go to and fro for long. So a world that shows what it is
// only later (walls met after the first thoughts), or changes, is handed over again; a hand-over needs the same answer N times.
// Section 19 (ps=S,pq=Q,pd=D,pf=F,pg=G; off by default: ps=0, pd=0): the check of the hand-over's premise. A mind is given a life because
// remembered worlds alike in their first thoughts say it earns most there; the same worlds say what it earns. (a) ps, pq: after S
// stretches (LIFE/60 thoughts each) the life's reward a stretch is set against what the acting mind earned over its first S stretches in
// each of those alike worlds: below the share Q of the least of them (or, pqq, of that quantile of them; Q 0.5: half of what the worst alike world gave it), the world is
// not the kind it looked like, and the mind G (the plain mind, the one with no added module) lives the rest. (b) pd, pf, pz: later, at
// every stretch's end, the acting mind's last pc windows of D stretches against its windows of D stretches before them (up to 8, at least pn), in what it
// earned (rewards above 0): each below the share F of the least of them, and the last more than pz of their spread below their mean: the world has changed under it, and G takes over. Neither acts while G itself is acting, and each acts once a life. Its own reward only.
static int PS, PD, PG = 2, PN = 4, PC = 2; static float PQ = 0.5f, PF = 0.25f, PDZ = 4.f, PQQ = 0.f, *PWS; // PWS: SQN x MAXC x PSMAX, each mind's reward in its first stretches of each remembered world
#define PSMAX 20
static int RW, RWN = 2, RWB; static float RWZ = 1.f, RWCUT = 5.f, *RWF, *RWD; // RWF: SQN x MAXC pictures at the memory's last thought, under each mind; RWD: each one's mean distance to its k nearest under that mind
static int SEQ, SQN, SQK, SQT[NMKMAX], STMIN = 20, STWO, SVDEF, STR; static float SZK = 2.f, SCUT = 1.5f, SCUT2 = -1.f, STRZ = 1.f, *SQS, *SQF, *SQR, *SQD, SQW[NMKMAX][NFEAT];
static float sq_dist(int c, const float *x, const float *g) { float d = 0; for (int f = 0; f < NFEAT; f++) { const float e = (x[f] - g[f]) * SQW[c][f]; d += e * e; } return sqrtf(d / NFEAT); }
static void sq_near(int c, const float *x, int skip, int *ix, float *dd, int k) { int n = 0; for (int i = 0; i < SQN; i++) { if (i == skip) continue; const float d = sq_dist(c, x, SQF + ((size_t)i * SQK + c) * NFEAT); if (n < k || d < dd[n - 1]) { int j = n < k ? n++ : k - 1; while (j > 0 && dd[j - 1] > d) { dd[j] = dd[j - 1]; ix[j] = ix[j - 1]; j--; } dd[j] = d; ix[j] = i; } } }
static void die(const char *a, const char *b);
static void rw_near(int u, const float *x, int skip, int *ix, float *dd, int k) { const int c = SQK - 1; int n = 0; for (int i = 0; i < SQN; i++) { if (i == skip) continue; const float d = sq_dist(c, x, RWF + ((size_t)i * MAXC + u) * NFEAT); if (n < k || d < dd[n - 1]) { int j = n < k ? n++ : k - 1; while (j > 0 && dd[j - 1] > d) { dd[j] = dd[j - 1]; ix[j] = ix[j - 1]; j--; } dd[j] = d; ix[j] = i; } } }
static void seq_load(const char *path, int k) { FILE *f = fopen(path, "r"); if (!f) { printf("missing input %s\n", path); exit(66); }
  size_t cap = 1 << 22; char *ln = malloc(cap); int col[MAXC], nm = 0, cnt = 0, room = 0; char names[MAXC][32];
  while (fgets(ln, (int)cap, f)) { char *sv, *w = strtok_r(ln, " \n", &sv); if (!w) continue;
    if (!strcmp(w, "MEMHDR")) { nm = 0; strtok_r(NULL, " \n", &sv); for (w = strtok_r(NULL, " \n", &sv); w && strcmp(w, "|") && nm < MAXC; w = strtok_r(NULL, " \n", &sv)) snprintf(names[nm++], 32, "%s", w);
      for (int q = 0; q < NC; q++) { col[q] = -1; for (int z = 0; z < nm; z++) if (!strcmp(names[z], CF[q].name)) col[q] = z; if (col[q] < 0) die("the memory has no lives of", CF[q].name); }
      w = strtok_r(NULL, " \n", &sv); SQK = 0; if (w && !strcmp(w, "K")) for (w = strtok_r(NULL, " \n", &sv); w && strcmp(w, "|") && SQK < NMKMAX; w = strtok_r(NULL, " \n", &sv)) SQT[SQK++] = atoi(w); if (SQK < 1) die("the memory names no thoughts:", path); continue; }
    if (strcmp(w, "MEM") || !nm) continue; if (cnt == room) { room = room ? room * 2 : 1024; SQF = realloc(SQF, sizeof(float) * (size_t)room * SQK * NFEAT); SQR = realloc(SQR, sizeof(float) * (size_t)room * MAXC); SQS = realloc(SQS, sizeof(float) * (size_t)room * NW); RWF = realloc(RWF, sizeof(float) * (size_t)room * MAXC * NFEAT); PWS = realloc(PWS, sizeof(float) * (size_t)room * MAXC * PSMAX); }
    strtok_r(NULL, " \n", &sv); strtok_r(NULL, " \n", &sv); strtok_r(NULL, " \n", &sv); float r[MAXC]; for (int z = 0; z < nm; z++) r[z] = (float)atof(strtok_r(NULL, " \n", &sv)); for (int z = 0; z <= nm; z++) strtok_r(NULL, " \n", &sv); strtok_r(NULL, " \n", &sv);
    for (int z = 0; z < nm; z++) for (int q = 0; q < SQK; q++) for (int c = 0; c < NFEAT; c++) { w = strtok_r(NULL, " \n", &sv); if (!w) die("a short line in the memory", path); if (z == col[0]) SQF[((size_t)cnt * SQK + q) * NFEAT + c] = (float)atof(w); if (q == SQK - 1) for (int u = 0; u < NC; u++) if (col[u] == z) RWF[((size_t)cnt * MAXC + u) * NFEAT + c] = (float)atof(w); }
    w = strtok_r(NULL, " \n", &sv); if (w && !strcmp(w, "W")) { for (int z = 0; z < nm; z++) for (int c = 0; c < NW; c++) { w = strtok_r(NULL, " \n", &sv); if (!w) die("a short line in the memory", path); if (z == col[0]) SQS[(size_t)cnt * NW + c] = (float)atof(w); if (c < PSMAX) for (int u = 0; u < NC; u++) if (col[u] == z) PWS[((size_t)cnt * MAXC + u) * PSMAX + c] = (float)atof(w); } } else if (STR || PS) die("tr and ps need a memory with the lives' stretches:", path); /* the default's reward in each stretch of its life (the trial) */
    for (int q = 0; q < NC; q++) SQR[(size_t)cnt * MAXC + q] = r[col[q]]; cnt++; }
  fclose(f); free(ln); SQN = cnt; if (SQN <= k) die("the memory holds too few lives:", path); SQD = malloc(sizeof(float) * (size_t)SQN * SQK);
  for (int c = 0; c < SQK; c++) { for (int j = 0; j < NFEAT; j++) { double m = 0, v = 0; for (int i = 0; i < SQN; i++) m += SQF[((size_t)i * SQK + c) * NFEAT + j]; m /= SQN; for (int i = 0; i < SQN; i++) { const double e = SQF[((size_t)i * SQK + c) * NFEAT + j] - m; v += e * e; } const double sd = sqrt(v / SQN); SQW[c][j] = (float)(1. / (sd > 0.05 ? sd : 0.05)); }
    for (int i = 0; i < SQN; i++) { int ix[256]; float dd[256]; sq_near(c, SQF + ((size_t)i * SQK + c) * NFEAT, i, ix, dd, k); float m = 0; for (int j = 0; j < k; j++) m += dd[j]; SQD[(size_t)i * SQK + c] = m / k; } }
  if (RW) { RWD = malloc(sizeof(float) * (size_t)SQN * MAXC); for (int u = 0; u < NC; u++) for (int i = 0; i < SQN; i++) { int ix[256]; float dd[256]; rw_near(u, RWF + ((size_t)i * MAXC + u) * NFEAT, i, ix, dd, k); float m = 0; for (int j = 0; j < k; j++) m += dd[j]; RWD[(size_t)i * MAXC + u] = m / k; } } }
// The watching after the hand-over: -1 for nothing clear, else the mind the remembered worlds alike under the acting mind `cur` say (cur itself: it is the best there).
static int rw_step(int cur, const float *x, int k, float *alike) { const int c = SQK - 1; int ix[256]; float dd[256]; rw_near(cur, x, -1, ix, dd, k); const float th = dd[k - 1] * (1.f + 1e-5f) + 1e-7f;
  int *S = malloc(sizeof(int) * (size_t)SQN), n = 0; double m = 0, own = 0; for (int j = 0; j < k; j++) m += dd[j]; m /= k;
  for (int i = 0; i < SQN; i++) if (sq_dist(c, x, RWF + ((size_t)i * MAXC + cur) * NFEAT) <= th) { S[n++] = i; own += RWD[(size_t)i * MAXC + cur]; } if (n < 1) { S[n++] = ix[0]; own = RWD[(size_t)ix[0] * MAXC + cur]; } own /= n;
  const float ratio = (float)(m / (own > 1e-9 ? own : 1e-9)); *alike = ratio; if (ratio > RWCUT) { free(S); return -1; }
  double mu[MAXC] = {0}; for (int q = 0; q < NC; q++) for (int j = 0; j < n; j++) mu[q] += SQR[(size_t)S[j] * MAXC + q]; int b1 = 0; for (int q = 1; q < NC; q++) if (mu[q] > mu[b1]) b1 = q; if (b1 == cur || mu[b1] <= mu[cur]) { free(S); return cur; }
  double s1 = 0, s2 = 0; for (int j = 0; j < n; j++) { const float *r = SQR + (size_t)S[j] * MAXC; const double d = (r[b1] - r[cur]) / (0.5 * (fabs(r[b1]) + fabs(r[cur])) + 0.01); s1 += d; s2 += d * d; } free(S); const double mm = s1 / n, v = s2 / n - mm * mm, se = sqrt((v > 0 ? v : 0) / (n > 1 ? n - 1 : 1));
  return mm > 0 && mm > RWZ * se ? b1 : -1; }
// At the c-th of the memory's thoughts: -1 to watch on, else the mind for the rest of the life. *alike: how alike (the ratio); *un: 1 if it ended as a kind not lived.
// The k nearest with every remembered world as near as the k-th (ties: many worlds can give the same picture in the first thoughts,
// and which of them were first in the file must not decide), so the rule does not depend on the memory's order.
static int cmpf2(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return x < y ? -1 : x > y; }
static int seq_step(int c, const float *x, int k, float *alike, int *un, float *tref, float *pth) { int ix[256]; float dd[256]; sq_near(c, x, -1, ix, dd, k); const float th = dd[k - 1] * (1.f + 1e-5f) + 1e-7f;
  int *S = malloc(sizeof(int) * (size_t)SQN), n = 0; double m = 0, own = 0; for (int j = 0; j < k; j++) m += dd[j]; m /= k;
  for (int i = 0; i < SQN; i++) if (sq_dist(c, x, SQF + ((size_t)i * SQK + c) * NFEAT) <= th) { S[n++] = i; own += SQD[(size_t)i * SQK + c]; } if (n < 1) { S[n++] = ix[0]; own = SQD[(size_t)ix[0] * SQK + c]; } own /= n;
  const float ratio = (float)(m / (own > 1e-9 ? own : 1e-9)); *alike = ratio; *un = 0;
  if (ratio > SCUT) { free(S); if (SQT[c] >= STMIN || c == SQK - 1) { *un = 1; return 0; } return -1; }
  if (PS && pth) { float *v = malloc(sizeof(float) * (size_t)n); for (int q = 0; q < NC; q++) { for (int j = 0; j < n; j++) { double e = 0; for (int z = 0; z < PS; z++) e += PWS[((size_t)S[j] * MAXC + q) * PSMAX + z]; v[j] = (float)(e / PS); } qsort(v, (size_t)n, sizeof(float), cmpf2); const float qv = v[(int)(PQQ * (n - 1))]; pth[q] = qv > 0 ? PQ * qv : -1e30f; for (int z = 0; z < 4; z++) pth[MAXC + 4 * q + z] = v[(int)((z == 0 ? 0 : z == 1 ? 0.1 : z == 2 ? 0.25 : 0.5) * (n - 1))]; } free(v); } /* the premise: what each mind earned a stretch over its first PS stretches in these alike worlds; the least of them times PQ */
  double mu[MAXC] = {0}; for (int q = 0; q < NC; q++) for (int j = 0; j < n; j++) mu[q] += SQR[(size_t)S[j] * MAXC + q]; int b1 = 0; for (int q = 1; q < NC; q++) if (mu[q] > mu[b1]) b1 = q; int b2 = -1; for (int q = 0; q < NC; q++) if (q != b1 && (b2 < 0 || mu[q] > mu[b2])) b2 = q; if (b2 < 0) { free(S); return 0; } if (SVDEF && b1 != 0) b2 = 0; if (STR) { double a = 0, b = 0; for (int j = 0; j < n; j++) { double e = 0; for (int z = 0; z < STR; z++) e += SQS[(size_t)S[j] * NW + z]; e /= STR; a += e; b += e * e; } a /= n; tref[0] = (float)a; tref[1] = (float)sqrt(fmax(b / n - a * a, 0)); } /* the trial: what the remembered default earned a stretch in its first STR stretches there, and its spread */ /* vsdef: leaving the default needs a margin over the default itself */
  double s1 = 0, s2 = 0; for (int j = 0; j < n; j++) { const float *r = SQR + (size_t)S[j] * MAXC; const double d = (r[b1] - r[b2]) / (0.5 * (fabs(r[b1]) + fabs(r[b2])) + 0.01); s1 += d; s2 += d * d; } free(S); const double mm = s1 / n, v = s2 / n - mm * mm, se = sqrt((v > 0 ? v : 0) / (n > 1 ? n - 1 : 1));
  if (mm > 0 && mm > SZK * se) return b1; return -1; }
// The memory of its own lives (live=1), and the choice from both memories.
static int LIVE, LRS = 2, OMN, OMCAP, *OMM; static float LUCB = 1.f, *OMX, *OMR, *OMS;
static void om_add(const float *x, int mind, float r, const float *ws) { if (OMN == OMCAP) { OMCAP = OMCAP ? OMCAP * 2 : 4096; OMX = realloc(OMX, sizeof(float) * (size_t)OMCAP * NFEAT); OMM = realloc(OMM, sizeof(int) * (size_t)OMCAP); OMR = realloc(OMR, sizeof(float) * (size_t)OMCAP); OMS = realloc(OMS, sizeof(float) * (size_t)OMCAP * NW); if (!OMX || !OMM || !OMR || !OMS) abort(); } memcpy(OMX + (size_t)OMN * NFEAT, x, sizeof(float) * NFEAT); OMM[OMN] = mind; OMR[OMN] = r; memcpy(OMS + (size_t)OMN * NW, ws, sizeof(float) * NW); OMN++; }
static float pic_dist(const float *x, const float *g) { float d = 0; for (int c = 0; c < NFEAT; c++) { const float e = (x[c] - g[c]) * MEMW[c]; d += e * e; } return sqrtf(d / NFEAT); }
// Solves A t = b for a symmetric positive A (n x n, row-major; A is overwritten by its Cholesky factor). 0 if A is not positive.
static int chol_solve(double *A, int n, const double *b, double *t) { for (int i = 0; i < n; i++) for (int j = 0; j <= i; j++) { double v = A[i * n + j]; for (int k = 0; k < j; k++) v -= A[i * n + k] * A[j * n + k]; if (i == j) { if (v <= 1e-300) return 0; A[i * n + i] = sqrt(v); } else A[i * n + j] = v / A[j * n + j]; }
  for (int i = 0; i < n; i++) { double v = b[i]; for (int k = 0; k < i; k++) v -= A[i * n + k] * t[k]; t[i] = v / A[i * n + i]; } for (int i = n - 1; i >= 0; i--) { double v = t[i]; for (int k = i + 1; k < n; k++) v -= A[k * n + i] * t[k]; t[i] = v / A[i * n + i]; } return 1; }
static void chol_again(const double *L, int n, const double *b, double *t) { for (int i = 0; i < n; i++) { double v = b[i]; for (int k = 0; k < i; k++) v -= L[i * n + k] * t[k]; t[i] = v / L[i * n + i]; } for (int i = n - 1; i >= 0; i--) { double v = t[i]; for (int k = i + 1; k < n; k++) v -= L[k * n + i] * t[k]; t[i] = v / L[i * n + i]; } }
// The lives like this one: what each mind earns in a world with this very picture (LADJ: the earnings of those lives as a straight
// line of their pictures, the same slope for every mind, each mind its own level here; without it, or with too few lives, each mind's
// mean), and how sure that is. A mind with no life among them is lived, in turn; else the mind whose level plus ucb standard errors is highest.
// test=Z,try=M,every=E (section 14): the default first and left only on evidence. Each mind is lived until it has M lives like this one (in turn); then the default lives the life unless another mind's level is Z standard errors above the default's (the highest such); every E-th life goes to the mind nearest above or below the chosen one if it is within 2 standard errors of it (so a mind clearly worse is not lived again). test=0: the highest level plus ucb standard errors (sections 7 to 12).
static int LADJ = 1, LNK = 0, LFZ = 0, LTRY = 1, LEVERY = 0; static float LTEST = 0; static float LRHO = 0.12f; // nk=64,rho=0.12 (section 9): the lives like this one are those within rho, and out to the nk-th nearest but no further than three times the eighth nearest; nk=0: within twice the fourth nearest, 0.08 at least (sections 7, 8). The first grows with what it has lived; the second stays some tens of lives however many it has lived.
static int live_choose(const float *x, int turn, float *dist) { const int n0 = MEMN, n = MEMN + OMN; float *d = malloc(sizeof(float) * (size_t)(n > 0 ? n : 1)); enum { NLOW = 256 }; float low[NLOW]; const int nl = LNK > NLOW ? NLOW : LNK < 8 ? 8 : LNK; for (int j = 0; j < nl; j++) low[j] = 1e9f;
  for (int i = 0; i < n; i++) { const float v = d[i] = pic_dist(x, i < n0 ? MEMF + (size_t)i * NFEAT : OMX + (size_t)(i - n0) * NFEAT); if (v < low[nl - 1]) { int j = nl - 1; while (j > 0 && low[j - 1] > v) { low[j] = low[j - 1]; j--; } low[j] = v; } }
  float rad = n >= 4 ? (2 * low[3] > 0.08f ? 2 * low[3] : 0.08f) : 0.08f; if (LNK > 0) { float r = low[nl - 1] < 3 * low[7] ? low[nl - 1] : 3 * low[7]; if (r > 1e8f) r = LRHO; rad = r > LRHO ? r : LRHO; } const float radF = LFZ && LNK > 0 ? (n >= 4 ? (2 * low[3] > 0.08f ? 2 * low[3] : 0.08f) : 0.08f) : rad; /* fz=1: a world of the first memory counts only if it is as near as the nearest lives are (twice the fourth nearest, 0.08 at least), so that a remembered kind that merely resembles this one does not outvote its own lives */ *dist = n >= 4 ? low[3] : 0; float top = 0;
  if (VAL) { int m = 0; for (int i = 0; i < n; i++) if (d[i] <= (i < n0 ? radF : rad)) m += i < n0 ? NC : 1; float *all = malloc(sizeof(float) * (size_t)(m > 0 ? m : 1) * NW); m = 0; for (int i = 0; i < n; i++) if (d[i] <= (i < n0 ? radF : rad)) { if (i < n0) { memcpy(all + m, MEMS + (size_t)i * MAXC * NW, sizeof(float) * NC * NW); m += NC * NW; } else { memcpy(all + m, OMS + (size_t)(i - n0) * NW, sizeof(float) * NW); m += NW; } } if (m) { qsort(all, (size_t)m, sizeof(float), cmpf); top = all[(int)(0.9 * (m - 1))]; } free(all); }
#define VFRO(i, q) (VAL ? (double)groove(MEMS + ((size_t)(i) * MAXC + (q)) * NW, top) : (double)MEMR[(size_t)(i) * MAXC + (q)])
#define VOWN(j) (VAL ? (double)groove(OMS + (size_t)(j) * NW, top) : (double)OMR[j])
  double cnt[MAXC] = {0}, sm[MAXC] = {0}, sq[MAXC] = {0}, all = 0, alln = 0, zs[NFEAT] = {0}, zq[NFEAT] = {0}; int ne = 0;
  for (int i = 0; i < n; i++) if (d[i] <= (i < n0 ? radF : rad)) { const float *g = i < n0 ? MEMF + (size_t)i * NFEAT : OMX + (size_t)(i - n0) * NFEAT; for (int c = 0; c < NFEAT; c++) { const double z = (g[c] - x[c]) * MEMW[c]; zs[c] += z; zq[c] += z * z; } ne++;
      if (i < n0) { for (int q = 0; q < NC; q++) { const double r = VFRO(i, q); cnt[q] += 1; sm[q] += r; sq[q] += r * r; all += fabs(r); alln += 1; } } else { const int q = OMM[i - n0]; const double r = VOWN(i - n0); cnt[q] += 1; sm[q] += r; sq[q] += r * r; all += fabs(r); alln += 1; } }
  int un[MAXC], nu = 0; for (int q = 0; q < NC; q++) if (cnt[q] < (LTEST > 0 ? LTRY : 1)) un[nu++] = q; if (nu) { free(d); return un[turn % nu]; } // a mind never lived in a world like this: lived, in turn
  double lev[MAXC], se[MAXC]; { double ss = 0, dof = 0; for (int q = 0; q < NC; q++) if (cnt[q] >= 2) { ss += sq[q] - sm[q] * sm[q] / cnt[q]; dof += cnt[q] - 1; } const double sd = dof >= 4 ? sqrt((ss > 0 ? ss : 0) / dof) : 0.1 * (alln ? all / alln : 0) + 1e-3; for (int q = 0; q < NC; q++) { lev[q] = sm[q] / cnt[q]; se[q] = sd / sqrt(cnt[q]); } }
  int act[NFEAT], na = 0; if (LADJ) for (int c = 0; c < NFEAT; c++) { const double m = zs[c] / ne, v = zq[c] / ne - m * m; if (v > 1e-6) act[na++] = c; }
  const int P = NC + na; if (na > 0 && alln >= 3 * P) { double *A = calloc((size_t)P * P, sizeof(double)), *A0 = NULL, b[MAXC + NFEAT] = {0}, t[MAXC + NFEAT], e[MAXC + NFEAT], y[MAXC + NFEAT], rr = 0, tr = 0; if (!A) abort();
    for (int i = 0; i < n; i++) if (d[i] <= (i < n0 ? radF : rad)) { const float *g = i < n0 ? MEMF + (size_t)i * NFEAT : OMX + (size_t)(i - n0) * NFEAT; double z[NFEAT]; for (int j = 0; j < na; j++) z[j] = (g[act[j]] - x[act[j]]) * MEMW[act[j]];
        const int q0 = i < n0 ? 0 : OMM[i - n0], q1 = i < n0 ? NC : q0 + 1; double rsum = 0; for (int q = q0; q < q1; q++) { const double r = i < n0 ? VFRO(i, q) : VOWN(i - n0); A[q * P + q] += 1; b[q] += r; rr += r * r; rsum += r; for (int j = 0; j < na; j++) A[(NC + j) * P + q] += z[j]; }
        const double w = q1 - q0; for (int j = 0; j < na; j++) { b[NC + j] += z[j] * rsum; for (int k = 0; k <= j; k++) A[(NC + j) * P + NC + k] += w * z[j] * z[k]; } }
    for (int j = 0; j < na; j++) tr += A[(NC + j) * P + NC + j]; const double lam = 1e-3 * tr / na + 1e-12; for (int j = 0; j < na; j++) A[(NC + j) * P + NC + j] += lam; for (int i = 0; i < P; i++) for (int j = i + 1; j < P; j++) A[i * P + j] = A[j * P + i];
    (void)A0; if (chol_solve(A, P, b, t)) { double fit = 0; for (int i = 0; i < P; i++) fit += t[i] * b[i]; const double dof = alln - P, s2 = (rr - fit > 0 ? rr - fit : 0) / (dof > 1 ? dof : 1); for (int q = 0; q < NC; q++) { memset(e, 0, sizeof(double) * (size_t)P); e[q] = 1; chol_again(A, P, e, y); lev[q] = t[q]; se[q] = sqrt(s2 * (y[q] > 0 ? y[q] : 0)); } }
    free(A); }
  free(d);
  if (LTEST > 0) { int ch = 0; double bz = LTEST; for (int q = 1; q < NC; q++) { const double z = (lev[q] - lev[0]) / (sqrt(se[q] * se[q] + se[0] * se[0]) + 1e-30); if (z >= bz) { bz = z; ch = q; } }
    if (LEVERY > 0 && turn % LEVERY == 0) { int c = -1; double cz = -2; for (int q = 0; q < NC; q++) if (q != ch) { const double z = (lev[q] - lev[ch]) / (sqrt(se[q] * se[q] + se[ch] * se[ch]) + 1e-30); if (z > cz) { cz = z; c = q; } } if (c >= 0) ch = c; }
    return ch; }
  int best = 0; double bs = -1e30; for (int q = 0; q < NC; q++) { const double u = lev[q] + LUCB * se[q]; if (u > bs) { bs = u; best = q; } } return best; }
// The candidate for the rest of the life, from the picture of its first thoughts (0: the default stays). *dist: how far the k nearest were.
static int mem_choose(const float *x, float *dist) { int ix[256]; float dd[256]; const int k = PK > 256 ? 256 : PK; int n = 0;
  for (int i = 0; i < MEMN; i++) { float d = 0; const float *g = MEMF + (size_t)i * NFEAT; for (int c = 0; c < NFEAT; c++) { const float e = (x[c] - g[c]) * MEMW[c]; d += e * e; } d /= NFEAT;
    if (n < k || d < dd[n - 1]) { int j = n < k ? n++ : k - 1; while (j > 0 && dd[j - 1] > d) { dd[j] = dd[j - 1]; ix[j] = ix[j - 1]; j--; } dd[j] = d; ix[j] = i; } }
  float md = 0; for (int j = 0; j < n; j++) md += sqrtf(dd[j]); md /= (float)n; *dist = md; if (PDMAX > 0 && md > PDMAX) return 0;
  float top = 0; if (VAL) { float *all = malloc(sizeof(float) * (size_t)n * NC * NW); int m = 0; for (int j = 0; j < n; j++) for (int q = 0; q < NC; q++) { memcpy(all + m, MEMS + ((size_t)ix[j] * MAXC + q) * NW, sizeof(float) * NW); m += NW; } qsort(all, (size_t)m, sizeof(float), cmpf); top = all[(int)(0.9 * (m - 1))]; free(all); }
  int best = 0; double bestM = 0; for (int q = 1; q < NC; q++) { double s = 0, s2 = 0; for (int j = 0; j < n; j++) { const float *r = MEMR + (size_t)ix[j] * MAXC; const double d = VAL ? groove(MEMS + ((size_t)ix[j] * MAXC + q) * NW, top) - groove(MEMS + ((size_t)ix[j] * MAXC) * NW, top) : (r[q] - r[0]) / (0.5 * (fabs(r[q]) + fabs(r[0])) + 0.01); s += d; s2 += d * d; }
    const double m = s / n, v = s2 / n - m * m, se = sqrt((v > 0 ? v : 0) / (n > 1 ? n - 1 : 1)); if (m > PMARG && m > PZ * se && m > bestM) { best = q; bestM = m; } }
  return best; }
static const char *env2(const char *pre, const char *name) { char k[96]; snprintf(k, sizeof k, "%s_%s", pre, name); const char *v = getenv(k); return v && *v ? v : NULL; }
static void die(const char *a, const char *b) { fprintf(stderr, "b4_choose: %s %s\n", a, b ? b : ""); exit(2); }
static void cfg_read(CandCfg *c) { const char *n = c->name;
  c->mind = env2("MIND", n); if (!c->mind) die("no MIND_ for", n); { FILE *f = fopen(c->mind, "rb"); if (!f) { printf("missing input %s\n", c->mind); exit(66); } fclose(f); }
  c->set = env2("SET", n); if (!c->set) c->set = ""; c->way2 = env2("W2", n); c->rbody = -1; c->xi = 1.f;
  { const char *fe = env2("FMEM", n); if (fe && !(*fe == '0' && !fe[1])) { c->fms = b4f_set_default(); c->fms.skip = 1u << GO_RP | 1u << GO_RN; if (!(*fe == '1' && !fe[1]) && !b4f_set_parse(&c->fms, fe)) die("a setting in FMEM_ is not known for", n); c->hasF = 1; const char *at = env2("FMAT", n); c->fmat = at && !strcmp(at, "tell"); /* FMAT_<name>=tell: the body map learns from the act sent (b4y_sent) */ } }
  const char *th = env2("THINK", n);
  if (th) { c->ths = b4t_set_default(); if (!(*th == '1' && !th[1]) && !b4t_set_parse(&c->ths, th)) die("a setting in THINK_ is not known for", n); if (c->ths.K != 0) die("a thinking mind with pauses (K over 0) is not wired here:", n);
    c->thon = 1; const char *q = env2("QUIET", n); c->quiet = q ? atoi(q) : 0; q = env2("XI", n); if (q) c->xi = (float)atof(q); b4r_parse(&c->R, NULL); return; }
  const char *ro = env2("ROUTE", n), *rf = env2("RFORCE", n), *rp = env2("RPICK", n), *ps = env2("RPSET", n), *v2 = env2("RV2", n), *vf = env2("RV2FILE", n), *ke = env2("RKEY", n), *bo = env2("BODY", n);
  if (!b4r_parse(&c->R, ro) || (rf && !b4r_read(&c->R, rf, 1)) || (rp && !b4r_pick(&c->R, rp))) die("ROUTE_, RFORCE_ or RPICK_ is not read for", n);
  c->rbody = b4r_find(&c->R, "body"); c->rkey = ke && *ke == '1'; if (c->R.n != (c->rbody >= 0)) die("a routed module is not wired (wired: body) for", n);
  if (v2 && c->rbody >= 0) { int hold = 100; float lr = 0.05f; sscanf(v2, "%d,%f", &hold, &lr); c->rv2 = 1; b4r_learn(&c->R, hold < 1 ? 1 : hold, lr, 3, 1u); if (!vf) die("RV2_ without RV2FILE_ for", n); { FILE *f = fopen(vf, "r"); if (!f) { printf("missing input %s\n", vf); exit(66); } fclose(f); } if (!b4r_gates_load(&c->R, vf)) die("the gate file does not hold these gates:", vf); }
  if (ps) { float mg = 0; int thn = 0; sscanf(ps, "%f,%d", &mg, &thn); b4r_pick_set(&c->R, mg, thn); }
  if (bo && !(*bo == '0' && !bo[1])) { c->bs = b4y_set_default(); if (!(*bo == '1' && !bo[1]) && !b4y_set_parse(&c->bs, bo)) die("a setting in BODY_ is not known for", n); c->hasBody = 1; }
  c->pset = b4p_set_for(GYM_NOBS, GYM_NACT + c->R.n); b4p_set_parse(&c->pset, "rh=1,K=8,depth=2,tK=4,tW=1"); }
// As b4_gym.c's body_gate, with the candidate's own router.
static float body_gate(const CandCfg *cf, B4R *rt, B4Y *y, const float *out, int no) { int ix[GYM_NACT]; const int k = b4y_moved(y, ix, GYM_NACT); if (cf->rkey || cf->rv2) b4r_active(rt, cf->rbody, k > 0); if (!cf->rv2) return b4r_gate(rt, cf->rbody, out, GYM_NACT); float ev = 0; for (int q = 0; q < k; q++) ev += b4y_explained(y, ix[q]); const float x[3] = {1.f, k ? ev / (float)k : 0.f, out[GYM_NACT]}; return b4r_gate2(rt, cf->rbody, x, out[no + 1] /* B4O_DELTA */); }
static void cand_make(Cand *c, const CandCfg *cf, uint32_t seed) { memset(c, 0, sizeof *c);
  B4 *b = b4_load_path(cf->mind); if (!b) die("not a mind this build can load:", cf->mind);
  if (cf->thon) { if (b->k.s.ni != GYM_NOBS + cf->ths.M + 1 || b->k.s.no != GYM_NACT + cf->ths.M + 1) die("the mind's sizes are not THINK_'s:", cf->mind); if (!b4_retune(b, cf->set)) die("a setting in SET_ is not known for", cf->name); b4_fast_clear(b); c->b = b; c->th = b4t_new(GYM_NOBS, GYM_NACT, cf->ths); if (!c->th) abort(); b4t_reset(c->th); c->r.s = rng_mix(seed, 77u); return; }
  if (b->k.s.ni != GYM_NOBS || b->k.s.no != GYM_NACT + cf->R.n) die("the mind's sizes are not the gym's with its routed modules:", cf->mind);
  { B4Set w = b->set; if (!b4_set_parse(&w, cf->set)) die("a setting in SET_ is not known for", cf->name); if (w.ex > b->set.ex || w.sit != b->set.sit) { B4 *n = b4_room(b, w.ex, w.sit); if (!n) die("no room in", cf->mind); b4_free(b); b = n; } if (w.sil > 0 && b->set.sil == 0) { B4 *n = b4_with_sil(b, w.sil); if (n) { b4_free(b); b = n; } } /* room for self-imitation's stretches (as b4_gym does for --set sil=S) */ }
  b4_retune(b, cf->set); b4_fast_clear(b); c->m = b4m_adopt(b, cf->pset, MSET, seed); if (cf->way2 && !b4m_ways(c->m, NULL, cf->way2)) die("a setting in W2_ is not known for", cf->name);
  if (cf->hasF) c->fm = b4f_new(GYM_NOBS, GYM_NACT, cf->fms);
  if (cf->hasBody) c->y = b4y_new(GYM_NOBS, GYM_NACT, cf->bs); c->rt = cf->R; if (cf->rv2) b4r_share(&c->rt, &c->rt, rng_mix(seed, 0x6A7Eu)); }
static void cand_free(Cand *c) { if (c->m) b4m_free(c->m); if (c->b) b4_free(c->b); if (c->th) b4t_free(c->th); if (c->y) b4y_free(c->y); if (c->fm) b4f_free(c->fm); }
// B4C_RULE: rules of thumb beside the brain (brain4_rule.h; native/findings/brain_rules.md on playmix-brain4-rulescout), ONE layer a life whoever acts:
// the acting candidate's mind is given what b4u_feel returns (nov=0.1: its reward plus 0.1 / sqrt(times this was sensed in this life)); the stores,
// the body maps, the candidates' own routers and the chooser are given the world's reward as before. Unset: none, the same bits as before.
static B4U *rule_new(void) { const char *e = getenv("B4C_RULE"); if (!e || !*e || (*e == '0' && !e[1])) return NULL; B4USet s = b4u_set_default(); s.skip = 1u << GO_RP | 1u << GO_RN; if (!b4u_set_parse(&s, e)) die("a setting in B4C_RULE is not known:", e); B4U *u = b4u_new(GYM_NOBS, GYM_NACT, s);
  const char *q = getenv("B4C_SS"); if (u && q && *q && !(*q == '0' && !q[1])) { /* (merge M3, src/brain4_surp.h) the layer reads S: its count table, its learned reward mask in place of the hand skip (compat=1: the hand skip, the same bits) */
    B4QSet qs = b4q_set_default(); if (!b4q_set_parse(&qs, q)) die("a setting in B4C_SS is not known:", q); qs.q = s.q; qs.slots = s.slots; if (qs.compat) qs.skip = s.skip; qs.chg = 0; /* (the change detector has no reader here) */
    int st[B4X_GMAX], ln[B4X_GMAX]; const int G = b4q_gym_groups(GYM_NOBS, GYM_NOBS, st, ln); B4Q *ss = b4q_new(&qs, GYM_NOBS, G, st, ln); if (!ss || !b4u_attach(u, ss)) die("S does not fit the layer", q); }
  return u; }
static void rule_free(B4U *u) { if (!u) return; B4Q *q = u->ss; if (q && getenv("B4C_SS_LOG")) { fprintf(stderr, "SSLIFE choose reward_groups"); for (int g = 0; g < q->G; g++) fprintf(stderr, " %d:%.2f%s", g, (double)q->gRho[g], q->gRew[g] ? "R" : ""); fprintf(stderr, "\n"); } b4u_free(u); b4q_free(q); }
// One thought of the acting candidate: act is what the world is given.
static void cand_step(Cand *c, const CandCfg *cf, const float *obs, float *act, B4U *ru) { const float rin = c->pend;
  if (c->m) { const float *a = b4m_step(c->m, obs, ru ? (ru->ss ? b4q_see(ru->ss, obs, rin, NULL, NULL) : (void)0, b4u_feel(ru, obs, rin, 0.f)) : rin, 0); float ya[GYM_NACT]; if (c->y && a) { if (cf->rbody >= 0) b4y_map_gated(c->y, obs, a, body_gate(cf, &c->rt, c->y, a, b4m_habit(c->m)->k.s.no), ya); else b4y_map(c->y, obs, a, ya); a = ya; } for (int o = 0; o < GYM_NACT; o++) act[o] = a ? a[o] : 0.f; if (c->fm && a) { b4f_map(c->fm, obs, rin, act, act); if (c->y && cf->fmat) b4y_sent(c->y, act); } if (ru) b4u_sent(ru, act); return; }
  float r = rin; const float *x = b4t_in(c->th, obs, &r); b4_feed(c->b, x, (double)r, 0, 0, NOISE, &c->r, 0u, NULL);
  if (cf->quiet || cf->xi != 1.f) { const int ni = c->b->k.s.ni; for (int o = GYM_NACT; o < GYM_NACT + cf->ths.M; o++) c->b->k.in[ni + o] *= cf->quiet ? 0.f : cf->xi; if (cf->quiet > 1) c->b->k.in[ni + GYM_NACT + cf->ths.M] = 0.f; }
  b4_run(c->b); b4t_out(c->th, b4_out(c->b), act); /* K = 0: it always acts */ }
// The chooser. Returns the candidate for the next thought.
static int pick_reward(Pick *p, float rew) { p->acc += rew; if (p->n < 2 || ++p->t < p->blk) return p->arm;
  const int a = p->arm, was = p->arm; const double x = p->acc / p->blk; p->m[a] = p->cnt[a] ? p->m[a] + 0.3 * (x - p->m[a]) : x; p->cnt[a]++; p->acc = 0; p->t = 0; p->nblk++;
  if (p->nblk < p->n) p->arm = p->nblk; // the first blocks: each candidate once, in the order given
  else { int best = 0; for (int q = 1; q < p->n; q++) if (p->m[q] > p->m[best]) best = q; // equals: the one named first
    if (p->nblk > p->n && p->marg > 0) { const int cur = p->keep; const double d = p->m[best] - p->m[cur], sc = 0.5 * (fabs(p->m[best]) + fabs(p->m[cur])); best = d > p->marg * sc ? best : cur; }
    p->keep = best; const int b = p->nblk - p->n + 1, tryit = p->commit ? 0 : p->thin ? (b >= 4 && (b & (b - 1)) == 0) : b % 5 == 4;
    if (tryit) { do p->turn = (p->turn + 1) % p->n; while (p->turn == best); p->arm = p->turn; } else p->arm = best; }
  p->changes += p->arm != was; return p->arm; }
typedef struct Job { int nL, N, nF, LIFE, next; const int *fams; uint32_t seed0; pthread_mutex_t mu; GymRes *res; double *used; int *kept, *chg; float *mF, *mR, *mE, *dist; int *ord, lim; float *lx, *lr, *lw, *mW; int *watch, *unf, *bk, *re, *pf; float *lp; } Job; // lp: as lw, what was earned only (rewards above 0) // ord, lim: the order the lives are lived in, and where the round in hand ends (live=1); lx, lr: each life's picture and what it earned a thought
static void *worker(void *arg) { Job *J = arg;
  for (;;) { pthread_mutex_lock(&J->mu); const int at = J->next < J->lim ? J->next++ : -1; pthread_mutex_unlock(&J->mu); if (at < 0) return NULL; const int i = J->ord[at]; double lrew = 0;
    const uint32_t seed = J->seed0 + (uint32_t)(i % J->N); const int fam = J->fams[(i / J->N) % J->nF]; Gym g;
    if (MEMMODE) { // the memory: this world lived once by each candidate alone
      for (int q = 0; q < NC; q++) { gym_init(&g, fam, rng_mix(seed, 0u)); Cand c1; cand_make(&c1, &CF[q], seed); B4U *ru = rule_new(); Feat F; memset(&F, 0, sizeof F); float act[GYM_NACT]; double rs = 0;
        for (int t = 0; t < J->LIFE; t++) { if (t < MEMK[NMK - 1]) { feat_add(&F, g.obs); for (int z = 0; z < NMK; z++) if (F.n == MEMK[z]) feat_out(&F, J->mF + (((size_t)i * MAXC + q) * NMK + z) * NFEAT); }
          cand_step(&c1, &CF[q], g.obs, act, ru); const float rew = gym_step(&g, act); c1.pend = rew; if (c1.m && c1.rt.n) b4r_reward(&c1.rt, rew); rs += rew; J->mW[((size_t)i * MAXC + q) * NW + (int)((long)t * NW / J->LIFE)] += rew; }
        GymRes r; gym_result(&g, &r); J->mR[(size_t)i * MAXC + q] = (float)(rs / J->LIFE); J->mE[(size_t)i * MAXC + q] = r.eff; if (q == 0) J->res[i] = r; cand_free(&c1); if (ru) rule_free(ru); gym_free(&g); }
      J->used[(size_t)i * MAXC] = J->LIFE; continue; }
    gym_init(&g, fam, rng_mix(seed, 0u)); Feat F; memset(&F, 0, sizeof F); int sqc = 0, sqprev = -1, trend = 0, rwc0 = 0; double trsum = 0; float trlim = 0; float pth[5 * MAXC]; int phave = 0, pdone = 0, pten = 0; const int SL = J->LIFE / NW; Feat RF; memset(&RF, 0, sizeof RF); int rwc = 0, rwok = 0, rwprev = -1, rwrun = 0; const int RWL = RW ? SQT[SQK - 1] : 1; /* the next of the memory's thoughts to look at (seq) */
    Cand C[MAXC]; for (int q = 0; q < NC; q++) cand_make(&C[q], &CF[q], seed); Pick P = PICK0; P.n = NC; int cur = 0; float act[GYM_NACT], tmp[GYM_NACT]; B4U *ru = rule_new();
    for (int t = 0; t < J->LIFE; t++) { if ((SENSE > 0 && t < SENSE) || (SEQ && sqc < SQK)) feat_add(&F, g.obs);
      if (RW) { if (t % RWL == 0) { memset(&RF, 0, sizeof RF); rwc = cur; rwok = 1; } feat_add(&RF, g.obs); }
      cand_step(&C[cur], &CF[cur], g.obs, act, ru);
      for (int q = 0; q < NC; q++) if (q != cur && C[q].y) b4y_map_gated(C[q].y, g.obs, act, 0.f, tmp); // a body map that is not in use still learns how the sent acts move the senses
      const float rew = gym_step(&g, act); C[cur].pend = rew; if (C[cur].m && C[cur].rt.n) b4r_reward(&C[cur].rt, rew);
      J->used[(size_t)i * MAXC + cur] += 1; J->lw[(size_t)i * NW + (int)((long)t * NW / J->LIFE)] += rew; if (rew > 0) J->lp[(size_t)i * NW + (int)((long)t * NW / J->LIFE)] += rew; if (trend) { trsum += rew; if (t + 1 == trend) { trend = 0; if (trsum / STR < trlim) { cur = 0; P.keep = 0; P.changes = 2; J->bk[i] = 1; } } } /* the trial: back to the default (its state kept from before) if the candidate earned less here than the remembered default did */
      if (SEQ) { if (sqc < SQK && t + 1 == SQT[sqc] && NC > 1) { float x[NFEAT], al; int un; feat_out(&F, x); for (int f = 0; f < NFEAT; f++) { char b[32]; snprintf(b, sizeof b, "%.4g", x[f]); x[f] = (float)atof(b); } /* as the memory keeps it (4 digits), so a picture the same as remembered ones is at 0 */ float tref[2] = {0, 0}, pt[5 * MAXC]; for (int q = 0; q < 5 * MAXC; q++) pt[q] = -1e30f; const int m = seq_step(sqc, x, PK, &al, &un, tref, pt); if (getenv("B4C_SEQDBG")) { char b[4096]; int o = snprintf(b, sizeof b, "SQDBG %s %u %d %d %.4f", GYM_FAMS[fam].name, seed, t + 1, m, al); for (int f = 0; f < NFEAT && o < 4000; f++) o += snprintf(b + o, sizeof b - o, " %.4g", x[f]); fprintf(stderr, "%s\n", b); } int mm = m; if (!un && mm > 0 && SCUT2 >= 0 && al > SCUT2) mm = -1; /* cut2: a hand-over away from the default needs this much likeness */
        if (!un && STWO && mm >= 0) { const int ok = mm == sqprev; sqprev = mm; if (!ok) mm = -1; } else if (!un) sqprev = -1; /* two: the same mind clear at two checks running */
        if (mm > 0 && STR) { trend = t + 1 + STR * (J->LIFE / NW); trlim = tref[0] - STRZ * tref[1]; trsum = 0; }
        if (mm >= 0) { cur = mm; P.keep = mm; P.changes = mm != 0; J->watch[i] = t + 1; J->unf[i] = un; J->dist[i] = al; sqc = SQK; if (!un) { memcpy(pth, pt, sizeof pth); phave = 1; } } else if (++sqc == SQK) { J->watch[i] = t + 1; J->dist[i] = al; if (al <= SCUT) { memcpy(pth, pt, sizeof pth); phave = 1; } } }
        if ((PS || PD) && NC > PG && (t + 1) % SL == 0 && sqc >= SQK && !pdone) { const int sN = (t + 1) / SL; const float *lw = J->lw + (size_t)i * NW, *lp = J->lp + (size_t)i * NW; int go = 0; // the premise (section 19)
          if (PS && sN == PS && phave && cur != PG && !trend) { double e = 0; for (int z = 0; z < PS; z++) e += lw[z]; if (e / PS < pth[cur]) go = 1; if (getenv("B4C_PDBG")) fprintf(stderr, "PDBG %s %u cur %d life %.3f alike min %.3f q10 %.3f q25 %.3f q50 %.3f\n", GYM_FAMS[fam].name, seed, cur, e / PS, pth[MAXC + 4 * cur], pth[MAXC + 4 * cur + 1], pth[MAXC + 4 * cur + 2], pth[MAXC + 4 * cur + 3]); }
          if (PD && !go && cur != PG && !trend && sN - pten >= (PN + PC) * PD) { double last[4] = {0}, s1 = 0, s2 = 0, lo = 1e30; int nw = 0, ok = 1; for (int c = 0; c < PC; c++) for (int z = sN - (c + 1) * PD; z < sN - c * PD; z++) last[c] += lp[z]; for (int u = sN - PC * PD; u - PD >= pten && nw < 8; u -= PD) { double e = 0; for (int z = u - PD; z < u; z++) e += lp[z]; s1 += e; s2 += e * e; if (e < lo) lo = e; nw++; } const double m = s1 / nw, sd = sqrt(fmax(s2 / nw - m * m, 0)); for (int c = 0; c < PC; c++) if (!(last[c] < PF * lo)) ok = 0; if (m > 0 && ok && last[0] < m - PDZ * sd) go = 2; }
          if (go) { cur = PG; P.keep = PG; P.changes++; J->pf[i] = go; pdone = 1; } }
        if (cur != rwc0) { rwc0 = cur; pten = (t + SL) / SL; } }
      else if (SENSE > 0) { lrew += rew; if (t + 1 == SENSE && NC > 1) { float *x = J->lx + (size_t)i * NFEAT; feat_out(&F, x); cur = LIVE ? live_choose(x, i % J->N + (i / J->N), &J->dist[i]) : mem_choose(x, &J->dist[i]); P.keep = cur; P.changes = cur != 0; } } // the chooser across lives: once, from the memory
      else cur = pick_reward(&P, rew);
      if (RW && NC > 1) { if (cur != rwc) rwok = 0; if ((t + 1) % RWL == 0) { int m = -1; float al = 0; if (rwok) { float x[NFEAT]; feat_out(&RF, x); for (int f = 0; f < NFEAT; f++) { char b[32]; snprintf(b, sizeof b, "%.4g", x[f]); x[f] = (float)atof(b); } m = rw_step(cur, x, PK, &al); if (getenv("B4C_RWDBG")) fprintf(stderr, "RWDBG %s %u %d cur %d says %d alike %.3f\n", GYM_FAMS[fam].name, seed, t + 1, cur, m, al); }
          if (m >= 0 && m != cur) { rwrun = m == rwprev ? rwrun + 1 : 1; rwprev = m; if (rwrun >= (RWB ? RWN << (J->re[i] < 5 ? J->re[i] : 5) : RWN)) { cur = m; P.keep = m; P.changes++; J->re[i]++; trend = 0; rwprev = -1; rwrun = 0; } } else { rwprev = -1; rwrun = 0; } } } }
    J->kept[i] = NC > 1 ? P.keep : 0; J->chg[i] = P.changes; J->lr[i] = (float)(lrew / J->LIFE);
    for (int q = 0; q < NC; q++) { if (C[q].y && CF[q].rbody >= 0) { int ix[GYM_NACT]; fprintf(stderr, "BODYLIFE %s %d changes %d moved %d gate %.4f cand %s\n", GYM_FAMS[fam].name, i, b4y_changes(C[q].y), b4y_moved(C[q].y, ix, GYM_NACT), b4r_mean(&C[q].rt, CF[q].rbody), CF[q].name); } cand_free(&C[q]); }
    if (ru) rule_free(ru);
    gym_result(&g, &J->res[i]); gym_free(&g); } }
static int cmpd(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }
static double median(double *v, int n) { if (!n) return 0; qsort(v, (size_t)n, sizeof(double), cmpd); return n & 1 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2; }
static const char *arg(int argc, char **argv, const char *k, const char *d) { for (int i = 1; i < argc - 1; i++) if (!strcmp(argv[i], k)) return argv[i + 1]; return d; }
int main(int argc, char **argv) {
  const int N = atoi(arg(argc, argv, "--n", "32")), LIFE = atoi(arg(argc, argv, "--life", "12000")); int threads = atoi(arg(argc, argv, "--threads", "6")); const uint32_t seed0 = (uint32_t)strtoul(arg(argc, argv, "--seed0", "700000"), NULL, 10);
  int fams[MAXF], nF = 0; { char buf[2048]; snprintf(buf, sizeof buf, "%s", arg(argc, argv, "--fams", "")); for (char *p = strtok(buf, ","); p && nF < MAXF; p = strtok(NULL, ",")) { const int f = gym_fam(p); if (f < 0) die("no family named", p); fams[nF++] = f; } } if (nF < 1) die("--fams is empty", NULL);
  { char buf[512]; snprintf(buf, sizeof buf, "%s", arg(argc, argv, "--pick", "")); for (char *p = strtok(buf, ","); p; p = strtok(NULL, ",")) { char *e = strchr(p, '='); if (!e) die("--pick is name=value:", p); *e = 0; const double v = atof(e + 1);
      if (!strcmp(p, "blk")) PICK0.blk = (int)v; else if (!strcmp(p, "marg")) PICK0.marg = (float)v; else if (!strcmp(p, "thin")) PICK0.thin = (int)v; else if (!strcmp(p, "commit")) PICK0.commit = (int)v; else if (!strcmp(p, "sense")) SENSE = (int)v; else if (!strcmp(p, "k")) PK = (int)v; else if (!strcmp(p, "pmarg")) PMARG = (float)v; else if (!strcmp(p, "z")) PZ = (float)v; else if (!strcmp(p, "dmax")) PDMAX = (float)v; else if (!strcmp(p, "live")) LIVE = (int)v; else if (!strcmp(p, "ucb")) LUCB = (float)v; else if (!strcmp(p, "rs")) LRS = (int)v < 1 ? 1 : (int)v; else if (!strcmp(p, "adj")) LADJ = (int)v; else if (!strcmp(p, "nk")) LNK = (int)v; else if (!strcmp(p, "fz")) LFZ = (int)v; else if (!strcmp(p, "seq")) SEQ = (int)v; else if (!strcmp(p, "zk")) SZK = (float)v; else if (!strcmp(p, "cut")) SCUT = (float)v; else if (!strcmp(p, "tmin")) STMIN = (int)v; else if (!strcmp(p, "cut2")) SCUT2 = (float)v; else if (!strcmp(p, "two")) STWO = (int)v; else if (!strcmp(p, "vsdef")) SVDEF = (int)v; else if (!strcmp(p, "ps")) PS = (int)v > PSMAX ? PSMAX : (int)v; else if (!strcmp(p, "pq")) PQ = (float)v; else if (!strcmp(p, "pd")) PD = (int)v; else if (!strcmp(p, "pf")) PF = (float)v; else if (!strcmp(p, "pz")) PDZ = (float)v; else if (!strcmp(p, "pn")) PN = (int)v < 2 ? 2 : (int)v > 8 ? 8 : (int)v; else if (!strcmp(p, "pc")) PC = (int)v < 1 ? 1 : (int)v > 4 ? 4 : (int)v; else if (!strcmp(p, "pqq")) PQQ = (float)v; else if (!strcmp(p, "pg")) PG = (int)v; else if (!strcmp(p, "rw")) RW = (int)v; else if (!strcmp(p, "rwn")) RWN = (int)v < 1 ? 1 : (int)v; else if (!strcmp(p, "rwb")) RWB = (int)v; else if (!strcmp(p, "rwz")) RWZ = (float)v; else if (!strcmp(p, "rwcut")) RWCUT = (float)v; else if (!strcmp(p, "tr")) STR = (int)v; else if (!strcmp(p, "trz")) STRZ = (float)v; else if (!strcmp(p, "test")) LTEST = (float)v; else if (!strcmp(p, "try")) LTRY = (int)v < 1 ? 1 : (int)v; else if (!strcmp(p, "every")) LEVERY = (int)v; else if (!strcmp(p, "rho")) LRHO = (float)v; else if (!strcmp(p, "val")) VAL = (int)v; else if (!strcmp(p, "th")) VTH = (float)v; else die("--pick does not know", p); } if (PICK0.blk < 1) PICK0.blk = 1; }
  { const char *ms = getenv("B4C_MINDS"); if (!ms || !*ms) die("B4C_MINDS is not set", NULL); static char buf[512]; snprintf(buf, sizeof buf, "%s", ms); for (char *p = strtok(buf, ","); p; p = strtok(NULL, ",")) { if (NC >= MAXC) die("too many minds", NULL); snprintf(CF[NC].name, sizeof CF[NC].name, "%s", p); NC++; } for (int q = 0; q < NC; q++) cfg_read(&CF[q]); }
  { const char *mk = getenv("B4C_MEMK"); if (mk && *mk) { char b[128]; snprintf(b, sizeof b, "%s", mk); NMK = 0; for (char *q = strtok(b, ","); q && NMK < NMKMAX; q = strtok(NULL, ",")) MEMK[NMK++] = atoi(q); if (NMK < 1) die("B4C_MEMK wants numbers", NULL); } }
  MEMMODE = atoi(arg(argc, argv, "--mem", "0")); { const char *pr = arg(argc, argv, "--prior", NULL); if ((SENSE > 0 || SEQ) && !pr) die("sense or seq needs --prior FILE", NULL); if (pr && SENSE < 1 && !SEQ) die("--prior needs --pick sense=K or seq=1", NULL); if (pr && SEQ) { if (PK > 256) PK = 256; seq_load(pr, PK); } else if (pr) mem_load(pr); }
  MSET = b4m_set_default(); b4m_set_parse(&MSET, "force=1"); MSET.noise = (float)NOISE;
  const int nL = N * nF; Job J = {nL, N, nF, LIFE, 0, fams, seed0, PTHREAD_MUTEX_INITIALIZER, malloc(sizeof(GymRes) * (size_t)nL), calloc((size_t)nL * MAXC, sizeof(double)), calloc((size_t)nL, sizeof(int)), calloc((size_t)nL, sizeof(int)), NULL, NULL, NULL, calloc((size_t)nL, sizeof(float)), malloc(sizeof(int) * (size_t)nL), nL, calloc((size_t)nL * NFEAT, sizeof(float)), calloc((size_t)nL, sizeof(float)), calloc((size_t)nL * NW, sizeof(float)), NULL, calloc((size_t)nL, sizeof(int)), calloc((size_t)nL, sizeof(int)), calloc((size_t)nL, sizeof(int)), calloc((size_t)nL, sizeof(int)), calloc((size_t)nL, sizeof(int)), calloc((size_t)nL * NW, sizeof(float))};
  if (LIVE && SENSE < 1) die("live needs sense and --prior", NULL); for (int i = 0; i < nL; i++) J.ord[i] = i;
  const char *lload = arg(argc, argv, "--live-load", NULL), *lsave = arg(argc, argv, "--live-save", NULL);
  if (LIVE && lload) { FILE *f = fopen(lload, "r"); if (f) { int m; float r, x[NFEAT], ws[NW]; while (fscanf(f, " LIVE %d %f", &m, &r) == 2) { for (int c = 0; c < NFEAT; c++) if (fscanf(f, "%f", &x[c]) != 1) die("a short line in", lload); for (int c = 0; c < NW; c++) if (fscanf(f, "%f", &ws[c]) != 1) die("a short line in", lload); if (m >= 0 && m < NC) om_add(x, m, r, ws); } fclose(f); } } // (not there yet: its first block)
  const int omStart = OMN;
  if (MEMMODE) { J.mF = calloc((size_t)nL * MAXC * NMK * NFEAT, sizeof(float)); J.mR = calloc((size_t)nL * MAXC, sizeof(float)); J.mE = calloc((size_t)nL * MAXC, sizeof(float)); J.mW = calloc((size_t)nL * MAXC * NW, sizeof(float)); if (!J.mF || !J.mR || !J.mE || !J.mW) abort(); }
  pthread_t th[64]; if (threads > 64) threads = 64; if (threads < 1) threads = 1;
  if (LIVE && !MEMMODE) { int at = 0; for (int k0 = 0; k0 < N; k0 += LRS) { const int a = at; for (int q = 0; q < nF; q++) for (int k = k0; k < k0 + LRS && k < N; k++) J.ord[at++] = q * N + k; // a round: the next LRS lives of every family, lived from the memory as it is now
      J.next = a; J.lim = at; for (int k = 0; k < threads; k++) pthread_create(&th[k], NULL, worker, &J); for (int k = 0; k < threads; k++) pthread_join(th[k], NULL);
      for (int z = a; z < at; z++) { const int i = J.ord[z]; om_add(J.lx + (size_t)i * NFEAT, J.kept[i], J.lr[i], J.lw + (size_t)i * NW); } }
    if (lsave) { FILE *f = fopen(lsave, "w"); if (!f) die("cannot write", lsave); for (int i = 0; i < OMN; i++) { fprintf(f, "LIVE %d %.6g", OMM[i], OMR[i]); for (int c = 0; c < NFEAT; c++) fprintf(f, " %.4g", OMX[(size_t)i * NFEAT + c]); for (int c = 0; c < NW; c++) fprintf(f, " %.4g", OMS[(size_t)i * NW + c]); fprintf(f, "\n"); } fclose(f); } }
  else { for (int k = 0; k < threads; k++) pthread_create(&th[k], NULL, worker, &J); for (int k = 0; k < threads; k++) pthread_join(th[k], NULL); }
  if (MEMMODE) { printf("MEMHDR minds"); for (int q = 0; q < NC; q++) printf(" %s", CF[q].name); printf(" | K"); for (int z = 0; z < NMK; z++) printf(" %d", MEMK[z]); printf(" | nf %d\n", NFEAT);
    for (int i = 0; i < nL; i++) { printf("MEM %s %u R", GYM_FAMS[fams[(i / N) % nF]].name, seed0 + (uint32_t)(i % N)); for (int q = 0; q < NC; q++) printf(" %.5g", J.mR[(size_t)i * MAXC + q]); printf(" E"); for (int q = 0; q < NC; q++) printf(" %.4g", J.mE[(size_t)i * MAXC + q]); printf(" F"); for (size_t c = 0; c < (size_t)NC * NMK * NFEAT; c++) printf(" %.4g", J.mF[(size_t)i * MAXC * NMK * NFEAT + c]); printf(" W"); for (int q = 0; q < NC; q++) for (int c = 0; c < NW; c++) printf(" %.4g", J.mW[((size_t)i * MAXC + q) * NW + c]); printf("\n"); }
    return 0; }
  printf("CHOOSE minds"); for (int q = 0; q < NC; q++) printf(" %s", CF[q].name); if (SEQ) { printf(" | across lives, watching as long as it needs: k %d zk %g cut %g tmin %d cut2 %g two %d vsdef %d tr %d trz %g at", PK, SZK, SCUT, STMIN, SCUT2, STWO, SVDEF, STR, STRZ); for (int c = 0; c < SQK; c++) printf(" %d", SQT[c]); printf(" memory %d worlds", SQN); if (PS || PD) printf(" | premise: ps %d pq %g pqq %g pd %d pf %g pz %g pn %d pc %d pg %d", PS, PQ, PQQ, PD, PF, PDZ, PN, PC, PG); if (RW) printf(" | watching on: rwn %d rwz %g rwcut %g rwb %d", RWN, RWZ, RWCUT, RWB); printf("\n"); } else if (LIVE) printf(" | across lives, remembering: sense %d ucb %g rs %d adj %d memory %d worlds and %d lives of its own before this block | val %d th %g nk %d rho %g fz %d test %g try %d every %d\n", SENSE, LUCB, LRS, LADJ, MEMN, omStart, VAL, VTH, LNK, LRHO, LFZ, LTEST, LTRY, LEVERY); else if (SENSE > 0) printf(" | across lives: sense %d k %d pmarg %g z %g dmax %g memory %d lives | val %d th %g\n", SENSE, PK, PMARG, PZ, PDMAX, MEMN, VAL, VTH); else printf(" | blk %d marg %g thin %d commit %d\n", PICK0.blk, PICK0.marg, PICK0.thin, PICK0.commit);
  double sc[3] = {0}; int ns[3] = {0};
  for (int q = 0; q < nF; q++) { const int f = fams[q]; const GymFam *F = &GYM_FAMS[f]; double *v = malloc(sizeof(double) * (size_t)N), *w = malloc(sizeof(double) * (size_t)N);
    int reached = 0, nl = 0; double mean = 0, later = 0, acc = 0, eff = 0, eff2 = 0, h2[4] = {0}, use[MAXC] = {0}, chg = 0; int kept[MAXC] = {0};
    for (int k = 0; k < N; k++) { const int i = q * N + k; const GymRes *r = &J.res[i]; const int hit = r->first > 0 && r->first <= F->cap; reached += hit; v[k] = hit ? r->first : F->cap; w[k] = r->first > 0 ? r->firstAt : LIFE; mean += v[k]; if (r->laterN) { later += (double)r->later; nl++; } acc += (double)r->accLast; eff += (double)r->eff; eff2 += (double)r->eff * (double)r->eff; for (int z = 0; z < 4; z++) h2[z] += (double)r->h2[z];
      for (int c = 0; c < NC; c++) use[c] += J.used[(size_t)i * MAXC + c]; kept[J.kept[i]]++; chg += J.chg[i]; }
    const double n = N, m = eff / n, se = N > 1 ? sqrt((eff2 / n - m * m > 0 ? eff2 / n - m * m : 0) / (n - 1)) : 0;
    printf("GYM %s %d %d %d %.1f %.1f %.0f %.1f %.3f %.3f %.3f\n", F->name, F->heldout, N, reached, median(v, N), mean / n, median(w, N), nl ? later / nl : -1., acc / n, m, se);
    if (f == GF_HARLOW) printf("HARLOW second-trial accuracy by quarter of the problems: %.3f %.3f %.3f %.3f\n", h2[0] / n, h2[1] / n, h2[2] / n, h2[3] / n);
    if (NC > 1) { printf("PICK %s share", F->name); for (int c = 0; c < NC; c++) printf(" %.3f", use[c] / (n * LIFE)); printf(" kept"); for (int c = 0; c < NC; c++) printf(" %d", kept[c]); printf(" changes %.1f", chg / n); if (SENSE > 0) { double d = 0; for (int k = 0; k < N; k++) d += J.dist[q * N + k]; printf(" dist %.3f", d / n); }
      if (SEQ) { double w = 0, u = 0, d = 0; for (int k = 0; k < N; k++) { w += J.watch[q * N + k]; u += J.unf[q * N + k]; d += J.dist[q * N + k]; } double bb = 0; for (int k = 0; k < N; k++) bb += J.bk[q * N + k]; printf(" watch %.1f notlived %.3f alike %.2f back %.3f", w / n, u / n, d / n, bb / n); if (RW) { double rr = 0; for (int k = 0; k < N; k++) rr += J.re[q * N + k]; printf(" re %.3f", rr / n); } if (PS || PD) { double a = 0, b = 0; for (int k = 0; k < N; k++) { a += J.pf[q * N + k] == 1; b += J.pf[q * N + k] == 2; } printf(" premise %.3f drop %.3f", a / n, b / n); } } printf("\n");
      if (LIVE && N >= 4) { printf("LIVEQ %s eff", F->name); for (int z = 0; z < 4; z++) { double e = 0; int c = 0; for (int k = z * N / 4; k < (z + 1) * N / 4; k++) { e += (double)J.res[q * N + k].eff; c++; } printf(" %.4f", e / c); } printf(" most"); for (int z = 0; z < 4; z++) { int c[MAXC] = {0}, top = 0; for (int k = z * N / 4; k < (z + 1) * N / 4; k++) c[J.kept[q * N + k]]++; for (int m = 1; m < NC; m++) if (c[m] > c[top]) top = m; printf(" %s:%d", CF[top].name, c[top]); } printf("\n"); } }
    if (F->heldout < 2) { sc[F->heldout] += m; ns[F->heldout]++; } free(v); free(w); }
  printf("GYMSCORE train %.4f heldout %.4f\n", ns[0] ? sc[0] / ns[0] : -1., ns[1] ? sc[1] / ns[1] : -1.);
  return 0; }
