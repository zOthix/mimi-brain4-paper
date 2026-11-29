// The skill library (native/findings/brain_v4_skill.md; src/brain4_skill.h) on the plainest tasks that need it: choices that pay
// by chance, so that what paid last is not what pays best. A fresh brain with one choice among n options, nothing to sense but a
// constant (B4K_CUES=k: one of k cues, each with its own arms).
// usage: b4_skill n [thoughts] [brain settings or -] [skill settings, - for none, + for the defaults] [seeds]
//   The arms: the best pays 1 with chance B4K_PB (0.8), the second B4K_P2 (0.6), the others 0.1 to 0.5 (drawn by the seed).
//   B4K_PHASES=1 (the default): the same arms all life. 3: at a third of the life the arms are dealt again (another best), at two
//     thirds the first deal comes back (does what was good before return fast). 2: one change at half.
//   B4K_COMBO=1: no arm pays by itself more than 0.3; option a followed by option b pays 1 with chance B4K_PB on the second (a run of two).
//   B4K_DEMO=p: another is seen at the same arms (learning from others, b4s_saw): each thought it takes the best option with chance p
//     (in a run of two: follows the pair), else any; what it did and what it got are told to the library. B4K_DEMOBAD=1: it lives
//     in the OTHER deal (what pays for it does not pay for me). Its draws are its own: my arms and cues are as without it.
//   B4K_CHAIN=1 (chunks that grow): no arm pays by itself more than 0.3; a then b pays 1 with chance 0.4 on b, c then d the same on d,
//     and a, b, c, d in a row pays 3 with chance B4K_PB on d. "best" is the share of thoughts that end the row of four (0.25 at most).
//   B4K_SHARE=1 (with B4K_CUES): every cue has the same best option (the other options differ). B4K_STAGE=1: the cues come one
//     after the other (cue q first met at q/cues of the life); printed: the share on the best in each cue's first 200 thoughts.
//   B4K_CUT=path: at half the life the library is saved there, freed and loaded again (b4s_save, b4s_load): the same bits as uncut.
//   B4K_SEED0: the first seed less one. B4K_PRINT=1: the library's skills at the end of each life.
#include "brain4.h"
#include "brain4_skill.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static double envd(const char *n, double d) { const char *e = getenv(n); return e && *e ? atof(e) : d; }
int main(int argc, char **argv) {
  const int n = argc > 1 ? atoi(argv[1]) : 16; const long T = argc > 2 ? atol(argv[2]) : 40000; const char *set = argc > 3 && argv[3][0] != '-' ? argv[3] : NULL; const char *sks = argc > 4 ? argv[4] : "-"; const int seeds = argc > 5 ? atoi(argv[5]) : 5;
  const int cues = (int)envd("B4K_CUES", 0), phases = (int)envd("B4K_PHASES", 1), combo = (int)envd("B4K_COMBO", 0), seed0 = (int)envd("B4K_SEED0", 0), chain = (int)envd("B4K_CHAIN", 0), share = (int)envd("B4K_SHARE", 0), stage = (int)envd("B4K_STAGE", 0); double sumNew[8] = {0}, sumJoin = 0, sumGen = 0, sumOff = 0, sumHyp = 0, sumPut = 0; const double pb = envd("B4K_PB", 0.8), p2 = envd("B4K_P2", 0.6), demo = envd("B4K_DEMO", 0); const int demobad = (int)envd("B4K_DEMOBAD", 0); double sumSaw = 0, sumSawF = 0, sumSawR = 0, sumE[2] = {0}; const int K = cues > 0 ? cues : 1;
  double sumAft[3] = {0}, sumBest = 0, sumRew = 0, sumLast = 0, sumBack[3] = {0}, sumSw = 0, sumDrv = 0, sumHold = 0; int nBack[3] = {0}, never[3] = {0}; if (n < 2 || n > 64 || K > 8) return 2;
  for (int s = seed0 + 1; s <= seed0 + seeds; s++) { const int ni = 1 + cues; const int one[1] = {n}; const B4Spec sp = {ni, 0, 1, one}; B4 *b = b4_create_spec(&sp, set, (uint32_t)s); if (!b) { printf("no brain\n"); return 2; }
    B4S *k = NULL; if (sks[0] != '-') { B4SSet ss = b4s_set_default(); b4s_set_parse(&ss, "mem=0") /* (the old tests keep their old library; name mem=1 to test the memory defaults) */; if (sks[0] != '+' && !b4s_set_parse(&ss, sks)) { printf("a skill setting is not known\n"); return 2; } k = b4s_new(ni, ss, (uint32_t)s); }
    Rng cr = {(uint32_t)s * 7919u + 13u}, pr = {(uint32_t)s * 104729u + 7u}; double P[2][8][64]; int best[2][8], ca[2][8], cb[2][8], cc = 0, cd = 0, h2 = -1, h3 = -1; long cueN[8] = {0}, cueOk[8] = {0};
    for (int d = 0; d < 2; d++) for (int c = 0; c < K; c++) { best[d][c] = rng_int(&pr, n); if (d == 1) while (best[1][c] == best[0][c]) best[1][c] = rng_int(&pr, n); int sec = rng_int(&pr, n); while (sec == best[d][c] || (d == 1 && n > 3 && sec == best[0][c])) sec = rng_int(&pr, n);
        for (int o = 0; o < n; o++) P[d][c][o] = combo || chain ? rng_range(&pr, 0.05, 0.3) : o == best[d][c] ? pb : o == sec ? p2 : rng_range(&pr, 0.1, 0.5); if (d == 1 && !combo && !chain && n > 3) P[1][c][best[0][c]] = rng_range(&pr, 0.1, 0.3); /* what was best is poor after the change */
        ca[d][c] = rng_int(&pr, n); cb[d][c] = rng_int(&pr, n); while (cb[d][c] == ca[d][c]) cb[d][c] = rng_int(&pr, n); }
    if (chain) { Rng qr = {(uint32_t)s * 6151u + 5u}; do cc = rng_int(&qr, n); while (cc == ca[0][0] || cc == cb[0][0]); do cd = rng_int(&qr, n); while (cd == ca[0][0] || cd == cb[0][0] || cd == cc); }
    if (share) for (int d = 0; d < 2; d++) for (int c = 1; c < K; c++) { P[d][c][best[d][c]] = 0.3; best[d][c] = best[d][0]; P[d][c][best[d][c]] = pb; }
    float *obs = calloc((size_t)ni, sizeof(float)); obs[0] = 1; float r = 0; long nb = 0, nbAll = 0, nbLast = 0; double rew = 0; int ring[200] = {0}, rs = 0, prev = -1, pcue = 0, ph = 0, dprev = -1, dpcue = 0; float dr = 0; Rng xr = {(uint32_t)s * 15485863u + 3u}; long early[2] = {0}; long phAt = 0, aft[3] = {0}, back[3] = {-1, -1, -1}, held = 0, same = 0; int top = -1; printf("n %d seed %d:", n, s);
    for (long t = 0; t < T; t++) { const int phNow = phases > 1 ? (int)(t * phases / T) : 0; if (phNow != ph) { ph = phNow; phAt = t; rs = 0; memset(ring, 0, sizeof ring); } const int d = ph & 1;
      int cue = 0; if (cues > 0) { cue = rng_int(&cr, stage ? (int)(1 + t * cues / T) : cues); for (int q = 0; q < cues; q++) obs[1 + q] = q == cue ? 1.f : 0.f; }
      if (k && t == T / 2 && getenv("B4K_CUT")) { if (!b4s_save(k, getenv("B4K_CUT"))) { printf("not saved\n"); return 2; } b4s_free(k); k = b4s_load(getenv("B4K_CUT")); if (!k) { printf("not loaded\n"); return 2; } }
      if (k) b4s_step(k, b, obs, r, 0); else b4_step(b, obs, r, 0); const int c = b4_act_choice(b, 0);
      if (k && demo > 0) { const int dd = demobad ? 1 - d : d; int dc; if (rng_next(&xr) < demo) dc = combo ? (dprev == ca[dd][dpcue] ? cb[dd][cue] : ca[dd][cue]) : best[dd][cue]; else dc = rng_int(&xr, n);
        b4s_saw(k, NULL, dc, dr); const int dok = combo && dprev == ca[dd][dpcue] && dc == cb[dd][cue]; dr = rng_next(&xr) < (dok ? pb : P[dd][cue][dc]) ? 1.f : 0.f; dprev = dc; dpcue = cue; } // the other: seen to do dc; what its last act brought it
      int ok; double p; float pay = 1.f; if (chain) { const int a4 = ca[0][0], b4 = cb[0][0]; ok = h3 == a4 && h2 == b4 && prev == cc && c == cd; p = ok ? pb : (prev == a4 && c == b4) || (prev == cc && c == cd) ? 0.4 : P[0][0][c]; if (ok) pay = 3.f; h3 = h2; h2 = prev; } else if (combo) { ok = prev == ca[d][pcue] && c == cb[d][cue]; p = ok ? pb : P[d][cue][c]; } else { ok = c == best[d][cue]; p = P[d][cue][c]; }
      r = rng_next(&cr) < p ? pay : 0.f; rew += (double)r; if (cueN[cue] < 200) { cueN[cue]++; cueOk[cue] += ok; } if (t - phAt < 2000 && ph < 3) aft[ph] += ok; nb += ok; nbAll += ok; if (t < 500) early[0] += ok; if (t < 2000) early[1] += ok; if (t >= T - T / 8) nbLast += ok; prev = c; pcue = cue;
      rs += ok - ring[t % 200]; ring[t % 200] = ok; const int need = chain ? 30 : combo ? 80 : 170; if (back[ph] < 0 && t >= phAt + 199 && rs >= need) back[ph] = t + 1 - phAt;
      if (c == top) same++; else { top = c; } held++;
      if ((t + 1) % (T / 8) == 0) { printf(" %.2f", (double)nb / (double)(T / 8)); nb = 0; } }
    printf("  | reached at"); for (int q = 0; q < phases && q < 3; q++) { printf(" %ld", back[q]); if (back[q] >= 0) { sumBack[q] += (double)back[q]; nBack[q]++; } else never[q]++; sumAft[q] += (double)aft[q] / 2000.; }
    printf(" | first 2000 of each deal"); for (int q = 0; q < phases && q < 3; q++) printf(" %.3f", (double)aft[q] / 2000.); printf(" | reward %.4f best %.4f last %.4f", rew / (double)T, (double)nbAll / (double)T, (double)nbLast / (double)(T / 8));
    if (k) { printf(" | switches %ld crowned %ld demoted %ld returned %ld formed %ld driven %.2f kinds %d", b4s_count(k, 4), b4s_count(k, 5), b4s_count(k, 6), b4s_count(k, 7), b4s_count(k, 8), (double)b4s_count(k, 3) / (double)T, b4s_kinds(k)); sumSw += (double)(b4s_count(k, 4) + b4s_count(k, 5)); sumDrv += (double)b4s_count(k, 3) / (double)T; if (demo > 0) { printf(" | seen %ld kept %ld runs-of-seen %ld", b4s_count(k, 14), b4s_count(k, 15), b4s_count(k, 16)); sumSaw += (double)b4s_count(k, 14); sumSawF += (double)b4s_count(k, 15); sumSawR += (double)b4s_count(k, 16); } } if (k) { sumJoin += (double)b4s_count(k, 20); sumGen += (double)b4s_count(k, 21); sumOff += (double)b4s_count(k, 22); sumHyp += (double)b4s_count(k, 23); sumPut += (double)b4s_count(k, 18); printf(" | joined %ld general %ld offered %ld sure-reset %ld put-back %ld", b4s_count(k, 20), b4s_count(k, 21), b4s_count(k, 22), b4s_count(k, 23), b4s_count(k, 18)); } if (stage) { printf(" | cue first200"); for (int q = 0; q < K; q++) { printf(" %.2f", (double)cueOk[q] / (double)(cueN[q] ? cueN[q] : 1)); sumNew[q] += (double)cueOk[q] / (double)(cueN[q] ? cueN[q] : 1); } }
    sumE[0] += (double)early[0] / 500.; sumE[1] += (double)early[1] / 2000.;
    printf("\n"); if (k && getenv("B4K_PRINT")) b4s_print(k, stdout);
    sumBest += (double)nbAll / (double)T; sumRew += rew / (double)T; sumLast += (double)nbLast / (double)(T / 8); sumHold += (double)same / (double)held; b4_free(b); b4s_free(k); free(obs); }
  printf("RESULT n %d set %s skill %s phases %d combo %d cues %d: best %.3f reward %.3f last-eighth %.3f repeat %.3f", n, set ? set : "-", sks, phases, combo, cues, sumBest / seeds, sumRew / seeds, sumLast / seeds, sumHold / seeds);
  for (int q = 0; q < phases && q < 3; q++) printf(" reach%d %.0f (never %d) first2000-%d %.3f", q, nBack[q] ? sumBack[q] / nBack[q] : -1., never[q], q, sumAft[q] / seeds); printf(" champion-changes %.1f driven %.2f first500 %.3f first2000 %.3f seen-kept %.1f runs-of-seen %.0f\n", sumSw / seeds, sumDrv / seeds, sumE[0] / seeds, sumE[1] / seeds, sumSawF / seeds, sumSawR / seeds);
  printf("MORE joined %.1f general %.1f offered %.1f sure-reset %.1f put-back %.1f", sumJoin / seeds, sumGen / seeds, sumOff / seeds, sumHyp / seeds, sumPut / seeds); if (stage) { printf(" | cue first200:"); for (int q = 0; q < K; q++) printf(" %.3f", sumNew[q] / seeds); } printf("\n");
  return 0;
}
