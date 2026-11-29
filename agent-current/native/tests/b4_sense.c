// The sense-making line's hidden-cause worlds (native/findings/brain_v4_sense.md s.4). One fresh brain lives problem 1 until its
// criterion (8 of the last 10 trials right) or NTR trials, then problem 2: the same structure on channels never used.
// 16 senses: 14 light/object channels in an order drawn per life, noise (14), bias (15). 3 acts by the leading output: wait, reach, push.
//   lf L   a light flashes; food shows L thoughts later for one thought, eaten (+1) only if the brain was reaching at the thought before.
//   lfx L  lf whose problem 2 has lag 2.5 L (the control: another structure).
//   lfr L  lf whose cue is three lights at the same thought; problem 2, on the same channels, shows one of the three a trial (s.17.4).
//   cf L   light A or B flashes; food follows at L only for A while the context light is on, for B while it is off.
//   pd L   a door opens L thoughts after a push, for 3 thoughts; reaching while it is open pays 1.
// Any other reach costs 0.2, a push 0.05. Two distractor lights flash at random (0.03 a thought each).
// Usage: b4_sense world L seed NTR [sense settings] [brain settings]; B4SM_BARE=1: no brain, random acts (the probe).
// Prints: SM world L seed a A b B (trials to criterion, NTR where never met) acc1 acc2 thoughts, the module's counts, hash; with B4SM_LINKS=1 the kept links.
#include "brain4_sense.h"
#include "rng.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(int argc, char **argv) {
  if (argc < 5) { fprintf(stderr, "b4_sense world L seed NTR [sense] [settings]\n"); return 2; }
  const char *world = argv[1]; const int L0 = atoi(argv[2]), seed = atoi(argv[3]), NTR = atoi(argv[4]); const char *sense = argc > 5 ? argv[5] : "", *set = argc > 6 ? argv[6] : "";
  const int lfx = !strcmp(world, "lfx"), lfr = !strcmp(world, "lfr"), lf = lfx || lfr || !strcmp(world, "lf"), cf = !strcmp(world, "cf"), pd = !strcmp(world, "pd"); if (!lf && !cf && !pd) return 2;
  const int bare = getenv("B4SM_BARE") != NULL, oneP = getenv("B4SM_ONE") != NULL; const char *ce = getenv("B4SM_CRIT"); const int crit = ce && !strcmp(ce, "food") ? 1 : ce && !strcmp(ce, "both") ? 2 : 0, lwOut = getenv("B4SM_LW") != NULL; // B4SM_CRIT: what ends problem 1 (default: 8 of the last 10 trials right; food: 8 of the last 10 food trials right; both: that and 8 of the last 10 no-food trials). B4SM_LW: the learn-why read-out (lines LW)
  int slotsOut[2] = {0, 0}, linksOut[2] = {0, 0}; /* at a problem's end: the slots, and the kept links, that speak of its food or door */ int ttcF[2] = {NTR, NTR}, ttcB[2] = {NTR, NTR}, rF[2] = {0, 0}, nFd[2] = {0, 0}, rN[2] = {0, 0}, nNo[2] = {0, 0}; long lw[2][2][13] = {{{0}}}; // af, ab: trials to the food criterion, and to both; right and count of food and of no-food trials; lw: by problem and window (the first 15 trials after the link is kept; the rest)
  enum { NO = 16, NA = 3 };
  B4SM *m = bare ? b4sm_new(NO, NA, sense) : b4sm_create(NO, NA, sense, *set ? set : NULL, (uint32_t)(4242 + 1009 * seed)); if (!m) { fprintf(stderr, "bad settings\n"); return 2; }
  Rng w = {(uint32_t)(91 + 7919 * seed)}, ra = {(uint32_t)(17 + 31 * seed)}; int perm[14]; for (int i = 0; i < 14; i++) perm[i] = i; for (int i = 13; i > 0; i--) { const int j = rng_int(&w, i + 1), q = perm[i]; perm[i] = perm[j]; perm[j] = q; }
  float obs[NO] = {0}, rew = 0; double hash = 0; long t = 0; int act = 0, ttc[2] = {NTR, NTR}, right[2] = {0, 0}, ntr[2] = {0, 0}, keptAtTr[2] = {-1, -1}, keptSlot[2] = {-1, -1}; long openings[2] = {0, 0}, keptAtOpen[2] = {-1, -1};
  for (int p = 0; p < (oneP ? 1 : 2); p++) {
    const int pp = lfr ? 0 : p, A = perm[4 * pp], B = perm[4 * pp + 1], CX = perm[4 * pp + 2], OUT = perm[4 * pp + 3], L = lfx && p ? L0 * 5 / 2 : L0; uint8_t ring[10] = {0}, ringF[10] = {0}, ringN[10] = {0}; int tr = 0, met = 0, metF = 0, metB = 0, stop = 0, nfT = 0, nnT = 0, why = 0;
    long next = t + 5 + rng_int(&w, 11), foodAt = -1, pendAt = -1, trialStart = t; int food = 0, falseR = 0, ctx = 1, ctxLeft = 6 + rng_int(&w, 7), open = 0, wasOpen = 0;
    while (tr < NTR && !stop) {
      memset(obs, 0, sizeof obs); obs[14] = (float)(2 * rng_next(&w) - 1); obs[15] = 1; rew = 0; int done1 = -1; // done1: this thought ends a trial, right (1) or wrong (0)
      for (int q = 0; q < 2; q++) if (rng_next(&w) < 0.03) obs[perm[8 + q]] = 1; if (p && !lfr && rng_next(&w) < 0.03) obs[perm[0]] = 1; // distractors; in problem 2 the old cue too
      if (cf) obs[CX] = (float)ctx;
      if (!pd) {
        int paid = 0;
        if (t == foodAt) { const int reached = act == 1; if (food) { obs[OUT] = 1; if (reached) { rew += 1; paid = 1; } } done1 = (food ? reached : !reached) && falseR <= 2; why = (food ? reached : !reached) ? (falseR <= 2 ? 0 : 2) : (food ? 1 : 3); /* 0 right; 1 food not reached for; 2 too many other reaches; 3 reached with no food */ if (!food && reached) rew -= 0.2f; foodAt = -1; falseR = 0; next = t + 5 + rng_int(&w, 11);
          if (cf && --ctxLeft <= 0) { ctx = -ctx; ctxLeft = 6 + rng_int(&w, 7); } }
        else if (act == 1 && t > 0) { rew -= 0.2f; falseR++; }
        (void)paid;
        if (t == next) { const int a = cf ? rng_int(&w, 2) : 0; if (lfr) { if (!p) obs[A] = obs[B] = obs[CX] = 1; else { const int u = rng_int(&w, 3); obs[u == 0 ? A : u == 1 ? B : CX] = 1; } } else obs[a ? B : A] = 1; food = cf ? (a == 0) == (ctx > 0) : 1; foodAt = t + L; next = -1; }
      } else {
        if (act == 2) { rew -= 0.05f; if (!wasOpen && pendAt < 0) pendAt = t - 1 + L; else falseR++; }
        if (act == 1) { if (wasOpen) { rew += 1; open = 0; done1 = (t - trialStart) <= 3 * L + 20 && falseR <= 4; why = (t - trialStart) > 3 * L + 20 ? 1 : falseR > 4 ? 2 : 0; falseR = 0; } else { rew -= 0.2f; falseR++; } }
        if (t == pendAt) { open = 3; pendAt = -1; openings[p]++; }
        if (done1 < 0 && t - trialStart > 3 * L + 20 + 40) { done1 = 0; why = 3; falseR = 0; } // (a trial never ended: wrong, and a new one is counted from here)
        if (open > 0) { obs[OUT] = 1; open--; wasOpen = 1; } else wasOpen = 0;
        if (pendAt >= 0 && pendAt < t) pendAt = t; // (cannot happen: kept for safety)
      }
      if (done1 >= 0) { ring[tr % 10] = (uint8_t)done1; right[p] += done1; tr++; trialStart = t; int s = 0; for (int q = 0; q < 10; q++) s += ring[q]; if (tr >= 10 && s >= 8 && !met) { met = 1; ttc[p] = tr; }
        { const int isF = pd ? 1 : food; if (isF) { ringF[nfT++ % 10] = (uint8_t)done1; rF[p] += done1; nFd[p]++; } else { ringN[nnT++ % 10] = (uint8_t)done1; rN[p] += done1; nNo[p]++; } int sf = 0, sn = 0; for (int q = 0; q < 10; q++) { sf += ringF[q]; sn += ringN[q]; } const int okF = nfT >= 10 && sf >= 8, okN = !cf || (nnT >= 10 && sn >= 8);
          if (okF && !metF) { metF = 1; ttcF[p] = tr; } if (okF && okN && !metB) { metB = 1; ttcB[p] = tr; } stop = crit == 1 ? metF : crit == 2 ? metB : met;
          if (pd) lw[p][0][9 + why]++; /* pd: 9 right; 10 through the door too late; 11 too many wasted acts; 12 never through */
          if (!pd && keptAtTr[p] >= 0) { long *w = lw[p][tr - 1 < keptAtTr[p] + 15 ? 0 : 1]; w[8]++; w[9 + why]++; } } }
      if (bare) { b4sm_observe(m, obs, rew, act, NULL); if (m->set.sm && m->set.act) { int doA, holdA; const int c = rng_int(&ra, NA + 1); b4sm_plan(m, c == NA, &doA, &holdA); act = c == NA ? rng_int(&ra, NA) : c; if (doA >= 0) act = doA; else if (act == holdA) act = (act + 1 + rng_int(&ra, NA - 1)) % NA; } /* (act) random acts with the "test" output as one choice in four; an intervention is obeyed */ else act = rng_int(&ra, 3); }
      else { const float *a = b4sm_step(m, obs, rew, 0); act = a[1] > a[0] ? (a[2] > a[1] ? 2 : 1) : (a[2] > a[0] ? 2 : 0); hash += a[0] * 1.7 + a[1] + 0.3 * a[2]; }
      if (!bare && !pd && m->set.sm && keptAtTr[p] >= 0) { long *w = lw[p][tr < keptAtTr[p] + 15 ? 0 : 1]; int pulse = 0; for (int q = 0; q < m->set.S; q++) pulse |= m->x[NO + 2 * q + 1] > 0.5f; const int due = foodAt == t + 1 && food, reach = act == 1; // learn-why (s.12): does the core reach at the slot's pulse?
        w[7]++; if (due) { w[0]++; if (pulse) { w[1]++; w[2] += reach; } else w[3] += reach; } else if (pulse) { w[4]++; w[5] += reach; } else w[6] += reach; }
      if (m->set.sm && keptAtTr[p] < 0) { const int yo = b4sm_event(m, OUT, 1); for (int i = 0; i < m->set.C; i++) { const B4SMLink *l = &m->ln[i]; if (l->st != B4SM_KEPT || l->y != yo || l->d != L) continue; const int xok = pd ? l->x == b4sm_event_act(m, 2) : cf ? (l->x == b4sm_event(m, A, 1) && l->cc == CX && l->cdir == 1) || (l->x == b4sm_event(m, B, 1) && l->cc == CX && l->cdir == 0) : lfr ? l->x == b4sm_event(m, A, 1) || l->x == b4sm_event(m, B, 1) || l->x == b4sm_event(m, CX, 1) : l->x == b4sm_event(m, A, 1); if (xok) { keptAtTr[p] = tr; keptAtOpen[p] = openings[p]; keptSlot[p] = l->slot; break; } } }
      t++; }
    ntr[p] = tr; if (m->set.sm) { int used[16] = {0}; const int yo = b4sm_event(m, OUT, 1); for (int i = 0; i < m->set.C; i++) if (m->ln[i].st == B4SM_KEPT && m->ln[i].y == yo && m->ln[i].slot >= 0) { used[m->ln[i].slot] = 1; linksOut[p]++; } for (int s = 0; s < 16; s++) slotsOut[p] += used[s]; } }
  int nk = 0, badX = 0; if (m->set.sm) for (int i = 0; i < m->set.C; i++) { const B4SMLink *l = &m->ln[i]; if (l->st != B4SM_KEPT) continue; nk++; if (l->x == b4sm_event(m, perm[8], 1) || l->x == b4sm_event(m, perm[9], 1)) badX++;
    if (getenv("B4SM_LINKS")) printf("LINK x %d y %d d %d cc %d dir %d thr %.2f slot %d n %d h %d z %.1f r %.2f keptAt %ld sc %d mg %d co %d dup %.2f %.2f\n", l->x, l->y, l->d, l->cc, l->cdir, l->cthr, l->slot, l->n, l->h, l->z, l->r, l->keptAt, l->sc, l->mg, l->co, l->dup[0], l->dup[1]); }
  if (getenv("B4SM_LINKS") && m->set.sm) for (int i = 0; i < m->set.C; i++) { const B4SMLink *l = &m->ln[i]; if (l->st == B4SM_DEAD && l->dup[0] >= m->set.rx && l->dup[1] >= m->set.rx) printf("DUP x %d y %d d %d n %d h %d dup %.2f %.2f\n", l->x, l->y, l->d, l->n, l->h, l->dup[0], l->dup[1]); }
  if (getenv("B4SM_LINKS")) printf("ROLES A %d B %d CX %d OUT %d | A2 %d B2 %d CX2 %d OUT2 %d dis %d %d\n", perm[0], perm[1], perm[2], perm[3], perm[4], perm[5], perm[6], perm[7], perm[8], perm[9]);
  printf("SM %s %d %d a %d b %d acc1 %.3f acc2 %.3f trials %d %d thoughts %ld keptTr %d %d keptOpen %ld %ld slot %d %d nkept %d badX %d made %ld kept %ld dropped %ld undone %ld splits %ld surprises %ld explained %ld hash %.6g exps %ld expDone %ld af %d %d ab %d %d accF %.3f %.3f accN %.3f %.3f probed %ld redund %ld merged %ld slotsOut %d %d linksOut %d %d\n", world, L0, seed, ttc[0], ttc[1], ntr[0] ? (double)right[0] / ntr[0] : 0, ntr[1] ? (double)right[1] / ntr[1] : 0, ntr[0], ntr[1], t, keptAtTr[0], keptAtTr[1], keptAtOpen[0], keptAtOpen[1], keptSlot[0], keptSlot[1], nk, badX, m->made, m->kept, m->dropped, m->undone, m->splits, m->surprises, m->explained, hash, m->exps, m->expDone, ttcF[0], ttcF[1], ttcB[0], ttcB[1], nFd[0] ? (double)rF[0] / nFd[0] : 0, nFd[1] ? (double)rF[1] / nFd[1] : 0, nNo[0] ? (double)rN[0] / nNo[0] : 0, nNo[1] ? (double)rN[1] / nNo[1] : 0, m->probed, m->redund, m->merged, slotsOut[0], slotsOut[1], linksOut[0], linksOut[1]);
  if (lwOut && pd && m->set.sm) printf("XP by act %ld %ld %ld mean_quiet %.1f care_door %.2f care_dis %.2f %.2f\n", m->xByAct[0], m->xByAct[1], m->xByAct[2], m->exps ? (double)m->xDsum / (double)m->exps : 0., m->set.act ? m->care[b4sm_event(m, perm[3], 1)] : 0., m->set.act ? m->care[b4sm_event(m, perm[8], 1)] : 0., m->set.act ? m->care[b4sm_event(m, perm[9], 1)] : 0.);
  if (lwOut) for (int p = 0; p < 2; p++) for (int q = 0; q < 2; q++) { const long *w = lw[p][q]; printf("LW problem %d %s due %ld due_pulse %ld reach_due_pulse %ld reach_due_nopulse %ld empty_pulse %ld reach_empty %ld other_reach %ld thoughts %ld trials %ld right %ld nofood_reach_miss %ld false_reaches %ld reached_no_food %ld\n", p + 1, q ? "late" : "first15", w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], w[8], w[9], w[10], w[11], w[12]); }
  b4sm_free(m); return 0;
}
