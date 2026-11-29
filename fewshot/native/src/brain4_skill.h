// libbrain4's skill library (native/findings/brain_v4_skill.md; generic, beside the mind, off unless asked for). The user's rule:
// "after a thing of the same kind gets more reward, the skill is replaced with the new ability". A mind that learns by gradients
// chases what paid last; this keeps, within one life, what paid BEST, and gives it up only to something shown to be better.
//   A skill: a short run of acts (1 to len of them) that the mind itself made and that ended well. Nothing is given: an act is a
//            token (which option of its choices it took; for continuous outputs, which of 8 directions the first two point in).
//   A kind:  the situation a skill is for, told from what is sensed alone: a cluster of the senses (each in units of its own usual
//            spread; a new cluster where none is near, up to `kinds` of them; kinds=1: one kind for everything).
//            A run that is under way when the situation becomes another kind ends there.
//   Outcome: the mean of what was felt at each thought of the run, and what was felt over the hz thoughts after it, fading by
//            gam a thought (so a run of two is measured against a single act by what a thought of it brings).
// In each kind: one CHAMPION, CHALLENGERS, and a RESERVE.
//   - A run the mind made freely whose outcome was above what is usual there becomes a challenger (or counts as one more try of
//     the skill it repeats).
//   - A challenger takes the champion's place only when its mean outcome leads the champion's by more than marg (in units of
//     the outcomes' spread) plus z standard errors of the difference: never on one lucky reward. It is judged at every try from
//     its second; its spread leans on the kind's own until it has tries of its own, so where outcomes do not vary a lead is sure
//     after 2 tries and where they come by chance it takes many. One not ahead at all after `tries` tries, or not surely ahead
//     after 4 x tries, goes to the reserve (or is forgotten if it is no better than acting freely).
//   - The champion it beat is not deleted: it goes to the reserve with its record (the best its mean was). When the champion is
//     doubted or steps down (below), the reserve skills whose record leads it are tried again, the best record first and one at a
//     time, each once a sign (and any that has not been tried for long), with half the tries to show it; one that fails keeps
//     its record for the next sign.
//   - A champion whose last few outcomes fall far under its own record has its record set to those (it is doubted), and one that
//     is surely worse than what the mind does freely steps down, leaving the kind with none.
// What the mind does with it: at the start of each run the library says use the champion (a share of the runs that starts at
// `use` and rises toward `sure` as the champion holds; a new or doubted champion mostly watches the mind), try a challenger
// (tryp), or act freely (the rest; always some, so new challengers keep forming). A skill in use is driven into the
// mind's own act (b4_feed's drive), so the mind learns from what it did as from any act of its own: its usual learning goes on
// underneath, and what the library holds steady the mind comes to prefer by itself.
// THE GENERIC RULE (sel=1; the user: "more reward, more it tries that"). One rule for every task, from the world's own reward
// alone: each skill of a kind keeps the record of what it earned there (mean and spread over its latest `win` tries), and so
// does acting freely. At each run every one of them draws a value from what its record allows (its mean, as unsure as its tries
// are few: Thompson sampling) and the highest draw is done. So what paid more is tried more, what paid less still gets tries
// while its record is thin, and a newcomer takes over smoothly as its record overtakes: no crowning, no reserve, no thresholds
// (z, marg, tries, use, sure, hold, zd are not used). The champion and challengers above are this rule's hard limit. The skill
// with the best record is still called the champion, for looking at it.
// It is its own module: brain4.c and the kernel are not touched, a mind without it gives the same bits as before.
//   B4S *s = b4s_new(obs_dim, b4s_set_default(), seed);
//   each thought: const float *act = b4s_step(s, mind, obs, reward, done);     // in place of b4_step
// or, with any learner: tok = b4s_pick(s, obs, reward) (a token to do, or -1: do as you like); then b4s_took(s, the token done).
#ifndef BRAIN4_SKILL_H
#define BRAIN4_SKILL_H
#include <stdint.h>
#include <stdio.h>
#include "rng.h"
#include "brain4_shown.h"
#define B4S_LMAX 4
#define B4S_PEND 32
#define B4S_WHYN 16  // (frus) the failure explanations kept (the latest)
enum { B4S_NONE, B4S_CHAMP, B4S_CHAL, B4S_RES };   // a skill's standing
enum { B4S_FREE, B4S_USE, B4S_TRY };               // a run's kind: the mind's own, the champion's, a challenger's
typedef struct B4SSet {
  int kinds, slots, len, hz, tries, win, warm; // kinds: clusters at most (1: one kind) // slots: skills a kind (champion, challengers, reserve) // len: a skill's longest run // hz: thoughts after a run that still count in its outcome // tries: tries before a challenger is judged // win: a mean is over about this many of the latest tries // warm: thoughts before kinds are told apart
  float rad, gam, z, marg, use, tryp, zd, adm, sure, hold;      // rad: a new kind when the nearest is farther than this (mean squared distance in spreads) // z: standard errors a lead must exceed // zd: the same for doubting a champion by its latest tries // use, tryp: the share of runs given to the champion, to a challenger // sure: the champion's share of runs once it has held long (it rises from use toward this as the champion holds, and challengers are tried a quarter as often; a doubted champion starts again) // hold: the tries a champion must hold for its share to be half way from use to sure // adm: a free run becomes a challenger when its outcome is over the champion's mean by this many spreads
  uint32_t skip; int sel; float floor; float lead; /* lead (with sel; 0: off): a skill may drive only when its own tries' mean is over the mean of acting freely by this many standard errors of the difference (the mind's own runs that happen to be a skill's run count as its tries, so a record grows without driving) */ // sel 1: the generic rule in place of champion and challengers (below); floor: the share of runs it always leaves to the mind
  int need, base; float needZ;        // need 1: the library GROWS BY NEED. Only `base` kinds (16) are formed from the senses' distance, the coarse ones; the rest of `kinds` is room for finer kinds. A kind is split in two along one sense when, inside it, what its runs brought goes with that sense (for runs that begin with the same act, the correlation of the outcome with the sense, over needZ standard errors, 5): the same act brings different things in two parts of the kind. The two halves begin with the kind's records counted thin (4 tries at most) and the kind stays above them as the way in. When the room is full, the pair of halves worth least (meetings times their best skill's lead over acting freely; nothing if both hold the same best skill) is merged back into its kind
  float slpZ;                         // a kind is dreamt of only when its best skill leads acting freely there by this many standard errors (0: any lead)
  float slpW; int slpC;               // slpW: what a skill's lead (in spreads) counts for as the weight of its imitation asleep (1); slpC 1: asleep, a skill that brought less than acting freely is also made less likely
  float slp; int slpN;                // slpN: dreams a sleep (0: no sleep); slp: the sleep pressure at which it sleeps at the next end (0: only when b4s_sleep is called)
  float frus;                         // (with sel; 0: off) LEARN WHY IT FAILED. Relative frustration: each habit keeps its own usual rate of clear failures (an outcome over 1 spread under its record) and its recent rate; its trust (taken off its value in the draw and its lead) falls only when the recent rate is over the usual by more than 2 standard errors, by frus x half the excess. Evidence split: each habit keeps, per sense, sums over its paid uses and its failed uses; at a failure with 4 or more of each, if one sense's gap is over 2 standard errors the kind splits there (centres at the paid and the failed mean: 'works when X, not when Y'); otherwise the failure is counted as bad luck (b4s_count 32). Default 2 with the memory defaults.
  int shw, shk, shd; float shl, shc, shh, shs; /* shh, shs: what is stale (brain4_shown.h; 0: off) */  // WHAT WAS SHOWN (brain4_shown.h; shw 0: off). shw: entries kept of (the situation, the act shown to be right there), written at once by b4s_shown and read by likeness at every pick: an act it recalls is what the library says to do, before any skill. shk: the nearest entries that vote (1). shl: how sharply each sense is weighed by how well it told the right entry from the misleading one (0: all the same; the default). shc: a recall must be this sure (0: any). shd 1: an act another was seen to be paid for (b4s_saw) is written as shown, its trust what it was paid (1 at most)
  int who;                            // WHO DRIVES (0: off, the same bits as before). The library's own generic rule one level up: life goes in stretches of `who` thoughts and each stretch is lived one of two whole ways, the library driving as it does (way 0) or the mind alone (way 1: no habit is driven; the library still watches, so the mind's free runs go on forming habits and records). Each way keeps the record of what its stretches earned (the mean reward a thought; mean and spread over the latest `win` stretches); at each stretch's end both draw a value from what their record allows (Thompson sampling, as the skills of a kind do) and the higher draw lives the next stretch. Each way is lived twice first; the record of the way not lived counts for less with every stretch it waits (down to one try), so a way that was worse is tried again once the gap is no longer sure. Nothing is told from outside: a mind that already knows its task keeps its hands on it, a newborn whose habits are its skill lets them drive.
  // skip:                             // a bit a sense left out of the kind (senses that are outcomes, not the situation)
} B4SSet;
typedef struct B4SSkill { uint8_t st, len, fast, tok[B4S_LMAX]; float fr, fbar, fnow; int nP, nF, nu; /* (frus) fbar, fnow: its usual and its recent rate of clear failures; nP, nF: its paid and failed uses held as evidence; nu: its uses */ /* frustration (frus): in spreads, how far its latest outcomes fell short of what its record promised; it lowers its trust in the draw and fades with each outcome that meets the promise */ int n, judged, sign; float m, v, mf, rec; long uses, born, held, called; float om; int on; /* om, on: what it was seen to bring another, and how often (b4s_saw) */ } B4SSkill; // n, m, v: its tries, their mean and spread (the latest `win`) // mf: the mean of its latest `tries` // rec: its record (the best its mean was as the champion; after a failed return, what it then was) // held: its tries as the champion since it was crowned or last doubted // fast: back from the reserve, judged after half the tries
typedef struct B4SRun { int on, kind, skill, mode, len, pos, age; uint8_t tok[B4S_LMAX]; float G, w; } B4SRun;
typedef struct B4S {
  B4SSet s; int ni, nK, trace; Rng r; long t; // trace (B4S_TRACE set when it was made): every crowning, replacement, doubt and return on stderr
  float *mu, *var, *cen; long *kn;             // each sense's mean and spread; each kind's centre and how often it was met
  float *fm, *fv; long *fn; int *ep, *cal;                    // each kind: the mean and spread of the outcomes of the mind's free runs, and their number; ep: how often its champion was doubted or stepped down (signs that its world changed); cal: the sign at which a reserve skill was last called back
  B4SSkill *sk;                                // kinds x slots
  B4SRun pend[B4S_PEND]; int cur; B4SRun open[B4S_PEND]; int kNow; long nSaw, nSawFormed, nSawRuns; /* open: runs seen of another whose outcome is being summed; kNow: the kind at the last pick */              // runs whose outcome is still being summed; the run in hand (-1: none)
  float press; long nSleep, nDream; int *par, *kid, nRoot; float *gx, *gs; long nSplit, nMerge, nWhy, nWhySplit, nLuck; float *ws; long *wb; /* (frus) each habit's sums over the senses for its paid uses and its failed uses (x, x squared), and which habit they belong to */ struct B4SWhy { long t; int kind, tok, sense, ok, kinds; float tv, thr; int sign; } why[B4S_WHYN]; int nWhyLog; /* the log of the failure explanations: each time a champion failed and the kind was asked why (ok 1: split along sense, paid where it is above (sign 1) or below (-1) thr; 0: no sense explained it) */ /* (need) each kind: the kind it is a half of (-1: a coarse kind; -2: an empty place), whether it has halves; gx: the senses each pending run began on; gs: each kind's sums for the split, for each first act apart (ni each of the sense's offset, offset x outcome, offset squared; then runs, outcome, outcome squared) */ /* (sleep) the pressure gathered since the last sleep; sleeps and dreams so far */
  B4W *shw; float *sawx; int sawtok; long nShownDriven; // (shw) the memory of what was shown; (shd) where another was last seen to act, and its act; picks answered by what was shown
  int nx;                                      // the senses given (the same as ni; kept for callers that check a library's size)
  int whoM; long whoT; double whoG; float wm[2], wv[2], wn[2]; long wc[2], nWhoSw, nWhoT[2]; /* (who) the way of the stretch being lived (0: the library drives, 1: the mind alone), its thoughts and reward so far; each way's record (mean, spread, tries it counts for); stretches lived each way, changes of way, thoughts lived each way */
  long nCut, nUse, nTry, nFree, nDriven, nSwitch, nCrown, nDemote, nReturn, nFormed, nDoubt, nRetired; // runs of each kind; thoughts driven; a champion replaced by a challenger; a champion where there was none; a champion stepped down; a reserve skill called back; challengers formed; champions doubted; challengers sent to the reserve or forgotten
} B4S;
B4SSet b4s_set_default(void);
int b4s_set_parse(B4SSet *s, const char *text);     // "kinds=1,len=2,tries=8,..."; 0 on a key it does not know, or on a setting removed in the 2026-11-25 cleanup at a value other than the one it always had
B4S *b4s_new(int obs_dim, B4SSet set, uint32_t seed);
B4S *b4s_create(int obs_dim, const char *settings, uint32_t seed); // the same from text over the defaults (NULL or "": the defaults); NULL on a key it does not know
void b4s_free(B4S *s);
int b4s_save(const B4S *s, const char *path);        // the whole library (settings, kinds, every record, runs under way, its own chance) to a file; 1 if written. For a next life that begins with what this one held.
B4S *b4s_load(const char *path);                    // NULL if it cannot be read; a life that goes on from a loaded library gives the same bits as one never saved (same machine and build)
void b4s_reset(B4S *s);                             // a new life: everything forgotten
// One thought, for any learner. b4s_pick: obs is what is sensed now, reward what the last act brought; returns the token to do
// (0 or more), or -1: act freely. b4s_took: the token that was done (the same, or the mind's own). b4s_end: an episode ended with
// this last reward (runs still open are closed with what they have).
int b4s_pick(B4S *s, const float *obs, float reward);
void b4s_took(B4S *s, int tok);
void b4s_end(B4S *s, float reward);
// With a libbrain4 mind (brain4.h): one thought of the mind with the library beside it, in place of b4_step. A mind with choices:
// the token is which option of each choice (all of them together). A mind of continuous outputs: which of 8 directions its
// first two outputs point in (and whether the third is over 0); the rest of the act stays the mind's own.
// LEARNING FROM OTHERS, through the senses alone (nothing of another's mind is read). Each thought, for any other that can be
// sensed (an opponent, a partner, a demonstrator, another creature): tok is the act it was seen to begin, told as one of MY OWN
// acts (the caller maps what it sees onto its own acts; -1: nothing I could do, or nothing seen), reward what its last act was
// seen to bring IT, in my reward's units; obs the situation IT was in if the caller can tell (else NULL: mine now). The runs it
// made (1 to len acts) get outcomes as my own do. A seen run that ended well for it becomes a skill of mine with a seen record
// and no tries; a seen outcome of a skill I have, good or bad, moves its seen record. The seen record counts in a skill's draw
// (the generic rule) as half a try each, 8 at most: what worked for others is tried more, what hurt them less, and my
// own tries confirm or drop it. b4s_other: a no-op, kept for its callers (ok, skills as answers to the other's acts, was removed in the 2026-11-25 cleanup).
void b4s_saw(B4S *s, const float *obs, int tok, float reward);
void b4s_other(B4S *s, int tok);
// LEARNING FROM WHAT IS SHOWN (shw over 0). The right act for a situation was revealed (a label after a guess, a correction, a
// teacher's answer), told as one of my own acts: it is written at once and read by likeness from the next pick on (brain4_shown.h).
// obs: the situation it is right for (NULL: the one of my last pick). sure: 1, or less for a showing that may be wrong.
// b4s_forget: a new problem in the same life: everything as b4s_reset, but what the shown memory learned about telling
// situations apart (its senses' weights) is kept.
void b4s_shown(B4S *s, const float *obs, int tok, float sure);
void b4s_forget(B4S *s);
struct B4;
void b4s_surprise(B4S *s, float err);              // a no-op, kept for its callers (alarm, its only reader, was removed in the 2026-11-25 cleanup)
void b4s_state(B4S *s, const float *h, int nh);     // a no-op, kept for its callers (the memory-trained key that read the mind's working state was removed in the 2026-11-25 cleanup)
const float *b4s_step(B4S *s, struct B4 *b, const float *obs, float reward, int done);
int b4s_sleep(B4S *s, struct B4 *b);                // a sleep now (slpN dreams from the library into the mind's weights; brain4_skill.c); returns the dreams dreamt. Call it at a safe pause (after an end).
int b4s_token(const struct B4 *b);                  // the token of the act the mind just made
uint32_t b4s_drive(const struct B4 *b, int tok, double *val); // a token as b4_feed's drive (val: 32 places; the mask is 0 for -1): for callers that feed the mind themselves
// Looking at it. b4s_champion: the champion of a kind (NULL: none). b4s_print: every kind's skills and the counts, a line each.
int b4s_kinds(const B4S *s);
const B4SSkill *b4s_champion(const B4S *s, int kind);
void b4s_print(const B4S *s, FILE *f);
int b4s_why_text(const B4S *s, char *buf, int n); // the latest failure explanations as text, one line each: "t 1234 kind 3 act 5: paid when sense 7 is above 0.42 (t 4.1), split" or "...: no sense told why"
int b4s_describe(const B4S *s, char *buf, int n);   // every kind's champion as text, "kind:tok-tok(mean,tries held) ..."
long b4s_count(const B4S *s, int which);            // 0 use runs, 1 try runs, 2 free runs, 3 thoughts driven, 4 switches, 5 crowned, 6 demoted, 7 returned, 8 formed, 9 doubted, 10 retired, 11 thoughts, 12 kinds, 13 runs cut short because the kind changed, 14 seen runs settled, 15 skills formed from seen runs, 16 runs done of a skill that has a seen record, 17 to 23 0 (fingerprints, grow, abs, hyp: removed in the 2026-11-25 cleanup), 24 sleeps, 25 dreams, 26 the sleep pressure now, 27 kinds split (need), 28 pairs merged back, 29 kinds in use now (those with no halves), 30 failures asked why, 31 of those split, 32 bad luck (frus), 33 to 36 0 (the memory-trained key, removed in the 2026-11-25 cleanup); 40 picks answered by what was shown, 41 shown entries written, 42 recalls then shown wrong, 43 of those sharpened, 44 entries doubted; (who) 45 stretches the library drove, 46 stretches of the mind alone, 47 changes of way, 48 thoughts of the mind alone, 49 the way now, 50 and 51 each way's mean x 1000; 52 to 55 0 (alarm, home: removed in the 2026-11-25 cleanup)
#endif
