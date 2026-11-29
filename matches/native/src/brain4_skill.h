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
// FPP 3 (section 18's next step): the worlds are not asked against records that adapt. Each kind holds one remembered world as
// the present one, frozen. Every outcome is asked of it and of the older worlds: an older world that tells the latest 16 or more
// outcomes surely better than the present one is put back and becomes the present one. At each look (snap runs): if the present
// records tell the outcomes no better than the present world, that world is renewed; if they tell them surely better, the world
// has changed and the records go to a new place, which becomes the present one; between the two nothing is written.
// It is its own module: brain4.c and the kernel are not touched, a mind without it gives the same bits as before.
//   B4S *s = b4s_new(obs_dim, b4s_set_default(), seed);
//   each thought: const float *act = b4s_step(s, mind, obs, reward, done);     // in place of b4_step
// or, with any learner: tok = b4s_pick(s, obs, reward) (a token to do, or -1: do as you like); then b4s_took(s, the token done).
#ifndef BRAIN4_SKILL_H
#define BRAIN4_SKILL_H
#include <stdint.h>
#include <stdio.h>
#include "rng.h"
#define B4S_LMAX 4
#define B4S_PEND 32
#define B4S_FPS 16
#define B4S_FPT 32   // (fpp) first acts told apart in a profile (tokens over this share the last place)
// FINGERPRINTS (fp over 0, with the generic rule; the user: "the old best can be a fingerprint that it tries to find by breaking the
// problem as well"). A fingerprint is of what HAPPENED, not of what is sensed: a kind's records (what each of its skills, and
// acting freely, brought) as they stood while they told its outcomes well: a remembered world. At every outcome each remembered
// world, of this kind AND of every other, is asked how well it would have told it, against the present records. One that tells
// the latest outcomes clearly better is put back: all its records at once, so the old best is tried at the next run, before
// it has been met again by chance. A world of another kind that fits is put back the same way: a part of a new problem that
// behaves as a part met before gets that part's skills (the problem is broken by kinds; nothing is chained).
typedef struct B4SWorld { int used, kind, ns; long at; float fm, fv; uint8_t len[B4S_FPS], tok[B4S_FPS][B4S_LMAX]; float m[B4S_FPS], v[B4S_FPS]; int n[B4S_FPS]; float pm[B4S_FPT]; int pn[B4S_FPT]; float e0; /* pm, pn: (fpp) what each first act brought there, and over how many; e0: (fpp 3) how well the records told the outcomes when it was kept */ } B4SWorld;
enum { B4S_NONE, B4S_CHAMP, B4S_CHAL, B4S_RES };   // a skill's standing
enum { B4S_FREE, B4S_USE, B4S_TRY };               // a run's kind: the mind's own, the champion's, a challenger's
typedef struct B4SSet {
  int kinds, slots, len, hz, tries, win, warm; // kinds: clusters at most (1: one kind) // slots: skills a kind (champion, challengers, reserve) // len: a skill's longest run // hz: thoughts after a run that still count in its outcome // tries: tries before a challenger is judged // win: a mean is over about this many of the latest tries // warm: thoughts before kinds are told apart
  float rad, gam, z, marg, use, tryp, zd, adm, sure, hold;      // rad: a new kind when the nearest is farther than this (mean squared distance in spreads) // z: standard errors a lead must exceed // zd: the same for doubting a champion by its latest tries // use, tryp: the share of runs given to the champion, to a challenger // sure: the champion's share of runs once it has held long (it rises from use toward this as the champion holds, and challengers are tried a quarter as often; a doubted champion starts again) // hold: the tries a champion must hold for its share to be half way from use to sure // adm: a free run becomes a challenger when its outcome is over the champion's mean by this many spreads
  uint32_t skip; int sel; float floor; float obsw; int obsn, ok; int fp, snap; float fpz; int fpp; float lead; int grow, abs; float hyp; /* (the three from the human-learning research, with sel; all off by default) grow 1: chunks that grow: two skills of a kind done one after the other whose joint outcome is over the best record there become one longer skill (B4S_LMAX acts at most), judged like any other; abs 1: abstraction from two successes: a run that is the best in two kinds is kept once more as a skill for every kind and offered in each kind when it is first met (with a seen record: obsn seen tries of its mean); hyp z: a sure skill's failure weighs more: a skill of 2 x tries tries or more whose latest `tries` are under its mean by z standard errors has its record set to those */ /* lead (with sel; 0: off): a skill may drive only when its own tries' mean is over the mean of acting freely by this many standard errors of the difference (the mind's own runs that happen to be a skill's run count as its tries, so a record grows without driving) */ /* fpp 1: the worlds are asked on what every first act brought (a profile by first token), not on the kept skills only */ // (fingerprints, below) fp: worlds remembered a kind (0: off); snap: runs of a kind between looks at whether its records are worth remembering (128); fpz: a remembered world is put back when it tells the latest outcomes better than the present records by this many standard errors of that lead (3), over its latest 16 or more outcomes
  // (learning from others, b4s_saw) obsw: what a seen try counts for beside an own one (0.5); obsn: the seen tries a skill's seen record is over at most (8) // ok 1: the kind is what the other was last seen to do (b4s_other; kinds must be over the number of tokens), so skills are answers to the other's acts // sel 1: the generic rule in place of champion and challengers (below); floor: the share of runs it always leaves to the mind
  int need, base; float needZ;        // need 1: the library GROWS BY NEED. Only `base` kinds (16) are formed from the senses' distance, the coarse ones; the rest of `kinds` is room for finer kinds. A kind is split in two along one sense when, inside it, what its runs brought goes with that sense (for runs that begin with the same act, the correlation of the outcome with the sense, over needZ standard errors, 5): the same act brings different things in two parts of the kind. The two halves begin with the kind's records counted thin (inh tries, 4 if unset) and the kind stays above them as the way in. When the room is full, the pair of halves worth least (meetings times their best skill's lead over acting freely; nothing if both hold the same best skill) is merged back into its kind
  float slpZ;                         // a kind is dreamt of only when its best skill leads acting freely there by this many standard errors (0: any lead)
  float slpW; int slpC;               // slpW: what a skill's lead (in spreads) counts for as the weight of its imitation asleep (1); slpC 1: asleep, a skill that brought less than acting freely is also made less likely
  float slp; int slpN;                // slpN: dreams a sleep (0: no sleep); slp: the sleep pressure at which it sleeps at the next end (0: only when b4s_sleep is called)
  int inh;                            // (0: off) a new kind inherits the nearest kind's skills and free record, each counted as at most inh tries: with kinds set high the library grows by need all its existence (native/findings/brain_v4_stack.md)
  // skip:                             // a bit a sense left out of the kind (senses that are outcomes, not the situation)
} B4SSet;
typedef struct B4SSkill { uint8_t st, len, fast, tok[B4S_LMAX]; int n, judged, sign; float m, v, mf, rec; long uses, born, held, called; float om; int on; /* om, on: what it was seen to bring another, and how often (b4s_saw) */ } B4SSkill; // n, m, v: its tries, their mean and spread (the latest `win`) // mf: the mean of its latest `tries` // rec: its record (the best its mean was as the champion; after a failed return, what it then was) // held: its tries as the champion since it was crowned or last doubted // fast: back from the reserve, judged after half the tries
typedef struct B4SRun { int on, kind, skill, mode, len, pos, age; uint8_t tok[B4S_LMAX]; float G, w; float Ga, pGa; uint8_t plen, ptok[B4S_LMAX]; /* (grow) Ga: the part of G felt during its own acts; plen, ptok, pGa: the run of the same kind that ended as this one began, and what was felt during it */ } B4SRun;
typedef struct B4S {
  B4SSet s; int ni, nK, trace; Rng r; long t; // trace (B4S_TRACE set when it was made): every crowning, replacement, doubt and return on stderr
  float *mu, *var, *cen; long *kn;             // each sense's mean and spread; each kind's centre and how often it was met
  float *fm, *fv; long *fn; int *ep, *cal;                    // each kind: the mean and spread of the outcomes of the mind's free runs, and their number; ep: how often its champion was doubted or stepped down (signs that its world changed); cal: the sign at which a reserve skill was last called back
  B4SSkill *sk;                                // kinds x slots
  B4SRun pend[B4S_PEND]; int cur; B4SRun open[B4S_PEND]; int kNow, otok, mytok; long nSaw, nSawFormed, nSawRuns; B4SWorld *wd; float *fE, *fV, *fEl; int *fC, *fcool; long *fpn; long nKept, nBack, nBackOther; float *pm; int *pn; /* (fpp) kinds x B4S_FPT: the mean outcome of the runs that began with each act, the latest 32, and how many */ /* wd: kinds x fp remembered worlds; fE, fC: for a kind and a world, how much better (under 0) the world told the kind's latest outcomes than the present records, and over how many; fEl: how well the present records tell them; nKept, nBack, nBackOther: worlds remembered, put back, put back from another kind */ /* open: runs seen of another whose outcome is being summed; kNow: the kind at the last pick; otok, mytok: the other's last act seen, my own last */              // runs whose outcome is still being summed; the run in hand (-1: none)
  int *cw, *lC; float *lE, *lV; /* (fpp 3) each kind: the remembered world held to be the present one (-1: none), and the lead of the present records over it on the latest outcomes */ struct { uint8_t len, tok[B4S_LMAX]; float m; } gen[8]; int nGen; long nJoin, nGenOff, nHyp; float press; long nSleep, nDream; int *par, *kid, nRoot; float *gx, *gs; long nSplit, nMerge; /* (need) each kind: the kind it is a half of (-1: a coarse kind; -2: an empty place), whether it has halves; gx: the senses each pending run began on; gs: each kind's sums for the split, for each first act apart (ni each of the sense's offset, offset x outcome, offset squared; then runs, outcome, outcome squared) */ /* (sleep) the pressure gathered since the last sleep; sleeps and dreams so far */ /* (abs) the skills for every kind; counts: skills joined, general skills offered to a kind, sure records reset */
  long nCut, nUse, nTry, nFree, nDriven, nSwitch, nCrown, nDemote, nReturn, nFormed, nDoubt, nRetired; // runs of each kind; thoughts driven; a champion replaced by a challenger; a champion where there was none; a champion stepped down; a reserve skill called back; challengers formed; champions doubted; challengers sent to the reserve or forgotten
} B4S;
B4SSet b4s_set_default(void);
int b4s_set_parse(B4SSet *s, const char *text);     // "kinds=1,len=2,tries=8,..."; 0 on a key it does not know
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
// (the generic rule) as obsw of a try each, obsn at most: what worked for others is tried more, what hurt them less, and my
// own tries confirm or drop it. b4s_other: the other's last act alone, for ok=1 (skills as answers to the other's acts).
void b4s_saw(B4S *s, const float *obs, int tok, float reward);
void b4s_other(B4S *s, int tok);
struct B4;
const float *b4s_step(B4S *s, struct B4 *b, const float *obs, float reward, int done);
int b4s_sleep(B4S *s, struct B4 *b);                // a sleep now (slpN dreams from the library into the mind's weights; brain4_skill.c); returns the dreams dreamt. Call it at a safe pause (after an end).
int b4s_token(const struct B4 *b);                  // the token of the act the mind just made
uint32_t b4s_drive(const struct B4 *b, int tok, double *val); // a token as b4_feed's drive (val: 32 places; the mask is 0 for -1): for callers that feed the mind themselves
// Looking at it. b4s_champion: the champion of a kind (NULL: none). b4s_print: every kind's skills and the counts, a line each.
int b4s_kinds(const B4S *s);
const B4SSkill *b4s_champion(const B4S *s, int kind);
void b4s_print(const B4S *s, FILE *f);
int b4s_describe(const B4S *s, char *buf, int n);   // every kind's champion as text, "kind:tok-tok(mean,tries held) ..."
long b4s_count(const B4S *s, int which);            // 0 use runs, 1 try runs, 2 free runs, 3 thoughts driven, 4 switches, 5 crowned, 6 demoted, 7 returned, 8 formed, 9 doubted, 10 retired, 11 thoughts, 12 kinds, 13 runs cut short because the kind changed, 14 seen runs settled, 15 skills formed from seen runs, 16 runs done of a skill that has a seen record, 17 worlds remembered, 18 put back, 19 put back from another kind, 20 skills joined (grow), 21 skills for every kind (abs), 22 of those offered to a kind, 23 sure records reset (hyp), 24 sleeps, 25 dreams, 26 the sleep pressure now, 27 kinds split (need), 28 pairs merged back, 29 kinds in use now (those with no halves)
#endif
