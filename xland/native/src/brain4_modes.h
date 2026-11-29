// libbrain4's mode arbiter (native/findings/brain_v4_modes.md): not every situation needs the same kind of thinking. One learner holds
// a habit (a v4 brain, brain4.h: one pass, cheap) and a planner (brain4_plan.h: a learned model searched before acting, dear, and
// dearer still to teach), and for each kind of situation it is in (the pattern its recognition has in charge, B4Set rec; one
// situation without it) it learns which of them pays. A mode holds for a block of thoughts; a block's felt reward a thought is booked
// to the mode that acted and the situation it was in. Three modes:
//   sleep:  the habit acts; the planner only follows the life (its state and its memory), it does not learn. Near plain v4's cost.
//   invest: the habit acts; the planner learns on trial (its allowance, tries), every (its every x bg) thoughts.
//   plan:   the planner acts (search; cheap beside its learning) and the habit learns from the planner's acts as if they were its
//           own. The planner learns at its usual rate only while planning pays (its blocks bring more than the habit's by more
//           than cost); else on trial while the allowance lasts; else not at all (a model already learned is used for nothing).
// The choice (Daw, Niv & Dayan 2005, with a price on compute): the planner is tried where its model is reliable (it predicts what acts
// bring better than the running mean does) or the habit is uncertain (its value's error is large against the reward's spread), kept
// where its blocks have brought more than the habit's, and taught at full rate only where that gain is more than the price.
// Nothing of any game is in it. On the CPU, one thread a learner, the same bits for the same seed and inputs.
//   B4M *m = b4m_create(obs_dim, act_dim, "ex=4,rec=1" or NULL, "rh=1,K=8,depth=2" or NULL, "cost=0.5" or NULL, seed);
//   const float *act = b4m_step(m, obs, reward_for_the_last_act, done);
#ifndef GOD_BRAIN4_MODES_H
#define GOD_BRAIN4_MODES_H
#include "brain4.h"
#include "brain4_plan.h"
typedef struct B4MSet {
  int blk;      // thoughts a mode holds for before it is judged again
  int bg;       // on trial: one planner learning step every (the planner's every x bg) thoughts; 0: no trial
  int drive;    // 1: while the planner acts, the habit learns from those acts as its own
  int force;    // 0: the arbiter; 1: always sleep (plain v4, bit for bit); 2: always plan; 3: always invest; 4: plan and invest blocks in turn (a probe)
  int gate;     // 1: the planner's benefit of the doubt is scaled by its model's reliability or the habit's uncertainty (the larger); 0: by nothing (blocks' rewards alone decide)
  float cost;   // the price of a planner taught at its usual rate, in spreads of a block's reward a thought: planning must bring that much more
  float ucb;    // the benefit of the doubt a mode little tried is given, in the same spreads
  float fade;   // how much of a mode's count of blocks is kept each block (old blocks count less: problems change)
  float rate;   // the step of the running errors (the model's, the habit's, the mean's)
  float pat;    // (not used)
  float noise;  // how widely the habit's acts are drawn
  int think;    // "reasoning", a cheap one (b4p_think): when the search's best candidate leads the next by less than margin of the candidates' whole range, it searches again with new candidates, up to so many more times (0: never)
  float margin;
  float costA;  // the price of letting the planner act (its search), in the same spreads: its blocks must have brought that much more than the habit's, doubt included
  float gmin;   // the planner is only taught on trial while the doubt (its model's reliability or the habit's uncertainty, the larger) is above this
  float fade2;  // how much of the trial allowance spent is still counted a block later (it comes back slowly)
  int tries;    // the trial allowance: so many planner learning steps are granted before planning has shown that it pays
  int warm;     // the planner does not act before it has learned so many steps
  int first;    // where its acts steer its senses (cmin), the planner acts and learns at its usual rate from the start, for its first so many learning steps (0: never); the blocks decide after
  float cmin;   // "its acts steer its senses": the best squared correlation of an act with a sense's change by the next thought is above this
  float stale;  // planner learning steps (made while the habit acts) after which what its old blocks brought counts for about a third (0: for ever)
  int thin;     // where planning pays and what its blocks bring has stopped changing (flat), the planner learns only every thin-th time (0 or 1: always at its usual rate). A fall or a rise in what its blocks bring gives the usual rate back
  float flat;   // "stopped changing": the planner's last few blocks here are within so many spreads of its last few dozen
  float settle; // and settled: the spread of a block's reward is under so many times what planning brings here over the habit (0: not asked). A slow climb (still learning) is noisy beside its gain; a skill at its ceiling is not
  int pair;     // 0: a situation's account compares what the habit's blocks and the planner's blocks brought, whenever each was (as first built). W > 0: only blocks near in time are compared: a planner's block against the habit's blocks of the same visit to the situation, no more than W blocks before (or the next one after); the account keeps the mean of those differences. Where the planner acts, the habit is given a block every W to keep the comparison fresh. For situations that hold more than one problem (the reward's level changes with the problem; a level kept from another problem says nothing)
  int wblk;     // ways of living (b4m_ways), judged in blocks of so many thoughts (0: the default, 256)
  int wN;       // a situation's first so many compared pairs of blocks are made by taking the two ways in turn
  int wP, wPmax; // after that the way that brought more is lived, and the other is given one block every wP blocks, twice as rarely each time it loses again (up to wPmax), and every wP again when the better way changes
  int wfast;    // the fast links under two ways: 0 shared (as first built); 1 each way its own (kept apart, swapped with the way); 2 shared, and a block of the second way that brought less than the first way's block before it is undone in the fast links (they are set back to what they were when it began)
  int ctlsit;   // 1: "its acts steer its senses" is measured anew in each situation (it starts again when the situation changes), so that the first word is not given to the planner in a situation for what was true in the last
  float wctl;   // ways of living, a first word before any block is compared (0: none): the second way is taken to be the wider one, for where its acts steer its senses (a body in a place). In a situation where they do not (the measure of cmin, here under wctl), the opening turns (wN) are not taken: the first way is lived, and the second is given one block every wPmax blocks; once wN pairs have been compared there the account decides as usual
} B4MSet;
typedef struct B4M B4M;
B4MSet b4m_set_default(void);
int b4m_set_parse(B4MSet *s, const char *text); // "blk=64,cost=0.5,..."; 0 on a key it doesn't know
B4M *b4m_new(B4Set v4, B4PSet plan, B4MSet s, uint32_t seed);
B4M *b4m_adopt(B4 *habit, B4PSet plan, B4MSet s, uint32_t seed); // the arbiter over a mind that is already there (a pretrained one, loaded and retuned by the caller) as its habit; the habit is the arbiter's from here (b4m_free frees it). The planner is newborn
B4M *b4m_create(int obs_dim, int act_dim, const char *v4_settings, const char *plan_settings, const char *mode_settings, uint32_t seed);
void b4m_free(B4M *m);
const float *b4m_step(B4M *m, const float *obs, float reward, int done);
void b4m_drive(B4M *m, uint32_t mask, const double *val); // before b4m_step: the outputs in mask are driven to val (32 places) at the next thought while the habit acts, and it learns from them as its own (as b4_feed's drive); mask 0: none. It holds for one thought. Never called: every bit as before
// Genes (0 to 1; 0.5 leaves a setting as it is): the price, the benefit of the doubt, the block, the background rate.
enum { B4MG_COST, B4MG_UCB, B4MG_BLK, B4MG_BG, B4MG_N };
B4MSet b4m_genes(B4MSet s, const float *g);
// What it has spent and how it stands. 0-2: thoughts so far in sleep, invest, plan; 3: the planner's learning steps; 4: the planner's
// multiply-adds; 5, 6: thread seconds in the habit, in the planner; 7: the habit's uncertainty; 8: the model's unreliability;
// 9: the mode it is in (0 sleep, 1 invest, 2 plan); 10: changes of mode; 11: the habit's multiply-adds (an estimate from its sizes);
// 12: extra searches ("reasoning"); 13: thoughts that searched. 14-16: the reward felt so far for acts made in sleep, invest, plan. 17: how far its acts steer its senses (0 to 1).
double b4m_stat(const B4M *m, int which);
void b4m_trace(B4M *m, void *file); // a line for each block judged (a FILE *, or NULL for none): the situation, the mode that acted and what its block brought, the mode chosen, and the account the choice was made from
// Ways of living: how hard and how loosely to think, chosen by situation. A habit (above all a pretrained one, its slow weights
// frozen) can be lived with different learning settings (how fast its fast links learn and fade, how widely it explores, ...), and
// which settings are best differs from one kind of problem to another. b4m_ways gives the arbiter a second way (settings as text,
// as for b4_retune, read over the settings the habit has when it is called; the settings it has are the first way). The arbiter
// then lives in blocks (B4MSet wblk) of one way or the other, keeps for each situation (B4Set sit; one account without) the mean
// difference in what blocks next to each other in time brought under the two ways, lives the better one and tries the other more
// and more rarely. Nothing is scored and no problem is named; it costs no compute. Returns 0 on a setting it does not know.
// b4m_stat 20: thoughts lived the second way; 21: changes of way; 22: blocks of the second way undone (wfast=2). 23-25 (b4m_epi): thoughts a recalled
// act was made, moments stored, moments merged into a stored one.
int b4m_ways(B4M *m, const B4Set *over, const char *second_way); // over: the settings the second way's text is read over (NULL: the habit's own now; its sizes are kept either way)
// An episodic memory beside the habit (brain4_epi.h; settings as text, NULL: the defaults): where it recalls an act that brought more
// than is usual, that act is made and the habit learns from it as its own. Without it (never called) nothing changes, to the last bit.
int b4m_epi(B4M *m, const char *settings); struct B4E *b4m_store(B4M *m);
B4 *b4m_habit(B4M *m); B4P *b4m_planner(B4M *m);
#endif
