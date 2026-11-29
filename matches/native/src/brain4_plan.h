// libbrain4's planner (native/findings/brain_v4_plan.md): a learner that builds a latent model of its world from its own life and
// learns to act inside it (Dreamer's recipe: Hafner et al. 2019-2023), with search over the model at decision time. Nothing of any
// game is in it. It stands beside the v4 kernel (brain4_kern.h), on the CPU, one thread a learner, every sum in a fixed order: the
// same seed and the same inputs give the same bits. Its step has b4_step's shape.
//   B4P *p = b4p_create(obs_dim, act_dim, "H=64,every=2" or NULL, seed);
//   const float *act = b4p_step(p, obs, reward_for_the_last_act, done);   // act_dim numbers in -1..1 (NULL after done)
#ifndef GOD_BRAIN4_PLAN_H
#define GOD_BRAIN4_PLAN_H
#include <stdint.h>
typedef struct B4PSet {
  int ni, na;                 // senses and acts
  int H, Z, M;                // the model's recurrent state, its drawn latent, and every head's hidden layer
  int B, L, hor, every, buf;  // a learning step: B stretches of L remembered steps, each state imagined hor steps on; one every so many lived steps; how many steps it remembers
  int K, depth;               // search when it acts: K candidate acts (1 or less: none), each followed depth steps in the model, the value at the leaf
  float lr, lrA, lrC;         // the steps of the model, the actor and the critic
  float gamma, lam, ent;      // discount, the returns' trace, the weight of keeping its acts open
  float smin, smax;           // the bounds of its acts' spread
  float klD, klR, freeb;      // the two sides of the model's KL and the nats it is let off
  float recent;               // the share of remembered stretches taken from its latest steps (problems change; old steps teach the old rule)
  float slow, clip;           // how fast the slow critic follows; the largest gradient norm of a step
  float tK, tW;               // search as teacher: tK candidate acts tried from each imagined start (0: none), and the weight of drawing the actor to the best
  float sW;                   // how widely search's other candidates are drawn round the actor's mean
  int start;                  // lived steps before it first learns
  int rh;                     // 1: the reward is read from the model's recurrent state alone (what it did and what came before), not from the latent drawn after the reward was already felt; 2: from the state before and the act, side by side
} B4PSet;
typedef struct B4P B4P;
B4PSet b4p_set_for(int ni, int na);
int b4p_set_parse(B4PSet *s, const char *text); // "H=64,every=2,..."; 0 on a key it doesn't know
B4P *b4p_new(B4PSet s, uint32_t seed);
B4P *b4p_create(int obs_dim, int act_dim, const char *settings, uint32_t seed);
void b4p_free(B4P *p);
const float *b4p_step(B4P *p, const float *obs, float reward, int done);
void b4p_blend(B4P **list, int n);   // many lives, one learner: every weight and Adam moment set to its mean over the n
void b4p_new_problem(B4P *p);        // forget what it remembers of its life (its replay and its state); its weights stay
void b4p_freeze(B4P *p, int on);     // 1: it stops learning (its state still follows its life)
// The step in parts, for a caller that decides when it acts and when it learns (brain4_modes.h). act 0: another acts (it only follows
// its life; then tell it what was done with b4p_set_act before its next step), 1: its actor's own draw, 2: with search (K, depth).
// lrn 0: no learning step now, 1: one now, -1: by its own setting (every). b4p_step is b4p_step_ctl(..., 2, -1).
const float *b4p_step_ctl(B4P *p, const float *obs, float reward, int done, int act, int lrn);
void b4p_set_act(B4P *p, const float *act);
void b4p_think(B4P *p, int n, float margin); // when its search's best candidate leads the next by less than margin of the candidates' whole range, it searches again with new candidates (the best so far kept), up to n more times (0: never, as before)
double b4p_thinks(const B4P *p, int which); // 0: such extra searches so far; 1: thoughts that searched
double b4p_flops(const B4P *p);      // the multiply-adds through its weights so far (its compute, the same on any machine)
float b4p_stat(const B4P *p, int which); // 0: the model's last loss; 1: its KL; 2: the returns' spread; 3: its last value; 4: learning steps; 5: the model's error on the reward alone
float b4p_expect(B4P *p, const float *act); // the reward its model expects next if it did this now (the model's mean; its state is not touched)
double b4p_gradcheck(uint32_t seed); // the worst relative error of the model's gradients against differences (a test)
#endif
