// libbrain4's thinking ticks (native/findings/brain_think.md): an inner channel and time to think, beside the mind and learned by
// it like anything else it does. The mind is made with M more senses and M + 1 more outputs than the world has. Each thought it
// writes M numbers (its inner outputs) and reads them back as senses at its next thought (inner speech: Vygotsky 1934; Alderson-Day
// & Fernyhough 2015), and its last output says whether it wants to think on: over thr, and fewer than K thoughts into this pause,
// the world waits (the world is not stepped, the mind is given the same senses again with its own new inner ones, and what it
// feels for that thought is -cost), so that it thinks only where thinking pays for the time and the cost (pondering: Graves 2016).
// One more sense says how far into a pause it is (0 when what it senses is new). Nothing is added to what it learns from: the
// inner outputs and the wish to think on are outputs like the others, explored and credited by the same rule. Nothing of any game
// or task is in it; a mind made without it is not touched (this file is not in its path at all).
//   B4T *t = b4t_new(obs_dim, act_dim, b4t_set_default());  B4 *b = b4_create(b4t_obs_dim(t), b4t_act_dim(t), ...);
//   each thought: x = b4t_in(t, obs, &reward); out = the mind's outputs for x and reward;
//                 if (b4t_out(t, out, act)) the world is given act (and gives the next obs and reward); else it waits (same obs).
#ifndef GOD_BRAIN4_THINK_H
#define GOD_BRAIN4_THINK_H
typedef struct B4TSet {
  int M;      // inner senses and outputs (0: none; it can still pause)
  int K;      // the most thoughts a pause can last (0: it never pauses; the mind's sizes are the same)
  float cost; // what a thought in a pause is felt as (taken from the reward)
  float thr;  // it thinks on when its last output is over this (-1..1)
} B4TSet;
typedef struct B4T B4T;
B4TSet b4t_set_default(void);                       // M=4,K=4,cost=0.002,thr=0.3
int b4t_set_parse(B4TSet *s, const char *text);     // "M=4,K=2": 0 if a name is not known
B4T *b4t_new(int obs_dim, int act_dim, B4TSet set);
void b4t_free(B4T *t);
void b4t_reset(B4T *t);                             // a new life: the inner senses at 0, no pause in hand
int b4t_obs_dim(const B4T *t);                      // obs_dim + M + 1: the size the mind is made with
int b4t_act_dim(const B4T *t);                      // act_dim + M + 1
const float *b4t_in(B4T *t, const float *obs, float *reward); // the mind's senses for this thought; in a pause *reward is set to -cost
int b4t_out(B4T *t, const float *out, float *act);  // takes the mind's outputs; 1: it acts (act_dim numbers in act), 0: it thinks on
int b4t_pausing(const B4T *t);                      // thoughts into the pause in hand (0: none)
void b4t_counts(const B4T *t, long *acts, long *ticks, long *pauses); // since b4t_reset: acts given to the world, thoughts in pauses, pauses begun
#endif
