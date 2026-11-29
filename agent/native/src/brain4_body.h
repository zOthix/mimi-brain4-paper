// libbrain4's body map (native/findings/brain_v4_meta5.md, section 18): a small learner beside the mind that learns, from movement
// error alone (never from reward), how the acts move what is sensed, and turns the mind's outputs so that they always move the
// senses the same way (after the cerebellum's part in motor adaptation: a forward model of the body learned from the mismatch
// between the movement expected and the movement sensed; Wolpert, Miall & Kawato 1998; Jordan & Rumelhart 1992). Each thought the
// change of every sense since the last is held against what a linear model of the last act expected; the model moves by that
// error (recursive least squares, forgetting slowly; a change far beyond a sense's usual one, a jump, is left out). A sense is
// "moved" once the model explains most of its change. With the moved senses in the order they are given, the mind's outputs are
// passed through W = pinv(J) C + (I - pinv(J) J): output q moves the q-th moved sense upward, at the speed the body has; what the
// acts do beside moving (the null space) passes unchanged. So a mind meets one body whatever body a life drew (turned, mirrored,
// sheared axes), and what it knows of moving holds from the first thoughts of a life. Until senses are found to be moved (and in a
// life where the acts move none), W is the identity and the acts pass to the last bit. Nothing of any game or task is in it.
//   B4Y *y = b4y_new(obs_dim, act_dim, b4y_set_default());
//   each thought: u = the mind's outputs for obs; b4y_map(y, obs, u, a); the world is given a.     b4y_reset(y) at a new body.
#ifndef GOD_BRAIN4_BODY_H
#define GOD_BRAIN4_BODY_H
typedef struct B4YSet {
  float lam;   // the model keeps this much of what it knows a thought (1, the default: it never forgets, so a sense whose change only sometimes follows the acts is not taken for moved; under 1 it follows a body that changes, with b4y_reset not needed)
  float ev;    // a sense is moved once the model explains this share of its change (it stays moved until under out)
  float rate;  // how fast the running sizes (a sense's usual change, the model's usual error) follow
  float jump;  // a change more than this many usual ones is a jump: not learned from
  int warm;    // changes a sense must have shown before it can count as moved
  float ridge; // the inverse's ridge (senses moved the same way by the acts cannot be told apart)
  float out;   // a moved sense stays moved until the model explains less than this share of its change (0.4; 0: until the model is worse than none, so a body that is set down elsewhere now and then keeps its frame)
} B4YSet;
typedef struct B4Y B4Y;
B4YSet b4y_set_default(void);
int b4y_set_parse(B4YSet *s, const char *text);             // "ev=0.8,lam=0.99": 0 if a name is not known
B4Y *b4y_new(int obs_dim, int act_dim, B4YSet set);
void b4y_free(B4Y *y);
void b4y_reset(B4Y *y);                                      // a new body (or a new life): all it learned is dropped
void b4y_map(B4Y *y, const float *obs, const float *u, float *a); // learns from the last act and the change since; a = W u, each kept in -1..1 (a may be u)
void b4y_map_gated(B4Y *y, const float *obs, const float *u, float g, float *a); // the same with a gate g in 0..1 the caller's mind gives: a = u + g (W u - u); g = 1 is b4y_map to the last bit, g = 0 passes the acts (the model still learns)
void b4y_sent(B4Y *y, const float *a);                      // the act the world was really given, when something after the map changed it (brain4_fmem.h's lean): the model learns from this, not from the map's own output. Never called: as before, to the last bit
int b4y_moved(const B4Y *y, int *idx, int max);             // the senses now counted as moved, in order; returns how many
float b4y_explained(const B4Y *y, int sense);                // the share of that sense's change the model now explains
int b4y_changes(const B4Y *y);                              // how often a sense has come to count as moved or stopped counting, since b4y_reset
const float *b4y_w(const B4Y *y);                           // W, act_dim rows of act_dim
const float *b4y_j(const B4Y *y);                           // the model: obs_dim rows of act_dim (the change of a sense a unit of an act)
#endif
