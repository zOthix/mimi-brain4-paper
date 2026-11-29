// libbrain4's episodic memory (native/findings/brain_v4_meta5.md, section 17): a store beside the learner of what it sensed, what it
// did there and what that brought, written once and usable at once (after the hippocampus beside the cortex; Blundell et al. 2016,
// Pritzel et al. 2017: episodic control). Each thought the senses now (with, if asked, a fading trace of what was sensed lately:
// a temporal context, Howard & Kahana 2002) are held against the store; where a moment like this one was followed by more than
// moments like it have lately brought (so the store speaks only where it knows better than what the learner now does, and goes
// quiet as the learner comes to do it), and what was done in such moments agrees, the act done then is done again (it drives the learner's outputs, which learns from it as
// its own act, so what the store knows passes into the learner's own links with time). Nothing of any game or task is in it, it
// learns from nothing but the life it is in, and it has its own draws: a learner without it lives the same life to the last bit.
//   B4E *e = b4e_new(obs_dim, act_dim, b4e_set_default(), seed);
//   each thought: mask = b4e_recall(e, obs, reward_for_the_last_act, done, val); b4_feed(b, obs, reward, ..., mask, mask ? val : NULL);
//   b4_run(b); b4e_wrote(e, b4_out(b));           (brain4_modes.h: b4m_epi does this for an arbiter's habit)
#ifndef GOD_BRAIN4_EPI_H
#define GOD_BRAIN4_EPI_H
#include <stdint.h>
typedef struct B4ESet {
  int M;        // moments the store holds (the oldest is written over)
  int L;        // thoughts a moment waits before it is stored: what the acts after it brought in that time is booked to it (fading by gamma), and what the store expects from where it then is (times gamma^L)
  float K;      // how readily a recalled act is done: the chance a thought is K times the recall's confidence (0: never; the store is still written)
  float h;      // how like a stored moment must be: the width of likeness, in spreads of each sense over the life
  float gamma;  // what comes later counts for this much less a thought
  float C;      // the temporal context: 0 none (a moment is what is sensed now); else what was sensed lately, kept this much a thought, is part of the moment
  float eps;    // confidence: the recalled gain against (the gain + eps)
  float noise;  // how widely a recalled act is drawn round what was done
  float alpha;  // a moment like one already stored (and with a like act) is not stored again: the stored one moves this far toward what the new one brought
  float merge;  // "a like act": no output differs by more than this
  float z;      // doubt: a stored moment counts only for what it brought beyond that by more than z spreads of what it has brought (met once: of what moments bring in this life). So one meeting is enough where outcomes are rare and sure, and many are needed where they are common and by chance
  int inform;   // 1: the store never acts; what it recalls is told to the learner as senses (b4e_slots, b4e_tell)
  float beta;   // "lately": each stored moment keeps what moments like it have lately brought, whatever was done; it moves this far a like moment
} B4ESet;
typedef struct B4E B4E;
B4ESet b4e_set_default(void);
int b4e_set_parse(B4ESet *s, const char *text); // "K=1,h=0.5,C=0.9,..."; 0 on a key it doesn't know
B4E *b4e_new(int obs_dim, int act_dim, B4ESet s, uint32_t seed);
void b4e_free(B4E *e);
// Before a thought: what is sensed, what the last act brought, whether the episode ended here. Returns the outputs to drive (a bit
// each; 0: the learner acts for itself) and writes the acts to drive them with into val (act_dim numbers).
uint32_t b4e_recall(B4E *e, const float *obs, float reward, int done, double *val);
void b4e_wrote(B4E *e, const float *act); // after the thought: the act that was made (NULL: none, an episode's end)
double b4e_stat(const B4E *e, int which); // 0: thoughts; 1: thoughts a recalled act was done; 2: moments stored; 3: moments merged into a stored one; 4: the last recall's confidence; 5: what the store expects from here
// The store informs instead of acting (B4ESet inform; section 17's candidate 1): no act is driven. What it recalls is given to the
// learner among its senses, in the places the caller names (b4e_slots: senses the learner has no use for yet; a place where the
// world itself has sensed something in this life is left to the world from then on). In order of the free places: the recalled
// act's first output times the recall's confidence, its second, what the store expects from here, its third, the confidence.
// After b4e_recall, b4e_tell copies obs to out with those places filled; the learner is fed out (and learns what they mean, or not).
void b4e_slots(B4E *e, const int *slots, int n); // up to 8
int b4e_tells(const B4E *e);                     // 1: inform is on and it has places
void b4e_tell(B4E *e, const float *obs, float *out);
#endif
