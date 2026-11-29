// libbrain4's MEMORY-TRAINED KEY (native/findings/brain_v4_key.md; generic, one mechanism for every memory beside the mind; off unless asked for).
// The user (2026-11-20): a fix found on one part becomes a core mechanism; and a failure's cause is seldom in the raw senses of one moment:
// it is earlier in time, a combination, or in what another does. So a memory does not key a situation on the senses alone. Its key is the
// senses PLUS a small learned projection (nd numbers) of z = (the mind's recurrent working state, which carries the recent past and
// combinations; the senses in their own spreads). The projection is taught by the memory's own recall mistakes, as the eye is by the shown
// memory (teach-1): after each recall whose outcome is known, one step that brings the situation's key nearer what was RIGHT for it and
// farther from what MISLED it, down d(q,right) / (d(q,right) + d(q,other)), d being the memory's own distance (the senses' part given by the
// caller, the key's part |k(q) - k(e)|^2). Its own step and moments (Adam), apart from the mind's; nothing of the mind is changed or read
// but its state. Nothing here knows any task or any one memory: the skill library and the shown memory both use it (brain4_skill.c).
// THE DEAD-UNIT FLOOR (b4_floor; from the eye's eyeFl, rule eye-2): for ANY rectified learned layer. A unit at 0 passes nothing back and
// so never returns; with the floor it still takes the part of the gradient that would raise it, never what would push it down (what the
// layer gives is unchanged). The key's units are linear by default (none can die); rect=1 makes them rectified and fl=1 gives them the floor.
#ifndef BRAIN4_KEY_H
#define BRAIN4_KEY_H
#include <stdint.h>
#include <stdio.h>
#define B4KEY_BORN 0.01f // how wide a key number is at birth, in units of one of z's numbers
typedef struct B4Key { int nz, nd, rect, fl; float lr; float *P, *am, *av, *tmp; long t; double lossSum; long lossN; } B4Key; // P: nd x nz; t: steps taken; lossSum/lossN: the mean of the comparisons' loss before each step (0.5: the key tells nothing)
B4Key *b4key_new(int nz, int nd, float lr, int rect, int fl, uint32_t seed);
void b4key_free(B4Key *k);
void b4key_make(const B4Key *k, const float *z, float *out);   // out: nd numbers
// one step: q the situation, r what was right for it, o what misled it (each as z); dxr, dxo: the part of the memory's distance that the key does not make (q to r, q to o). Returns the loss before the step (-1: no step, the three are the same).
float b4key_teach(B4Key *k, const float *zq, const float *zr, const float *zo, float dxr, float dxo);
int b4key_io(B4Key *k, FILE *f, int wr);
// d: the slope of the loss on each unit's output (act); with on, a unit at 0 keeps only what would raise it (d under 0); without, a unit at 0 passes nothing
static inline void b4_floor(const float *act, float *d, int n, int on) { for (int i = 0; i < n; i++) if (!(act[i] > 0) && !(on && d[i] < 0)) d[i] = 0; }
#endif
