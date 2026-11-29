// Brain v4 with no game: balancing a pole on a cart (the classic control task, written out here: no library but libbrain4).
// The brain senses the cart's place and speed and the pole's angle and turning speed, and chooses each step to push left or right
// (an action spec with one choice of two). It is given 1 for every step the pole stays up; an episode ends when the pole falls past
// 12 degrees, the cart leaves the track, or after 500 steps. A random pusher lasts about 22 steps.
// usage: b4_cartpole [episodes] [settings, as "H=32,lr=0.001"] [seed]
#include "brain4.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
typedef struct { double x, v, th, w; int t; Rng rng; } Cart;
static void cart_obs(const Cart *c, float *obs) { obs[0] = 1; obs[1] = (float)(c->x / 2.4); obs[2] = (float)(c->v / 2); obs[3] = (float)(c->th / 0.21); obs[4] = (float)(c->w / 2); }
static void cart_reset(Cart *c, float *obs) { c->x = rng_next(&c->rng) * 0.1 - 0.05; c->v = rng_next(&c->rng) * 0.1 - 0.05; c->th = rng_next(&c->rng) * 0.1 - 0.05; c->w = rng_next(&c->rng) * 0.1 - 0.05; c->t = 0; cart_obs(c, obs); }
static int cart_step(Cart *c, int right, float *obs) { // 1: the episode is over
  const double g = 9.8, mc = 1.0, mp = 0.1, l = 0.5, F = right ? 10.0 : -10.0, dt = 0.02, ct = cos(c->th), st = sin(c->th);
  const double tmp = (F + mp * l * c->w * c->w * st) / (mc + mp), wa = (g * st - ct * tmp) / (l * (4.0 / 3.0 - mp * ct * ct / (mc + mp))), xa = tmp - mp * l * wa * ct / (mc + mp);
  c->x += dt * c->v; c->v += dt * xa; c->th += dt * c->w; c->w += dt * wa; c->t++; cart_obs(c, obs);
  return fabs(c->x) > 2.4 || fabs(c->th) > 0.2095 || c->t >= 500;
}
int main(int argc, char **argv) {
  const int episodes = argc > 1 ? atoi(argv[1]) : 900; const int two = 2; const B4Spec spec = {5, 0, 1, &two};
  B4 *b = b4_create_spec(&spec, argc > 2 ? argv[2] : "H=32", argc > 3 ? (uint32_t)atoi(argv[3]) : 1u);
  Cart c = {0, 0, 0, 0, 0, {11}}; float obs[5]; double sum = 0, last = 0; const int part = episodes / 6 > 0 ? episodes / 6 : 1;
  for (int e = 0; e < episodes; e++) { cart_reset(&c, obs); float reward = 0; int done = 0;
    while (!done) { b4_step(b, obs, reward, 0); done = cart_step(&c, b4_act_choice(b, 0), obs); reward = done && c.t < 500 ? -1.f : 0.1f; }
    b4_step(b, obs, reward, 1); // the end: it takes in the last outcome and learns
    sum += c.t; if ((e + 1) % part == 0) { last = sum / part; printf("episodes %4d to %4d: the pole stayed up %.1f steps on average\n", e + 1 - part, e + 1, last); sum = 0; } }
  b4_free(b); printf("%s\n", last > 150 ? "learned" : "NOT learned"); return last > 150 ? 0 : 1;
}
