// The eye's checks (B4Set eye; brain4_kern.h; native/findings/brain_v4_image.md s.6f), on libbrain4 alone:
//  1. its gradients are right: every block of the eye (both layers' filters and biases, its links to the core), and the rest of
//     the mind with the eye in, against finite differences of the same loss worked out separately in doubles;
//  2. a mind with eye=0 has the layout and the bits of a mind made without the setting;
//  3. a life with an eye is the same every time, is finite, and is saved and loaded whole;
//  4. (when libgodb4cuda.so and a GPU are there) the GPU gives the CPU's bits with an eye.
#include "brain4.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define NI (k->s.ni)
#define NO (k->s.no)
static int fails = 0;
static void check_true(int ok, const char *what) { printf("%s: %s\n", ok ? "ok" : "FAIL", what); if (!ok) fails++; }
// the eye in doubles, from the weights th: the same sums, written plainly
static void eye_ref(const B4K *k, const float *th, const float *img, double *F) {
  const int C1 = k->eC1, C2 = k->eC2, W = k->s.eyeW, Hh = k->s.eyeH, W2 = k->eW2, H2 = k->eH2, S2 = W2 * H2; double P[4096];
  for (int c = 0; c < C1; c++) for (int py = 0; py < H2; py++) for (int px = 0; px < W2; px++) { double best = 0;
    for (int d = 0; d < 4; d++) { const int y = 2 * py + (d >> 1), x = 2 * px + (d & 1); if (y >= Hh || x >= W) continue; double a = (double)th[k->oEb1 + c];
      for (int t = 0; t < 9; t++) { const int yy = y + t / 3 - 1, xx = x + t % 3 - 1; if (yy < 0 || yy >= Hh || xx < 0 || xx >= W) continue; a += (double)th[k->oE1 + c * 9 + t] * (double)img[yy * W + xx]; }
      if (a > best) best = a; }
    P[c * S2 + py * W2 + px] = best; }
  for (int c = 0; c < C2; c++) for (int y = 0; y < H2; y++) for (int x = 0; x < W2; x++) { double a = (double)th[k->oEb2 + c];
    for (int t = 0; t < 9; t++) { const int yy = y + t / 3 - 1, xx = x + t % 3 - 1; if (yy < 0 || yy >= H2 || xx < 0 || xx >= W2) continue; for (int q = 0; q < C1; q++) a += (double)th[k->oE2 + (c * 9 + t) * C1 + q] * P[q * S2 + yy * W2 + xx]; }
    F[c * S2 + y * W2 + x] = a > 0 ? a : 0; }
}
static double loss_of(const B4 *b, const float *th, const double *an, const int *stop, const double *target) {
  const B4K *k = &b->k; const int H = k->s.H, n = (int)k->hdr[B4H_FILL], WS = k->WS; double L = 0; double h[256], hn[256]; int nS = 0, pl[NI];
  for (int s = 0; s < NI; s++) if (k->sdv[s] > 1e-8f) pl[nS++] = s;
  for (int i = 0; i < H; i++) h[i] = (double)k->win[b4k_entry(k, 0, n) * WS + B4W_HIN + i];
  for (int j = 0; j < n; j++) { const float *e = k->win + b4k_entry(k, j, n) * WS, *xn = j + 1 < n ? k->win + b4k_entry(k, j + 1, n) * WS + B4W_X : k->in + B4I_X;
    double u[B4_DI]; for (int q = 0; q < NI; q++) u[q] = (double)e[B4W_X + q]; for (int o = 0; o < NO; o++) u[NI + o] = (double)e[B4W_AP + o]; double ft[4096]; eye_ref(k, th, e + B4W_X + k->s.eyeAt, ft);
    for (int i = 0; i < H; i++) { double gx[3], gh[3]; for (int c = 0; c < 3; c++) { const int row = c * H + i; gx[c] = (double)th[k->oB + row]; for (int q = 0; q < B4_DI; q++) gx[c] += (double)th[k->oWx + q * 3 * H + row] * u[q]; for (int f = 0; f < k->eF; f++) gx[c] += (double)th[k->oWe + f * 3 * H + row] * ft[f]; gh[c] = 0; for (int q = 0; q < H; q++) gh[c] += (double)th[k->oUh + row * H + q] * h[q]; }
      const double r = 1 / (1 + exp(-(gx[0] + gh[0]))), z = 1 / (1 + exp(-(gx[1] + gh[1]))), nn = tanh(gx[2] + r * (gh[2] + (double)th[k->oBnh + i])); hn[i] = nn + z * (h[i] - nn); }
    memcpy(h, hn, sizeof(double) * (size_t)H);
    double v = (double)th[k->oBv]; for (int i = 0; i < H; i++) v += (double)th[k->oWv + i] * h[i]; for (int q = 0; q < NI; q++) v += (double)th[k->oSv + q] * u[q];
    L += 0.5 * (double)k->s.cVal * (v - target[j]) * (v - target[j]) / n;
    double zz[256]; const int Z = k->s.Z; for (int i = 0; i < Z; i++) { const float *w = th + k->oWz + i * (H + NO); double a = (double)th[k->oBz + i]; for (int c = 0; c < H; c++) a += (double)w[c] * h[c]; for (int o = 0; o < NO; o++) if (k->on[o] != 0) a += (double)w[H + o] * (double)e[B4W_A + o]; zz[i] = tanh(a); }
    { const float *wr = th + k->oWr; double p = (double)th[k->oBr]; for (int i = 0; i < H; i++) p += (double)wr[i] * h[i]; for (int o = 0; o < NO; o++) if (k->on[o] != 0) p += (double)wr[H + o] * (double)e[B4W_A + o]; for (int i = 0; i < Z; i++) p += (double)th[k->oWrz + i] * zz[i]; const double d = p - (double)e[B4W_R]; L += 0.5 * (double)k->s.cRew * d * d / n; }
    double s2 = (double)e[B4W_SIG] * (double)e[B4W_SIG], lp = 0; if (s2 < 1e-4) s2 = 1e-4;
    for (int o = 0; o < NO; o++) if (k->on[o] != 0) { const int ex = k->E > 1 ? (int)e[B4W_EX] : 0; double mu = (double)th[k->oBmu + ex * NO + o]; for (int i = 0; i < H; i++) mu += (double)th[k->oWmu + (ex * NO + o) * H + i] * h[i]; for (int q = 0; q < NI; q++) mu += ((double)th[k->oSmu + ex * NI * NO + q * NO + o] + (double)th[k->oFmu + ex * NI * NO + q * NO + o]) * u[q];
      const double dn = (double)e[B4W_M + o] - mu, dl = (double)e[B4W_M + o] - (double)e[B4W_MU + o]; lp += (dl * dl - dn * dn) / (2 * s2); L += 0.5 * (double)k->s.cMu * mu * mu / n; L += 2 * (double)k->s.ent * (1 + (double)k->s.ext * (an[j] < 0 ? -an[j] : 0) + (double)k->s.disO * (double)k->hdr[B4H_AROUSAL]) * log(cosh(mu)) / n; }
    if (!stop[j]) L += -an[j] * exp(lp) / n;
    for (int q = 0; q < nS; q++) { const int s = pl[q]; const float *w = th + k->oWp + s * (H + NO); double p = (double)th[k->oBp + s]; for (int i = 0; i < H; i++) p += (double)w[i] * h[i]; for (int o = 0; o < NO; o++) if (k->on[o] != 0) p += (double)w[H + o] * (double)e[B4W_A + o]; for (int i = 0; i < Z; i++) p += (double)th[k->oWpz + s * Z + i] * zz[i];
      const double d = p - ((double)xn[s] - (double)e[B4W_X + s]); L += 0.5 * (double)k->s.cPred * d * d / ((double)k->sdv[s] + 0.01) / (nS * n); } }
  return L;
}
#define TNI 40
#define TNO 3
static void senses(float *x, int t, Rng *r) { for (int q = 0; q < TNI; q++) x[q] = rng_next(r) < 0.45 ? (float)(0.2 + 0.8 * rng_next(r)) : 0.f; x[0] = 1; x[TNI - 1] = (float)sin(t * 0.7); }
static B4 *life(const char *set, uint32_t seed, int steps, int gpu) {
  B4 *b = b4_create(TNI, TNO, set, seed); Rng r = {seed * 7u + 1u}; float x[TNI];
  for (int t = 0; t < steps; t++) { senses(x, t, &r); if (gpu) { const float *ob[1] = {x}; const float rw[1] = {(float)sin(t * 1.3)}; const int dn[1] = {0}; b4_step_many(&b, 1, ob, rw, dn); } else b4_step(b, x, (float)sin(t * 1.3), 0); }
  b4_host(b); return b;
}
int main(void) {
  // 1. gradients. A 6 x 5 image at senses 2..31 (an odd height: the last pooled row is of one pixel row), 3 filters then 4.
  { B4Set s = b4_set_for(TNI, TNO); s.H = 12; s.T = 10; s.every = 1; s.lr = 0; s.cMu = 0.01f; s.disO = 0.5f; s.eye = 3; s.eye2 = 4; s.eyeW = 6; s.eyeH = 5; s.eyeAt = 2; Rng r = {11}; B4 *b = b4_new(s, NULL, &r); B4K *k = &b->k; float x[TNI];
    check_true(k->eF == 4 * 3 * 3 && k->eN1 == 3 * 3 * 3 && k->oFmu - k->oE1 == 3 * 9 + 3 + 4 * 9 * 3 + 4 + k->eF * 3 * s.H, "the eye's sizes and room are what its settings say");
    for (int i = 0; i < k->P; i++) if (k->th[i] == 0 && k->mk[i] > 0) k->th[i] = (float)(rng_gauss(&r) * 0.2); // every weight in play
    for (int t = 0; t < 14; t++) { senses(x, t, &r); b4_feed(b, x, sin(t * 1.3), 0, 0, 0.3, &r, 0, NULL); b4_run(b); }
    for (int i = 0; i < k->P; i++) if (k->mk[i] > 0) k->th[i] += (float)(rng_gauss(&r) * 0.02);
    senses(x, 14, &r); b4_feed(b, x, 0.4, 0, 0, 0.3, &r, 0, NULL);
    B4 *c = b4_new(s, NULL, &r); b4_copy(c, b); b4_run(c); // c's gradient, at b's weights (the step is 0)
    B4 *d = b4_new(s, NULL, &r); b4_copy(d, b);
    const int n = (int)k->hdr[B4H_FILL]; { float *prev = d->k.win + b4k_entry(&d->k, n - 1, n) * d->k.WS; prev[B4W_R] = d->k.in[B4I_R]; prev[B4W_TERM] = 0; d->k.hdr[B4H_RBAR] = c->k.hdr[B4H_RBAR]; memcpy(d->k.sdv, c->k.sdv, sizeof(float) * (size_t)TNI); }
    double an[64], target[64]; int stop[64]; const double scale = 1 / sqrt((double)c->k.hdr[B4H_VARD] + 0.01);
    for (int j = 0; j < n; j++) { const double adv = -(double)c->k.sdV[j] * n / (double)s.cVal; target[j] = adv + (double)c->k.sV[j]; double a = adv * scale; a = a > 5 ? 5 : a < -5 ? -5 : a; an[j] = a;
      const float *e = d->k.win + b4k_entry(&d->k, j, n) * d->k.WS; double lp = 0, s2 = (double)e[B4W_SIG] * (double)e[B4W_SIG]; for (int o = 0; o < TNO; o++) { const double dn = (double)e[B4W_M + o] - (double)c->k.smu[j * TNO + o], dl = (double)e[B4W_M + o] - (double)e[B4W_MU + o]; lp += (dl * dl - dn * dn) / (2 * s2); }
      const double ratio = exp(lp); stop[j] = (a > 0 && ratio > 1 + (double)s.clip) || (a < 0 && ratio < 1 - (double)s.clip); }
    float *th = malloc(sizeof(float) * (size_t)k->P); memcpy(th, d->k.th, sizeof(float) * (size_t)k->P);
    const struct { const char *name; int at, cnt, stride; } G[] = {{"first layer's filters", k->oE1, 27, 1}, {"first layer's biases", k->oEb1, 3, 1}, {"second layer's filters", k->oE2, 108, 1}, {"second layer's biases", k->oEb2, 4, 1}, {"the eye's links to the core", k->oWe, 60, 21}, {"the senses' links to the core (the eye in)", k->oWx, 30, 37}, {"the core's own links", k->oUh, 20, 19}, {"the predictions", k->oWp, 20, 23}, {"the policy", k->oWmu, 12, 3}};
    for (size_t gq = 0; gq < sizeof G / sizeof G[0]; gq++) { double worst = 0, sumAbs = 0; int kinks = 0;
      for (int q = 0; q < G[gq].cnt; q++) { const int i = G[gq].at + q * G[gq].stride; const float keep = th[i]; const double eps = 1e-4;
        th[i] = (float)((double)keep + eps); const double lp = loss_of(d, th, an, stop, target); th[i] = (float)((double)keep - eps); const double lm = loss_of(d, th, an, stop, target);
        th[i] = (float)((double)keep + eps / 2); const double lp2 = loss_of(d, th, an, stop, target); th[i] = (float)((double)keep - eps / 2); const double lm2 = loss_of(d, th, an, stop, target); th[i] = keep;
        const double fd = (lp - lm) / (2 * eps), fd2 = (lp2 - lm2) / eps, gk = (double)c->k.g[i], err = fabs(fd2 - gk) / (fabs(fd2) + fabs(gk) + 1e-4);
        if (fabs(fd - fd2) / (fabs(fd) + fabs(fd2) + 1e-4) > 0.01) { kinks++; continue; } /* a unit crossed 0 or a largest changed inside the step: no slope to compare there */
        if (err > worst) worst = err; sumAbs += fabs(gk);
        if (getenv("TB_DBG")) printf("  %s weight %d: finite difference %.6f, backpropagation %.6f\n", G[gq].name, i, fd2, gk); }
      printf("gradients, %s: %d checked, largest relative difference %.4f (sum |gradient| %.5f, %d at a kink left out)\n", G[gq].name, G[gq].cnt - kinks, worst, sumAbs, kinks);
      check_true(worst < 0.02 && sumAbs > 0 && kinks * 4 <= G[gq].cnt, G[gq].name); }
    free(th); b4_free(b); b4_free(c); b4_free(d); }
  // 2. off: the same layout and the same life as a mind made without the setting
  { B4 *a = life("H=16,T=12,every=2,lr=0.003", 5, 300, 0), *b = life("H=16,T=12,every=2,lr=0.003,eye=0,eyeW=6,eyeH=5,eyeAt=2", 5, 300, 0);
    check_true(a->nF == b->nF && a->k.P == b->k.P && a->k.oFmu == b->k.oFmu && !memcmp(a->k.hdr, b->k.hdr, sizeof(float) * (size_t)a->k.nKeep), "eye=0: the layout and every kept float of a 300-thought life are those of a mind without it");
    b4_free(a); b4_free(b); }
  // 3. on: learns (the filters move), the same every time, finite, saved and loaded whole
  { const char *set = "H=16,T=12,every=2,lr=0.003,eye=3,eye2=4,eyeW=6,eyeH=5,eyeAt=2"; B4 *n0 = life(set, 5, 0, 0), *a = life(set, 5, 300, 0), *b = life(set, 5, 300, 0); const B4K *k = &a->k; double mv = 0, mvL = 0;
    for (int i = k->oE1; i < k->oWe; i++) mv += fabs((double)(a->k.th[i] - n0->k.th[i])); for (int i = k->oWe; i < k->oFmu; i++) mvL += fabs((double)(a->k.th[i] - n0->k.th[i]));
    printf("a 300-thought life with an eye: its filters moved %.4f in all, its links %.4f\n", mv, mvL);
    check_true(mv > 0.01 && mvL > 0.01, "the filters and the links learn"); check_true(b4_finite(a), "finite");
    check_true(a->nF == b->nF && !memcmp(a->blk, b->blk, sizeof(float) * (size_t)a->k.nKeep), "the same life twice gives the same bits");
    char path[] = "/tmp/b4_eye_check.b4"; check_true(b4_save_path(a, path), "saved"); B4 *l = b4_load_path(path); check_true(l && l->k.eF == a->k.eF && !memcmp(a->k.th, l->k.th, sizeof(float) * (size_t)a->k.P), "loaded: the same eye and weights"); remove(path);
    float f1[64], x[TNI]; Rng r = {3}; senses(x, 0, &r); check_true(b4_eye_dim(a) == 36 && b4_eye(a, x, f1) == 36, "b4_eye gives the second layer");
    { B4 *fz = l; b4_retune(fz, "frz=1,lr=0.0003,fastF=3"); Rng r2 = {9}; for (int t = 0; t < 100; t++) { senses(x, t, &r2); b4_step(fz, x, (float)sin(t * 1.3), 0); } check_true(!memcmp(a->k.th + k->oE1, fz->k.th + k->oE1, sizeof(float) * (size_t)(k->oFmu - k->oE1)), "frozen (frz=1): the eye stays as it is through 100 thoughts"); }
    // 4. the GPU
    if (b4_gpu_load(NULL)) { B4 *g = life(set, 5, 300, 1); check_true(!memcmp(a->blk, g->blk, sizeof(float) * (size_t)a->k.nKeep), "the GPU gives the CPU's bits with an eye (300 thoughts, every kept float)"); B4 *g0 = life("H=16,T=12,every=2,lr=0.003", 5, 300, 1), *c0 = life("H=16,T=12,every=2,lr=0.003", 5, 300, 0); check_true(!memcmp(c0->blk, g0->blk, sizeof(float) * (size_t)c0->k.nKeep), "and without one"); b4_free(g); b4_free(g0); b4_free(c0); }
    else printf("skipped: no GPU library beside the program (the GPU check)\n");
    b4_free(n0); b4_free(a); b4_free(b); b4_free(l); }
  // 5. the eye taught by a comparison (b4_eye_grad, b4_eye_learn; s.6h): the slope against finite differences; steps bring the share down; the features stay; eyeK=1,eyeFl=0 is the mind as it was
  { const char *set = "H=16,T=12,every=2,lr=0.003,eye=3,eye2=4,eyeW=6,eyeH=5,eyeAt=2"; B4 *b = life(set, 5, 0, 0); B4K *k = &b->k; const int nG = b4_eye_grad_dim(b); float q[TNI], r1[TNI], o[TNI], w[64], *g = malloc(sizeof(float) * (size_t)nG), l0 = 0; Rng r = {21};
    senses(q, 1, &r); senses(r1, 2, &r); senses(o, 3, &r); for (int f = 0; f < 36; f++) w[f] = 0.5f + (float)rng_next(&r);
    for (int i = k->oEb1; i < k->oEb1 + 3; i++) k->th[i] = 0.05f; for (int i = k->oEb2; i < k->oEb2 + 4; i++) k->th[i] = 0.05f;
    check_true(nG == 27 + 3 + 108 + 4 && b4_eye_grad(b, q, r1, o, w, g, &l0) && l0 > 0 && l0 < 1, "the comparison's share is between 0 and 1");
    double worst = 0, sumAbs = 0; int kinks = 0;
    for (int i = 0; i < nG; i++) { const float keep = k->th[k->oE1 + i]; float lp, lm, lp2, lm2; const double eps = 2e-3;
      k->th[k->oE1 + i] = (float)(keep + eps); b4_eye_grad(b, q, r1, o, w, NULL, &lp); k->th[k->oE1 + i] = (float)(keep - eps); b4_eye_grad(b, q, r1, o, w, NULL, &lm);
      k->th[k->oE1 + i] = (float)(keep + eps / 2); b4_eye_grad(b, q, r1, o, w, NULL, &lp2); k->th[k->oE1 + i] = (float)(keep - eps / 2); b4_eye_grad(b, q, r1, o, w, NULL, &lm2); k->th[k->oE1 + i] = keep;
      const double fd = ((double)lp - lm) / (2 * eps), fd2 = ((double)lp2 - lm2) / eps, err = fabs(fd2 - (double)g[i]) / (fabs(fd2) + fabs((double)g[i]) + 1e-3);
      if (fabs(fd - fd2) / (fabs(fd) + fabs(fd2) + 1e-3) > 0.02) { kinks++; continue; } if (err > worst) worst = err; sumAbs += fabs((double)g[i]); }
    printf("the comparison's slope at the eye's %d weights: %d checked, largest relative difference %.4f (sum |slope| %.4f, %d at a kink left out)\n", nG, nG - kinks, worst, sumAbs, kinks);
    check_true(worst < 0.03 && sumAbs > 0 && kinks * 4 <= nG, "b4_eye_grad is the slope of d(q,right)/(d(q,right)+d(q,other))");
    float l1 = 0, f[64]; for (int t = 0; t < 200; t++) b4_eye_learn(b, q, r1, o, w, 0.002f, NULL); b4_eye_learn(b, q, r1, o, w, 0, &l1); int up = 0; b4_eye(b, q, f); for (int i = 0; i < 36; i++) up += f[i] > 0;
    printf("200 steps on one comparison: the share %.4f -> %.4f, %d of 36 features above 0\n", (double)l0, (double)l1, up); check_true(l1 < 0.5f * l0 && up >= 6 && b4_finite(b), "steps bring the share down and the eye still sees");
    B4 *a = life(set, 5, 300, 0), *c = life("H=16,T=12,every=2,lr=0.003,eye=3,eye2=4,eyeW=6,eyeH=5,eyeAt=2,eyeK=1,eyeFl=0", 5, 300, 0); check_true(!memcmp(a->k.hdr, c->k.hdr, sizeof(float) * (size_t)a->k.nKeep), "eyeK=1,eyeFl=0: the same bits as without them");
    B4 *z = life("H=16,T=12,every=2,lr=0.003,eye=3,eye2=4,eyeW=6,eyeH=5,eyeAt=2,eyeK=0", 5, 300, 0), *n0 = life(set, 5, 0, 0); double mv = 0, mvL = 0; for (int i = z->k.oE1; i < z->k.oWe; i++) mv += fabs((double)(z->k.th[i] - n0->k.th[i])); for (int i = z->k.oWe; i < z->k.oFmu; i++) mvL += fabs((double)(z->k.th[i] - n0->k.th[i]));
    check_true(mv == 0 && mvL > 0.01, "eyeK=0: the mind's gradient leaves the filters and still moves the links");
    B4 *fl = life("H=16,T=12,every=2,lr=0.003,eye=3,eye2=4,eyeW=6,eyeH=5,eyeAt=2,eyeFl=1", 5, 300, 0); check_true(b4_finite(fl), "eyeFl=1: finite");
    free(g); b4_free(a); b4_free(b); b4_free(c); b4_free(z); b4_free(n0); b4_free(fl); }
  // 6. a third layer (eye3, eyeP; s.10b): sizes; off is the eye of two layers to the bit; the comparison's slope through three layers, with and without the second largest-of-2x2
  { B4 *a2 = life("H=16,T=12,every=2,lr=0.003,eye=3,eye2=4,eyeW=6,eyeH=5,eyeAt=2", 5, 300, 0), *b2 = life("H=16,T=12,every=2,lr=0.003,eye=3,eye2=4,eyeW=6,eyeH=5,eyeAt=2,eye3=0,eyeP=1", 5, 300, 0);
    check_true(a2->nF == b2->nF && !memcmp(a2->k.hdr, b2->k.hdr, sizeof(float) * (size_t)a2->k.nKeep), "eye3=0: the eye of two layers, to the bit"); b4_free(a2); b4_free(b2);
    for (int pool = 0; pool < 2; pool++) { const char *set = pool ? "H=16,T=12,every=2,lr=0.003,eye=3,eye2=4,eye3=5,eyeP=1,eyeW=6,eyeH=5,eyeAt=2" : "H=16,T=12,every=2,lr=0.003,eye=3,eye2=4,eye3=5,eyeW=6,eyeH=5,eyeAt=2"; B4 *b = life(set, 5, 0, 0); B4K *k = &b->k; const int nG = b4_eye_grad_dim(b), nf = b4_eye_dim(b); float q[TNI], r1[TNI], o[TNI], w[64], *g = malloc(sizeof(float) * (size_t)nG), l0 = 0; Rng r = {21};
      check_true(nf == (pool ? 5 * 2 * 2 : 5 * 3 * 3) && nG == 27 + 3 + 108 + 4 + 5 * 9 * 4 + 5 && k->oFmu - k->oE1 == nG + nf * 3 * 16, pool ? "three layers and two poolings: the sizes" : "three layers: the sizes");
      senses(q, 1, &r); senses(r1, 2, &r); senses(o, 3, &r); for (int f = 0; f < nf; f++) w[f] = 0.5f + (float)rng_next(&r);
      for (int i = k->oEb1; i < k->oEb1 + 3; i++) k->th[i] = 0.05f; for (int i = k->oEb2; i < k->oEb2 + 4; i++) k->th[i] = 0.05f; for (int i = k->oEb3; i < k->oEb3 + 5; i++) k->th[i] = 0.05f;
      check_true(b4_eye_grad(b, q, r1, o, w, g, &l0) && l0 > 0 && l0 < 1, "the comparison's share is between 0 and 1");
      double worst = 0, sumAbs = 0, sum3 = 0; int kinks = 0;
      for (int i = 0; i < nG; i++) { const float keep = k->th[k->oE1 + i]; float lp, lm, lp2, lm2; const double eps = 2e-3;
        k->th[k->oE1 + i] = (float)(keep + eps); b4_eye_grad(b, q, r1, o, w, NULL, &lp); k->th[k->oE1 + i] = (float)(keep - eps); b4_eye_grad(b, q, r1, o, w, NULL, &lm);
        k->th[k->oE1 + i] = (float)(keep + eps / 2); b4_eye_grad(b, q, r1, o, w, NULL, &lp2); k->th[k->oE1 + i] = (float)(keep - eps / 2); b4_eye_grad(b, q, r1, o, w, NULL, &lm2); k->th[k->oE1 + i] = keep;
        const double fd = ((double)lp - lm) / (2 * eps), fd2 = ((double)lp2 - lm2) / eps, err = fabs(fd2 - (double)g[i]) / (fabs(fd2) + fabs((double)g[i]) + 1e-3);
        if (fabs(fd - fd2) / (fabs(fd) + fabs(fd2) + 1e-3) > 0.02) { kinks++; continue; } if (err > worst) worst = err; sumAbs += fabs((double)g[i]); if (k->oE1 + i >= k->oE3) sum3 += fabs((double)g[i]); }
      printf("three layers%s, the comparison's slope at %d weights: %d checked, largest relative difference %.4f (sum |slope| %.4f, the third layer's %.4f, %d at a kink left out)\n", pool ? " and two poolings" : "", nG, nG - kinks, worst, sumAbs, sum3, kinks);
      check_true(worst < 0.03 && sumAbs > 0 && sum3 > 0 && kinks * 4 <= nG, "b4_eye_grad is the slope through three layers");
      float l1 = 0, f[64]; for (int t = 0; t < 200; t++) b4_eye_learn(b, q, r1, o, w, 0.002f, NULL); b4_eye_learn(b, q, r1, o, w, 0, &l1); int up = 0; b4_eye(b, q, f); for (int i = 0; i < nf; i++) up += f[i] > 0;
      printf("200 steps on one comparison: the share %.4f -> %.4f, %d of %d features above 0\n", (double)l0, (double)l1, up, nf); check_true(l1 < 0.5f * l0 && up >= 3 && b4_finite(b), "steps bring the share down and the eye still sees");
      B4 *m = life(set, 5, 300, 0), *n0 = life(set, 5, 0, 0); double mv = 0, mvL = 0; for (int i = m->k.oE1; i < m->k.oWe; i++) mv += fabs((double)(m->k.th[i] - n0->k.th[i])); for (int i = m->k.oWe; i < m->k.oFmu; i++) mvL += fabs((double)(m->k.th[i] - n0->k.th[i]));
      check_true(mv == 0 && mvL > 0.01 && b4_finite(m), "three layers: the mind's own gradient moves the links and leaves the filters (for now)");
      char path[] = "/tmp/b4_eye_check3.b4"; check_true(b4_save_path(b, path), "saved"); B4 *l = b4_load_path(path); check_true(l && l->k.eF == k->eF && l->k.eC3 == 5 && !memcmp(k->th, l->k.th, sizeof(float) * (size_t)k->P), "loaded: the same eye of three layers"); remove(path);
      free(g); b4_free(b); b4_free(m); b4_free(n0); if (l) b4_free(l); } }
  // 7. the eye as a part of its own (b4_eye_copy, b4_eye_save, b4_eye_load; s.10d): carried to a mind of other senses, outputs and place of the picture, it gives the same numbers for the same picture
  { B4 *a = life("H=16,T=12,every=2,lr=0.003,eye=3,eye2=4,eyeW=6,eyeH=5,eyeAt=2", 5, 300, 0), *c = b4_create(40, 3, "H=24,eye=3,eye2=4,eyeW=6,eyeH=5,eyeAt=7", 77), *d = b4_create(40, 3, "H=24,eye=3,eye2=4,eyeW=6,eyeH=5,eyeAt=7", 78), *e = b4_create(40, 3, "H=24,eye=3,eye2=5,eyeW=6,eyeH=5,eyeAt=7", 79);
    float x[TNI], y[40] = {0}, fa[64], fc[64], fd[64]; Rng r = {5}; senses(x, 3, &r); memcpy(y + 7, x + 2, sizeof(float) * 30); b4_eye(a, x, fa); b4_eye(c, y, fc); int same0 = !memcmp(fa, fc, sizeof(float) * 36);
    check_true(b4_eye_copy(c, a) && b4_eye(c, y, fc) == 36 && !memcmp(fa, fc, sizeof(float) * 36) && !same0, "b4_eye_copy: another mind sees the same picture the same way");
    char path[] = "/tmp/b4_eye_check.eye"; check_true(b4_eye_save(a, path) && b4_eye_load(d, path) && b4_eye(d, y, fd) == 36 && !memcmp(fa, fd, sizeof(float) * 36), "b4_eye_save, b4_eye_load: the same through a file");
    check_true(!b4_eye_copy(e, a) && !b4_eye_load(e, path), "an eye of other numbers of filters is refused"); remove(path); b4_free(a); b4_free(c); b4_free(d); b4_free(e); }
  printf(fails ? "b4_eye_check: %d FAILED\n" : "b4_eye_check: all passed\n", fails); return fails != 0;
}
