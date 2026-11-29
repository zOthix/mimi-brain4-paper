// libbrain4's memory-trained key: brain4_key.h says what it is. Nothing here knows any task.
#include "brain4_key.h"
#include "rng.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
B4Key *b4key_new(int nz, int nd, float lr, int rect, int fl, uint32_t seed) { if (nz < 1 || nd < 1) return NULL; B4Key *k = calloc(1, sizeof *k); if (!k) return NULL; k->nz = nz; k->nd = nd; k->lr = lr; k->rect = rect; k->fl = fl; const size_t n = (size_t)nz * (size_t)nd;
  k->P = malloc(sizeof(float) * n); k->am = calloc(n, sizeof(float)); k->av = calloc(n, sizeof(float)); k->tmp = malloc(sizeof(float) * 6 * (size_t)nd); if (!k->P || !k->am || !k->av || !k->tmp) abort();
  Rng r = {seed * 2246822519u + 0x4B45u}; const float sc = B4KEY_BORN / sqrtf((float)nz); for (size_t i = 0; i < n; i++) k->P[i] = sc * (float)rng_gauss(&r); return k; } // each unit begins as a chance direction of z, a hundredth as wide as one of z's numbers: the key counts for nothing until it has been taught (rule key-keep: begun as wide as a sense, an untaught key drowned the senses)
void b4key_free(B4Key *k) { if (!k) return; free(k->P); free(k->am); free(k->av); free(k->tmp); free(k); }
void b4key_make(const B4Key *k, const float *z, float *out) { for (int d = 0; d < k->nd; d++) { const float *p = k->P + (size_t)d * (size_t)k->nz; float s = 0; for (int j = 0; j < k->nz; j++) s += p[j] * z[j]; out[d] = k->rect && s < 0 ? 0.f : s; } }
float b4key_teach(B4Key *k, const float *zq, const float *zr, const float *zo, float dxr, float dxo) { const int nd = k->nd, nz = k->nz; float *kq = k->tmp, *kr = kq + nd, *ko = kr + nd, *gq = ko + nd, *gr = gq + nd, *go = gr + nd;
  b4key_make(k, zq, kq); b4key_make(k, zr, kr); b4key_make(k, zo, ko); float dr = dxr > 0 ? dxr : 0, dO = dxo > 0 ? dxo : 0; for (int d = 0; d < nd; d++) { const float a = kq[d] - kr[d], b = kq[d] - ko[d]; dr += a * a; dO += b * b; }
  const float sum = dr + dO; if (!(sum > 1e-12f) || !isfinite(sum)) return -1.f; const float loss = dr / sum, A = dO / (sum * sum), B = -dr / (sum * sum); k->lossSum += loss; k->lossN++;
  for (int d = 0; d < nd; d++) { const float a = kq[d] - kr[d], b = kq[d] - ko[d]; gq[d] = 2 * A * a + 2 * B * b; gr[d] = -2 * A * a; go[d] = -2 * B * b; }
  if (k->rect) { b4_floor(kq, gq, nd, k->fl); b4_floor(kr, gr, nd, k->fl); b4_floor(ko, go, nd, k->fl); }
  if (!(k->lr > 0)) return loss; k->t++; const float b1 = 0.9f, b2 = 0.999f, c1 = 1.f - powf(b1, (float)(k->t < 10000 ? k->t : 10000)), c2 = 1.f - powf(b2, (float)(k->t < 100000 ? k->t : 100000));
  for (int d = 0; d < nd; d++) { const size_t at = (size_t)d * (size_t)nz; float *p = k->P + at, *m = k->am + at, *v = k->av + at; const float a = gq[d], b = gr[d], c = go[d];
    for (int j = 0; j < nz; j++) { const float g = a * zq[j] + b * zr[j] + c * zo[j]; m[j] = b1 * m[j] + (1 - b1) * g; v[j] = b2 * v[j] + (1 - b2) * g * g; p[j] -= k->lr * (m[j] / c1) / (sqrtf(v[j] / c2) + 1e-8f); } }
  return loss; }
int b4key_io(B4Key *k, FILE *f, int wr) { const size_t n = (size_t)k->nz * (size_t)k->nd; int ok = 1; long head[3] = {k->t, k->lossN, 0}; double ls = k->lossSum;
#define IO(p, n) ok = ok && (wr ? fwrite((p), sizeof *(p), (n), f) : fread((p), sizeof *(p), (n), f)) == (n)
  IO(head, (size_t)3); IO(&ls, (size_t)1); if (!wr && ok) { k->t = head[0]; k->lossN = head[1]; k->lossSum = ls; } IO(k->P, n); IO(k->am, n); IO(k->av, n);
#undef IO
  return ok; }
