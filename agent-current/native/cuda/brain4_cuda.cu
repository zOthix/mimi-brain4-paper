// Brain v4 on the GPU (native/src/brain4.h). The kernel is brain4_kern.h, the same source the CPU runs: one block of threads (256, or GOD_B4_THREADS)
// is one brain's thought, and every brain due a thought this step goes in one launch. Built with -fmad=false, so each float operation is
// the one the CPU does, and the results are the same bits. Built as a library of its own (libgodb4cuda.so), which the core loads at run
// time if it is there: the game itself needs neither CUDA nor an NVIDIA GPU.
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../src/brain4_kern.h"
#define B4G_MAX 8192
static int g_threads = 256; // threads a brain (GOD_B4_THREADS: 64 to 1024); the results are the same bits whatever it is
static float *g_blk[B4G_MAX]; static int g_nF[B4G_MAX], g_top = 0, g_ready = 0;
// What a launch is given and gives back, in page-locked memory the GPU copies straight from and to: each brain's block, its settings, its
// thought's input; and its output.
static float **d_ptr = NULL, **h_ptr = NULL; static B4Set *d_set = NULL, *h_set = NULL; static float *d_in = NULL, *h_in = NULL, *d_out = NULL, *h_out = NULL; static int g_cap = 0;
static cudaStream_t g_st;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "brain v4 GPU: %s (%s:%d)\n", cudaGetErrorString(e_), __FILE__, __LINE__); return -1; } } while (0)

__global__ void b4g_kernel(float **ptr, const B4Set *set, const float *in, float *out, int inN, int outN) {
  const int b = (int)blockIdx.x; B4K kk; B4K *k = &kk; b4_layout(k, set[b], ptr[b]);
  B4_PAR(i, B4I_N) k->in[i] = in[(size_t)b * inN + i];
  B4_SYNC;
  b4k_step(k);
  B4_SYNC;
  B4_PAR(i, B4O_N) out[(size_t)b * outN + i] = k->out[i];
}

// Many brains made one learner (brain4.h b4_blend): floats off .. off + cnt - 1 of each block become their mean over the n blocks,
// added in the list's order (so the CPU's same loop gives the same bits).
__global__ void b4g_blend_kernel(float **ptr, int n, int off, int cnt) {
  const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x); if (i >= cnt) return;
  float s = 0; for (int b = 0; b < n; b++) s += ptr[b][off + i]; s = s / (float)n; for (int b = 0; b < n; b++) ptr[b][off + i] = s;
}
extern "C" {
int b4g_dims(int *ni, int *no, int *setBytes) { *ni = 0; *no = 0; *setBytes = (int)sizeof(B4Set); return 1; } // a brain's sizes are its own now (B4Set ni, no)
int b4g_init(void) {
  if (g_ready) return 0;
  int n = 0; if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) return -1;
  CK(cudaSetDevice(0)); CK(cudaStreamCreate(&g_st));
  const char *t = getenv("GOD_B4_THREADS"); if (t && *t) { int v = atoi(t); g_threads = v < 64 ? 64 : v > 1024 ? 1024 : v; }
  { cudaFuncAttributes a; // (B26, native/findings/brain_v4_bugs.md) the kernel's registers cap its block below 1024 threads on some GPUs (RTX 3080: 1024 failed to launch, every thought); the most it can launch with is used instead (same bits)
    if (cudaFuncGetAttributes(&a, b4g_kernel) == cudaSuccess && g_threads > a.maxThreadsPerBlock) { const int v = a.maxThreadsPerBlock / 32 * 32; fprintf(stderr, "brain v4 GPU: %d threads a brain is more than this GPU launches the kernel with (%d): %d used\n", g_threads, a.maxThreadsPerBlock, v); g_threads = v; } }
  g_ready = 1; return 0;
}
int b4g_alloc(int nF) { // a place for one brain's block
  int s = -1; for (int i = 0; i < g_top; i++) if (!g_blk[i]) { s = i; break; }
  if (s < 0) { if (g_top >= B4G_MAX) return -1; s = g_top++; }
  if (cudaMalloc(&g_blk[s], (size_t)nF * sizeof(float)) != cudaSuccess) { g_blk[s] = NULL; return -1; }
  g_nF[s] = nF; return s;
}
void b4g_free(int s) { if (s >= 0 && s < g_top && g_blk[s]) { cudaFree(g_blk[s]); g_blk[s] = NULL; } }
int b4g_upload(int s, const float *blk) { CK(cudaMemcpy(g_blk[s], blk, (size_t)g_nF[s] * sizeof(float), cudaMemcpyHostToDevice)); return 0; }
int b4g_download(int s, float *blk) { CK(cudaMemcpy(blk, g_blk[s], (size_t)g_nF[s] * sizeof(float), cudaMemcpyDeviceToHost)); return 0; }
// n thoughts at once. ins[i]: brain i's input (its own B4I_N floats); outs[i]: where its output goes (its B4O_N floats); inN, outN: the
// longest of each among them (each brain's place in the buffers). One copy in, one launch (a block of threads a brain), one copy out,
// queued together; the minds themselves stay on the GPU.
static int g_capIn = 0, g_capOut = 0;
int b4g_run(int n, const int *slots, const B4Set *sets, const float *const *ins, float *const *outs, int inN, int outN) {
  if (n <= 0) return 0;
  if (n > B4G_MAX) return -1;
  if (n > g_cap || inN > g_capIn || outN > g_capOut) { const int cap = (n > g_cap ? n : g_cap) + 64, ci = inN > g_capIn ? inN : g_capIn, co = outN > g_capOut ? outN : g_capOut;
    if (d_ptr) { cudaFree(d_ptr); cudaFree(d_set); cudaFree(d_in); cudaFree(d_out); cudaFreeHost(h_ptr); cudaFreeHost(h_set); cudaFreeHost(h_in); cudaFreeHost(h_out); g_cap = 0; d_ptr = NULL; }
    CK(cudaMalloc(&d_ptr, sizeof(float *) * cap)); CK(cudaMalloc(&d_set, sizeof(B4Set) * cap)); CK(cudaMalloc(&d_in, sizeof(float) * (size_t)cap * ci)); CK(cudaMalloc(&d_out, sizeof(float) * (size_t)cap * co));
    CK(cudaMallocHost(&h_ptr, sizeof(float *) * cap)); CK(cudaMallocHost(&h_set, sizeof(B4Set) * cap)); CK(cudaMallocHost(&h_in, sizeof(float) * (size_t)cap * ci)); CK(cudaMallocHost(&h_out, sizeof(float) * (size_t)cap * co)); g_cap = cap; g_capIn = ci; g_capOut = co; }
  for (int i = 0; i < n; i++) { h_ptr[i] = g_blk[slots[i]]; h_set[i] = sets[i]; memcpy(h_in + (size_t)i * inN, ins[i], sizeof(float) * (size_t)B4I_FLOATS(sets[i].ni, sets[i].no)); }
  CK(cudaMemcpyAsync(d_ptr, h_ptr, sizeof(float *) * n, cudaMemcpyHostToDevice, g_st)); CK(cudaMemcpyAsync(d_set, h_set, sizeof(B4Set) * n, cudaMemcpyHostToDevice, g_st));
  CK(cudaMemcpyAsync(d_in, h_in, sizeof(float) * (size_t)n * inN, cudaMemcpyHostToDevice, g_st));
  b4g_kernel<<<n, g_threads, 0, g_st>>>(d_ptr, d_set, d_in, d_out, inN, outN); CK(cudaGetLastError());
  CK(cudaMemcpyAsync(h_out, d_out, sizeof(float) * (size_t)n * outN, cudaMemcpyDeviceToHost, g_st));
  CK(cudaStreamSynchronize(g_st));
  for (int i = 0; i < n; i++) memcpy(outs[i], h_out + (size_t)i * outN, sizeof(float) * (size_t)B4O_FLOATS(sets[i].no));
  return 0;
}
int b4g_blend(int n, const int *slots, int off, int cnt) { // after a b4g_run of at least n brains (its buffers are used)
  if (n <= 0 || cnt <= 0) return 0; if (n > g_cap) return -1;
  for (int i = 0; i < n; i++) h_ptr[i] = g_blk[slots[i]];
  CK(cudaMemcpyAsync(d_ptr, h_ptr, sizeof(float *) * n, cudaMemcpyHostToDevice, g_st));
  b4g_blend_kernel<<<(cnt + 255) / 256, 256, 0, g_st>>>(d_ptr, n, off, cnt); CK(cudaGetLastError());
  CK(cudaStreamSynchronize(g_st)); return 0;
}
}
