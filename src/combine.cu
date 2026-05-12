#include <cuda_runtime.h>

#include "../common.h"
#include "combine.h"

// One block per output token. Threads cooperatively zero Y[t,:] then
// accumulate up to K weighted contributions from Y_e.
__global__ void k_combine(const float* __restrict__ Y_e,
                          const int* __restrict__ dst_pos,
                          const float* __restrict__ gate_weights, int T, int K,
                          int H, float* __restrict__ Y) {
  int t = blockIdx.x;
  if (t >= T) return;
  int tid = threadIdx.x;
  int stride = blockDim.x;
  float* yrow = Y + size_t(t) * H;

  // Zero out
  for (int h = tid; h < H; h += stride) yrow[h] = 0.f;
  __syncthreads();

  for (int k = 0; k < K; ++k) {
    int pos = dst_pos[t * K + k];
    if (pos < 0) continue;
    float w = gate_weights[t * K + k];
    const float* src = Y_e + size_t(pos) * H;
    for (int h = tid; h < H; h += stride) yrow[h] += w * src[h];
  }
}

void launch_combine(const float* Y_e, const int* dst_pos,
                    const float* gate_weights, int T, int K, int H,
                    float* Y, cudaStream_t stream) {
  k_combine<<<T, 128, 0, stream>>>(Y_e, dst_pos, gate_weights, T, K, H, Y);
  CHECK_LAUNCH("combine");
}

// ---- SiLU ----------------------------------------------------------------
__global__ void k_silu(float* X, size_t N) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= N) return;
  float v = X[i];
  // numerically stable sigmoid: 1 / (1 + exp(-v))
  float s = 1.f / (1.f + __expf(-v));
  X[i] = v * s;
}

void launch_silu(float* X, int M, int N, cudaStream_t stream) {
  size_t total = size_t(M) * N;
  int threads = 256;
  size_t blocks = (total + threads - 1) / threads;
  k_silu<<<blocks, threads, 0, stream>>>(X, total);
  CHECK_LAUNCH("silu");
}
