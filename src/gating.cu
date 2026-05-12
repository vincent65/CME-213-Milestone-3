#include <cfloat>
#include <cuda_runtime.h>

#include "../common.h"
#include "gating.h"

namespace {

constexpr int kMaxK = 8;

// One block per token. blockDim = (32, 1, 1) — a single warp.
// The warp cooperatively computes E logits, applies softmax, and selects top-K.
// We assume E <= 32 so all logits fit in a warp lane.
__global__ void gating_kernel(const float* __restrict__ X,
                              const float* __restrict__ Wg,
                              int T, int H, int E, int K,
                              int* __restrict__ expert_ids,
                              float* __restrict__ gate_weights) {
  int t = blockIdx.x;
  if (t >= T) return;

  int lane = threadIdx.x;  // 0..31

  // Step 1: each lane (lane < E) computes one logit by summing X[t,:] * Wg[:,lane]
  float logit = -FLT_MAX;
  if (lane < E) {
    float acc = 0.f;
    const float* xrow = X + size_t(t) * H;
    // Wg is H x E row-major: Wg[h * E + e]
    for (int h = 0; h < H; ++h) acc += xrow[h] * Wg[h * E + lane];
    logit = acc;
  }

  // Step 2: warp-wide max (for stable softmax)
  float vmax = logit;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    float v = __shfl_xor_sync(0xffffffff, vmax, o);
    if (v > vmax) vmax = v;
  }

  // Step 3: exp + warp-wide sum
  float ex = (lane < E) ? __expf(logit - vmax) : 0.f;
  float sum = ex;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    sum += __shfl_xor_sync(0xffffffff, sum, o);
  }
  float p = (lane < E) ? (ex / sum) : 0.f;

  // Step 4: top-K via repeated argmax (E <= 32, K <= 8 → at most 8*log2(32) cheap rounds).
  //         Each round, lane 0 finds argmax via warp shuffle, records it, and we
  //         set the winner's p to -1 so it can't win again.
  // To "broadcast" a write, we mark used lanes by setting p_local to -1 on the winner.
  float p_local = p;
  float topk_w[kMaxK];   // only lane 0 fills these
  int   topk_i[kMaxK];   // only lane 0 fills these
  float renorm = 0.f;
  for (int k = 0; k < K; ++k) {
    float v = p_local;
    int idx = lane;
    // argmax reduction: pair (v, idx)
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      float vo = __shfl_xor_sync(0xffffffff, v, o);
      int io  = __shfl_xor_sync(0xffffffff, idx, o);
      if (vo > v || (vo == v && io < idx)) { v = vo; idx = io; }
    }
    if (lane == 0) {
      topk_w[k] = v;
      topk_i[k] = idx;
      renorm += v;
    }
    // mask out the winner so it can't win the next round
    if (lane == idx) p_local = -1.f;
  }

  // Step 5: lane 0 renormalizes and writes outputs.
  if (lane == 0) {
    float inv = 1.f / renorm;
    for (int k = 0; k < K; ++k) {
      expert_ids[t * K + k]   = topk_i[k];
      gate_weights[t * K + k] = topk_w[k] * inv;
    }
  }
}

}  // namespace

void launch_gating(const float* X, const float* Wg, int T, int H, int E, int K,
                   int* expert_ids, float* gate_weights, cudaStream_t stream) {
  dim3 block(32, 1, 1);
  dim3 grid(T, 1, 1);
  gating_kernel<<<grid, block, 0, stream>>>(X, Wg, T, H, E, K, expert_ids,
                                            gate_weights);
  CHECK_LAUNCH("gating");
}
