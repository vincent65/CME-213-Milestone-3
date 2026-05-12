#include <cuda_runtime.h>

#include "../common.h"
#include "dispatch.h"

// =============================================================================
// Naive dispatch:
//   One thread per (t,k) pair. Each thread reads expert_ids[t,k], does an
//   atomicAdd on a per-expert counter for its own local rank p, then writes
//   X[t,:] to X_e[e*cap + p, :] one scalar at a time. Writes from adjacent
//   threads in a warp go to UNRELATED expert/position destinations → fully
//   uncoalesced global writes. This is the M2-plan baseline.
// =============================================================================
__global__ void k_dispatch_naive(const float* __restrict__ X,
                                 const int* __restrict__ expert_ids,
                                 int T, int H, int K, int E, int capacity,
                                 float* __restrict__ X_e,
                                 int* __restrict__ sorted_token,
                                 int* __restrict__ sorted_slot,
                                 int* __restrict__ dst_pos,
                                 int* __restrict__ counts) {
  int tk = blockIdx.x * blockDim.x + threadIdx.x;
  if (tk >= T * K) return;
  int t = tk / K;
  int k = tk % K;
  int e = expert_ids[tk];
  int p = atomicAdd(&counts[e], 1);
  if (p >= capacity) {
    dst_pos[tk] = -1;
    return;
  }
  int pos = e * capacity + p;
  dst_pos[tk] = pos;
  sorted_token[pos] = t;
  sorted_slot[pos] = k;
  const float* src = X + size_t(t) * H;
  float* dst = X_e + size_t(pos) * H;
  // scalar loop — uncoalesced from a warp perspective
  for (int h = 0; h < H; ++h) dst[h] = src[h];
}

void launch_dispatch_naive(const float* X, const int* expert_ids, int T, int H,
                           int K, int E, int capacity,
                           float* X_e, int* sorted_token, int* sorted_slot,
                           int* dst_pos, int* counts, cudaStream_t stream) {
  // sorted_token/slot must be initialised to -1 by the caller (we zero them
  // here for simplicity).
  CUDA_CHECK(cudaMemsetAsync(sorted_token, 0xff,
                             sizeof(int) * size_t(E) * capacity, stream));
  CUDA_CHECK(cudaMemsetAsync(sorted_slot, 0xff,
                             sizeof(int) * size_t(E) * capacity, stream));
  CUDA_CHECK(cudaMemsetAsync(counts, 0, sizeof(int) * E, stream));
  int threads = 128;
  int blocks = (T * K + threads - 1) / threads;
  k_dispatch_naive<<<blocks, threads, 0, stream>>>(
      X, expert_ids, T, H, K, E, capacity, X_e, sorted_token, sorted_slot,
      dst_pos, counts);
  CHECK_LAUNCH("dispatch_naive");
}

// =============================================================================
// Optimized dispatch (sorted-and-coalesced):
//   Pass 1 (count):   per-expert histogram via atomicAdd.
//   Pass 2 (assign):  per-(t,k) atomicAdd on per-expert running counter to
//                     pick a local rank, then write metadata only (no payload).
//   Pass 3 (copy):    one block per destination slot, threads cooperatively
//                     stream X[src,:] → X_e[pos,:]. With blockDim ≥ 32 the
//                     32 adjacent threads of warp 0 issue contiguous loads
//                     and stores → fully coalesced.
//   We allocate scratch_counter[E] from the caller so we don't re-use counts.
// =============================================================================

__global__ void k_count(const int* __restrict__ expert_ids, int TK,
                        int* __restrict__ counts) {
  int tk = blockIdx.x * blockDim.x + threadIdx.x;
  if (tk >= TK) return;
  atomicAdd(&counts[expert_ids[tk]], 1);
}

__global__ void k_assign(const int* __restrict__ expert_ids, int T, int K,
                         int E, int capacity,
                         int* __restrict__ sorted_token,
                         int* __restrict__ sorted_slot,
                         int* __restrict__ dst_pos,
                         int* __restrict__ scratch_counter) {
  int tk = blockIdx.x * blockDim.x + threadIdx.x;
  if (tk >= T * K) return;
  int t = tk / K;
  int k = tk % K;
  int e = expert_ids[tk];
  int p = atomicAdd(&scratch_counter[e], 1);
  if (p >= capacity) {
    dst_pos[tk] = -1;
    return;
  }
  int pos = e * capacity + p;
  dst_pos[tk] = pos;
  sorted_token[pos] = t;
  sorted_slot[pos] = k;
}

// Block size = blockDim.x = 128 threads (4 warps). Each block copies one row.
__global__ void k_copy(const float* __restrict__ X,
                       const int* __restrict__ sorted_token,
                       int H, int rows_total, float* __restrict__ X_e) {
  int row = blockIdx.x;
  if (row >= rows_total) return;
  int t = sorted_token[row];
  if (t < 0) return;
  const float* src = X + size_t(t) * H;
  float* dst = X_e + size_t(row) * H;
  int tid = threadIdx.x;
  int stride = blockDim.x;
  for (int h = tid; h < H; h += stride) dst[h] = src[h];
}

void launch_dispatch_opt(const float* X, const int* expert_ids, int T, int H,
                         int K, int E, int capacity,
                         float* X_e, int* sorted_token, int* sorted_slot,
                         int* dst_pos, int* counts, int* scratch_counter,
                         cudaStream_t stream) {
  CUDA_CHECK(cudaMemsetAsync(counts, 0, sizeof(int) * E, stream));
  CUDA_CHECK(cudaMemsetAsync(scratch_counter, 0, sizeof(int) * E, stream));
  CUDA_CHECK(cudaMemsetAsync(sorted_token, 0xff,
                             sizeof(int) * size_t(E) * capacity, stream));
  CUDA_CHECK(cudaMemsetAsync(sorted_slot, 0xff,
                             sizeof(int) * size_t(E) * capacity, stream));

  int threads = 128;
  int blocks  = (T * K + threads - 1) / threads;
  k_count<<<blocks, threads, 0, stream>>>(expert_ids, T * K, counts);
  CHECK_LAUNCH("dispatch_count");

  k_assign<<<blocks, threads, 0, stream>>>(
      expert_ids, T, K, E, capacity, sorted_token, sorted_slot, dst_pos,
      scratch_counter);
  CHECK_LAUNCH("dispatch_assign");

  int rows_total = E * capacity;
  k_copy<<<rows_total, 128, 0, stream>>>(X, sorted_token, H, rows_total, X_e);
  CHECK_LAUNCH("dispatch_copy");
}
