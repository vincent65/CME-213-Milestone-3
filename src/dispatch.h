#ifndef MOE_DISPATCH_H_
#define MOE_DISPATCH_H_

#include "../common.h"

// Both dispatchers consume:
//   X:           T x H        (row-major)
//   expert_ids:  T x K        (int, from gating)
// and produce:
//   X_e:         (E*capacity) x H   (row-major)  per-expert input rows packed.
//                Slots beyond the actual count are not written; combine ignores
//                them by checking sorted_token[slot] == -1.
//   sorted_token: E*capacity         (int)       global token id for each slot;
//                                                -1 for unused/overflow slots.
//   sorted_slot:  E*capacity         (int)       which top-K slot (0..K-1).
//   dst_pos:      T*K               (int)       output position for each (t,k)
//                                                (= e*capacity + local_rank);
//                                                -1 if dropped due to overflow.
//   counts:       E                 (int)       actual tokens per expert.
//
// Naive: one thread per (t,k); uncoalesced scalar writes.
// Optimized: counting sort → coalesced cooperative copy.

void launch_dispatch_naive(const float* X, const int* expert_ids, int T, int H,
                           int K, int E, int capacity,
                           float* X_e, int* sorted_token, int* sorted_slot,
                           int* dst_pos, int* counts,
                           cudaStream_t stream = 0);

void launch_dispatch_opt(const float* X, const int* expert_ids, int T, int H,
                         int K, int E, int capacity,
                         float* X_e, int* sorted_token, int* sorted_slot,
                         int* dst_pos, int* counts, int* scratch_counter,
                         cudaStream_t stream = 0);

#endif  // MOE_DISPATCH_H_
