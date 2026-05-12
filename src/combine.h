#ifndef MOE_COMBINE_H_
#define MOE_COMBINE_H_

#include "../common.h"

// Gather per-expert outputs back to per-token output, weighted by gate weights.
//   Y_e:           (E*capacity) x H   per-expert MLP output (row-major)
//   dst_pos:       T*K               where each (t,k) lives in Y_e
//                                     (-1 = dropped, no contribution)
//   gate_weights:  T*K
//   Y:             T*H                output (zeroed inside kernel)
void launch_combine(const float* Y_e, const int* dst_pos,
                    const float* gate_weights, int T, int K, int H,
                    float* Y, cudaStream_t stream = 0);

// SiLU(x) = x * sigmoid(x). In-place on an (M*N) row-major buffer.
void launch_silu(float* X, int M, int N, cudaStream_t stream = 0);

#endif  // MOE_COMBINE_H_
