#ifndef MOE_GATING_H_
#define MOE_GATING_H_

#include "../common.h"

// Inputs (device pointers, row-major):
//   X:  T x H
//   Wg: H x E
// Outputs:
//   expert_ids:    T x K  (int)
//   gate_weights:  T x K  (float)
// K must be <= 8 (we hand-unroll the top-K).  E must be <= 32.
void launch_gating(const float* X, const float* Wg, int T, int H, int E, int K,
                   int* expert_ids, float* gate_weights,
                   cudaStream_t stream = 0);

#endif  // MOE_GATING_H_
