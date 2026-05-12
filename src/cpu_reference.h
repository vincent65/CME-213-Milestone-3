#ifndef MOE_CPU_REFERENCE_H_
#define MOE_CPU_REFERENCE_H_

#include <vector>

#include "../moe_config.h"

// Seeded host arrays. All matrices are row-major dense float.
//   X:        T x H
//   Wg:       H x E    (router)
//   W1[e]:    H x I    (expert e, first MLP layer)
//   W2[e]:    I x H    (expert e, second MLP layer)
// Outputs:
//   Y:                 T x H
//   expert_ids:        T x K  (which experts each token routed to)
//   gate_weights:      T x K  (renormalized softmax weights for top-K)
struct MoEReference {
  MoEConfig cfg;

  std::vector<float> X;             // T*H
  std::vector<float> Wg;            // H*E
  std::vector<std::vector<float>>
      W1;  // E vectors of H*I
  std::vector<std::vector<float>>
      W2;  // E vectors of I*H

  std::vector<int> expert_ids;      // T*K
  std::vector<float> gate_weights;  // T*K
  std::vector<float> Y;             // T*H

  // Seed all weights and inputs using arma_rng::set_seed(seed)
  void init(const MoEConfig& cfg, unsigned seed = 42);

  // Compute Y on the CPU, fills expert_ids, gate_weights, Y in place.
  void compute_forward();
};

#endif  // MOE_CPU_REFERENCE_H_
