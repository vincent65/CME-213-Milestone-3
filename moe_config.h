#ifndef MOE_CONFIG_H_
#define MOE_CONFIG_H_

#include <cmath>

struct MoEConfig {
  int T;                  // total tokens in batch
  int H;                  // hidden dim
  int I;                  // MLP intermediate dim
  int E;                  // number of experts
  int K;                  // top-K experts per token
  float capacity_factor;  // > 1.0; pads per-expert input to handle imbalance

  // Per-expert capacity = ceil( (T*K / E) * capacity_factor ), rounded up
  // to a multiple of 16 so cuBLAS GEMM batches share M.
  int per_expert_capacity() const {
    double mean = double(T) * K / double(E);
    int c = int(std::ceil(mean * capacity_factor));
    return ((c + 15) / 16) * 16;
  }
};

inline MoEConfig toy_config() {
  return {/*T=*/256, /*H=*/128, /*I=*/512, /*E=*/4, /*K=*/2,
          /*cap=*/1.5f};
}

inline MoEConfig mixtral_like(int T) {
  return {/*T=*/T, /*H=*/4096, /*I=*/14336, /*E=*/8, /*K=*/2,
          /*cap=*/1.25f};
}

#endif  // MOE_CONFIG_H_
