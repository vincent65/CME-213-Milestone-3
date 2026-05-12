#include <cublas_v2.h>
#include <cuda_runtime.h>

#include "../common.h"
#include "../timing.h"
#include "combine.h"
#include "dispatch.h"
#include "gating.h"
#include "gemm.h"
#include "moe_forward.h"

void MoEDeviceState::allocate(const MoEConfig& c) {
  cfg = c;
  capacity = c.per_expert_capacity();

  X.resize(size_t(c.T) * c.H);
  Wg.resize(size_t(c.H) * c.E);
  W1_all.resize(size_t(c.E) * c.H * c.I);
  W2_all.resize(size_t(c.E) * c.I * c.H);
  Y.resize(size_t(c.T) * c.H);

  expert_ids.resize(size_t(c.T) * c.K);
  gate_weights.resize(size_t(c.T) * c.K);

  X_e.resize(size_t(c.E) * capacity * c.H);
  H1.resize(size_t(c.E) * capacity * c.I);
  Y_e.resize(size_t(c.E) * capacity * c.H);

  sorted_token.resize(size_t(c.E) * capacity);
  sorted_slot.resize(size_t(c.E) * capacity);
  dst_pos.resize(size_t(c.T) * c.K);
  counts.resize(size_t(c.E));
  scratch.resize(size_t(c.E));
}

StageTimes moe_forward(cublasHandle_t handle, MoEDeviceState& s,
                       int dispatch_kind) {
  StageTimes t;
  const MoEConfig& c = s.cfg;
  int cap = s.capacity;
  int M = c.E * cap;  // total rows fed into each expert MLP layer

  CudaTimer tg, td, tm1, ta, tm2, tc, total;
  total.start();

  // ---- 1. Gating ----
  tg.start();
  launch_gating(s.X.data(), s.Wg.data(), c.T, c.H, c.E, c.K,
                s.expert_ids.data(), s.gate_weights.data());
  t.gating_ms = tg.stop();

  // ---- 2. Dispatch ----
  td.start();
  if (dispatch_kind == 0) {
    launch_dispatch_naive(s.X.data(), s.expert_ids.data(), c.T, c.H, c.K, c.E,
                          cap, s.X_e.data(), s.sorted_token.data(),
                          s.sorted_slot.data(), s.dst_pos.data(),
                          s.counts.data());
  } else {
    launch_dispatch_opt(s.X.data(), s.expert_ids.data(), c.T, c.H, c.K, c.E,
                        cap, s.X_e.data(), s.sorted_token.data(),
                        s.sorted_slot.data(), s.dst_pos.data(),
                        s.counts.data(), s.scratch.data());
  }
  t.dispatch_ms = td.stop();

  // ---- 3. GEMM W1: H1 = X_e @ W1, batched over experts ----
  // X_e: (E*cap)*H,  W1: E*H*I,  H1: (E*cap)*I
  // We want strided batched: per-expert (cap, H) @ (H, I) = (cap, I).
  tm1.start();
  cublas_sgemm_strided_batched_row_major(
      handle, s.X_e.data(), s.W1_all.data(), s.H1.data(),
      /*M=*/cap, /*N=*/c.I, /*K=*/c.H,
      /*strideA=*/size_t(cap) * c.H,
      /*strideB=*/size_t(c.H) * c.I,
      /*strideC=*/size_t(cap) * c.I, c.E, 1.f, 0.f);
  t.gemm1_ms = tm1.stop();

  // ---- 4. Activation (SiLU in place on H1) ----
  ta.start();
  launch_silu(s.H1.data(), M, c.I);
  t.silu_ms = ta.stop();

  // ---- 5. GEMM W2: Y_e = H1 @ W2 ----
  tm2.start();
  cublas_sgemm_strided_batched_row_major(
      handle, s.H1.data(), s.W2_all.data(), s.Y_e.data(),
      /*M=*/cap, /*N=*/c.H, /*K=*/c.I,
      /*strideA=*/size_t(cap) * c.I,
      /*strideB=*/size_t(c.I) * c.H,
      /*strideC=*/size_t(cap) * c.H, c.E, 1.f, 0.f);
  t.gemm2_ms = tm2.stop();

  // ---- 6. Combine ----
  tc.start();
  launch_combine(s.Y_e.data(), s.dst_pos.data(), s.gate_weights.data(), c.T,
                 c.K, c.H, s.Y.data());
  t.combine_ms = tc.stop();

  t.total_ms = total.stop();
  return t;
}
