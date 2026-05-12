#ifndef MOE_FORWARD_H_
#define MOE_FORWARD_H_

#include <cublas_v2.h>
#include <vector>

#include "../common.h"
#include "../device_buffer.h"
#include "../moe_config.h"

// Device-side scratch buffers for one MoE forward pass.
// Sized for cfg.T, cfg.E, cfg.K, cfg.H, cfg.I and cfg.per_expert_capacity().
struct MoEDeviceState {
  MoEConfig cfg;
  int capacity;

  DeviceBuffer<float> X;        // T*H
  DeviceBuffer<float> Wg;       // H*E
  DeviceBuffer<float> W1_all;   // E*H*I (concat)
  DeviceBuffer<float> W2_all;   // E*I*H (concat)
  DeviceBuffer<float> Y;        // T*H

  DeviceBuffer<int>   expert_ids;     // T*K
  DeviceBuffer<float> gate_weights;   // T*K

  DeviceBuffer<float> X_e;      // (E*cap) * H
  DeviceBuffer<float> H1;       // (E*cap) * I
  DeviceBuffer<float> Y_e;      // (E*cap) * H
  DeviceBuffer<int>   sorted_token;   // E*cap
  DeviceBuffer<int>   sorted_slot;    // E*cap
  DeviceBuffer<int>   dst_pos;        // T*K
  DeviceBuffer<int>   counts;         // E
  DeviceBuffer<int>   scratch;        // E

  void allocate(const MoEConfig& c);
};

struct StageTimes {
  float gating_ms = 0;
  float dispatch_ms = 0;
  float gemm1_ms = 0;
  float silu_ms = 0;
  float gemm2_ms = 0;
  float combine_ms = 0;
  float total_ms = 0;
};

// dispatch_kind: 0 = naive, 1 = optimized.
// Returns per-stage timings (CUDA events).
StageTimes moe_forward(cublasHandle_t handle, MoEDeviceState& s,
                       int dispatch_kind);

#endif  // MOE_FORWARD_H_
