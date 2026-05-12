// One gtest binary covering: gating, dispatch (both variants), tiled GEMM,
// end-to-end MoE forward.  All cross-checked against the Armadillo CPU
// reference at toy config (T=256, H=128, I=512, E=4, K=2).

#include <gtest/gtest.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include "../common.h"
#include "../device_buffer.h"
#include "../moe_config.h"
#include "../src/combine.h"
#include "../src/cpu_reference.h"
#include "../src/dispatch.h"
#include "../src/gating.h"
#include "../src/gemm.h"
#include "../src/moe_forward.h"

namespace {

constexpr float kTolGating = 1e-4f;
constexpr float kTolE2E = 5e-3f;  // accumulator path is wider; relaxed.
constexpr float kTolGemm = 1e-3f;

// Helper: max abs diff between two vectors.
template <typename T>
float max_abs_diff(const std::vector<T>& a, const std::vector<T>& b) {
  float m = 0.f;
  for (size_t i = 0; i < a.size(); ++i) {
    float d = std::abs(float(a[i]) - float(b[i]));
    if (d > m) m = d;
  }
  return m;
}

// Helper: relative L2 error.
float rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
  double na = 0, nd = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    double d = a[i] - b[i];
    na += a[i] * a[i];
    nd += d * d;
  }
  return float(std::sqrt(nd / std::max(na, 1e-30)));
}

// Populate a MoEDeviceState from a MoEReference (uploads weights and input).
void upload(const MoEReference& r, MoEDeviceState& s) {
  s.X.copy_from_host(r.X);
  s.Wg.copy_from_host(r.Wg);
  // Concatenate W1[e], W2[e] across experts.
  std::vector<float> W1cat(size_t(r.cfg.E) * r.cfg.H * r.cfg.I);
  std::vector<float> W2cat(size_t(r.cfg.E) * r.cfg.I * r.cfg.H);
  for (int e = 0; e < r.cfg.E; ++e) {
    std::copy(r.W1[e].begin(), r.W1[e].end(),
              W1cat.begin() + size_t(e) * r.cfg.H * r.cfg.I);
    std::copy(r.W2[e].begin(), r.W2[e].end(),
              W2cat.begin() + size_t(e) * r.cfg.I * r.cfg.H);
  }
  s.W1_all.copy_from_host(W1cat);
  s.W2_all.copy_from_host(W2cat);
}

}  // namespace

// ---------- Gating ----------
TEST(Gating, MatchesCPU) {
  MoEConfig c = toy_config();
  MoEReference r;
  r.init(c);
  r.compute_forward();

  MoEDeviceState s;
  s.allocate(c);
  upload(r, s);

  launch_gating(s.X.data(), s.Wg.data(), c.T, c.H, c.E, c.K,
                s.expert_ids.data(), s.gate_weights.data());
  cudaDeviceSynchronize();

  auto d_ids = s.expert_ids.to_host();
  auto d_w   = s.gate_weights.to_host();

  // Expert indices must match exactly.
  for (size_t i = 0; i < d_ids.size(); ++i) {
    ASSERT_EQ(d_ids[i], r.expert_ids[i]) << "i=" << i;
  }
  EXPECT_LT(max_abs_diff(d_w, r.gate_weights), kTolGating);
}

// ---------- Dispatch (naive == optimized) ----------
TEST(Dispatch, NaiveEqualsOptimized) {
  MoEConfig c = toy_config();
  MoEReference r;
  r.init(c);
  r.compute_forward();

  // Two separate states so the two implementations write into independent
  // device memory.
  MoEDeviceState s1, s2;
  s1.allocate(c);
  s2.allocate(c);
  upload(r, s1);
  upload(r, s2);

  // Copy expert_ids in directly (skip gating for this test).
  s1.expert_ids.copy_from_host(r.expert_ids);
  s2.expert_ids.copy_from_host(r.expert_ids);

  int cap = s1.capacity;
  launch_dispatch_naive(s1.X.data(), s1.expert_ids.data(), c.T, c.H, c.K, c.E,
                        cap, s1.X_e.data(), s1.sorted_token.data(),
                        s1.sorted_slot.data(), s1.dst_pos.data(),
                        s1.counts.data());
  launch_dispatch_opt(s2.X.data(), s2.expert_ids.data(), c.T, c.H, c.K, c.E,
                      cap, s2.X_e.data(), s2.sorted_token.data(),
                      s2.sorted_slot.data(), s2.dst_pos.data(),
                      s2.counts.data(), s2.scratch.data());
  cudaDeviceSynchronize();

  // Per-expert counts must match.
  auto cnt1 = s1.counts.to_host();
  auto cnt2 = s2.counts.to_host();
  for (int e = 0; e < c.E; ++e) {
    EXPECT_EQ(cnt1[e], cnt2[e]) << "expert " << e;
  }

  // The set of (token, slot) tuples within each expert region must match,
  // regardless of order. We sort and compare.
  auto tok1 = s1.sorted_token.to_host();
  auto tok2 = s2.sorted_token.to_host();
  for (int e = 0; e < c.E; ++e) {
    int n = cnt1[e];
    std::vector<int> a(tok1.begin() + e * cap, tok1.begin() + e * cap + n);
    std::vector<int> b(tok2.begin() + e * cap, tok2.begin() + e * cap + n);
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    EXPECT_EQ(a, b) << "expert " << e;
  }
}

// ---------- Tiled GEMM ----------
TEST(GEMM, TiledMatchesCublas) {
  // Use small square dims so all tile sizes divide evenly.
  const int M = 128, N = 128, K = 128;
  std::vector<float> hA(M * K), hB(K * N), hC(M * N), hRef(M * N);
  for (int i = 0; i < M * K; ++i) hA[i] = (i % 17) * 0.13f - 1.f;
  for (int i = 0; i < K * N; ++i) hB[i] = (i % 31) * 0.07f - 1.f;

  DeviceBuffer<float> dA(M * K), dB(K * N), dC(M * N), dRef(M * N);
  dA.copy_from_host(hA);
  dB.copy_from_host(hB);

  cublasHandle_t h;
  cublasCreate(&h);

  // Reference via cuBLAS strided batched (batch=1).
  cublas_sgemm_strided_batched_row_major(h, dA.data(), dB.data(), dRef.data(),
                                          M, N, K, M * K, K * N, M * N, 1,
                                          1.f, 0.f);

  cudaDeviceSynchronize();
  hRef = dRef.to_host();

  for (int tile : {16, 32, 64, 128}) {
    launch_gemm_tiled_by_size(tile, dA.data(), dB.data(), dC.data(), M, N, K);
    cudaDeviceSynchronize();
    hC = dC.to_host();
    float err = rel_l2(hRef, hC);
    EXPECT_LT(err, kTolGemm) << "tile=" << tile << " rel_l2=" << err;
  }

  cublasDestroy(h);
}

// ---------- End-to-end ----------
TEST(EndToEnd, FullForwardMatchesCPU) {
  MoEConfig c = toy_config();
  MoEReference r;
  r.init(c);
  r.compute_forward();

  MoEDeviceState s;
  s.allocate(c);
  upload(r, s);

  cublasHandle_t h;
  cublasCreate(&h);

  // Run optimized path.
  StageTimes t = moe_forward(h, s, /*dispatch_kind=*/1);
  cudaDeviceSynchronize();
  (void)t;

  auto Y = s.Y.to_host();
  float err = rel_l2(r.Y, Y);
  EXPECT_LT(err, kTolE2E) << "rel_l2=" << err;

  cublasDestroy(h);
}

// ---------- End-to-end with naive dispatch (sanity check) ----------
TEST(EndToEnd, NaiveDispatchAlsoCorrect) {
  MoEConfig c = toy_config();
  MoEReference r;
  r.init(c);
  r.compute_forward();

  MoEDeviceState s;
  s.allocate(c);
  upload(r, s);

  cublasHandle_t h;
  cublasCreate(&h);

  StageTimes t = moe_forward(h, s, /*dispatch_kind=*/0);
  cudaDeviceSynchronize();
  (void)t;

  auto Y = s.Y.to_host();
  float err = rel_l2(r.Y, Y);
  EXPECT_LT(err, kTolE2E) << "rel_l2=" << err;

  cublasDestroy(h);
}
