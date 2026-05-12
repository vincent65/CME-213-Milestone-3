// Benchmarks naive vs optimized dispatch latency on a Mixtral-scale config.
// Writes results/dispatch.csv:
//   T,naive_median_ms,naive_p10_ms,naive_p90_ms,opt_median_ms,opt_p10_ms,opt_p90_ms

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include <cuda_runtime.h>

#include "../common.h"
#include "../device_buffer.h"
#include "../moe_config.h"
#include "../src/cpu_reference.h"
#include "../src/dispatch.h"
#include "../src/moe_forward.h"
#include "../timing.h"

namespace {

float median(std::vector<float>& v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
float percentile(std::vector<float>& v, double p) {
  // assumes already sorted
  size_t i = std::min(v.size() - 1, size_t(p * v.size()));
  return v[i];
}

// Dispatch-only slim allocation: only the buffers the dispatchers touch.
// Avoids paying for W1, W2, H1, Y_e which the e2e state would allocate.
struct DispatchScratch {
  int T, H, K, E, capacity;
  DeviceBuffer<float> X;
  DeviceBuffer<int>   expert_ids;
  DeviceBuffer<float> X_e;
  DeviceBuffer<int>   sorted_token;
  DeviceBuffer<int>   sorted_slot;
  DeviceBuffer<int>   dst_pos;
  DeviceBuffer<int>   counts;
  DeviceBuffer<int>   scratch;
  void allocate(const MoEConfig& c) {
    T = c.T; H = c.H; K = c.K; E = c.E;
    capacity = c.per_expert_capacity();
    X.resize(size_t(T) * H);
    expert_ids.resize(size_t(T) * K);
    X_e.resize(size_t(E) * capacity * H);
    sorted_token.resize(size_t(E) * capacity);
    sorted_slot.resize(size_t(E) * capacity);
    dst_pos.resize(size_t(T) * K);
    counts.resize(E);
    scratch.resize(E);
  }
};

void run_one(int T_value, FILE* csv) {
  MoEConfig c = mixtral_like(T_value);

  DispatchScratch s_naive, s_opt;
  s_naive.allocate(c);
  s_opt.allocate(c);

  // Random X + expert_ids on host (we don't care about real routing for a
  // dispatch bench; we just need realistic expert distribution).
  std::mt19937 rng(0xC0FFEE);
  std::uniform_int_distribution<int> exp_dist(0, c.E - 1);

  std::vector<float> hX(size_t(c.T) * c.H);
  for (auto& x : hX) x = (rng() % 1000) * 1e-3f - 0.5f;
  std::vector<int> hIds(size_t(c.T) * c.K);
  for (auto& e : hIds) e = exp_dist(rng);

  s_naive.X.copy_from_host(hX);
  s_opt.X.copy_from_host(hX);
  s_naive.expert_ids.copy_from_host(hIds);
  s_opt.expert_ids.copy_from_host(hIds);
  int cap = s_naive.capacity;

  // Warmup.
  for (int i = 0; i < 5; ++i) {
    launch_dispatch_naive(s_naive.X.data(), s_naive.expert_ids.data(), c.T,
                          c.H, c.K, c.E, cap, s_naive.X_e.data(),
                          s_naive.sorted_token.data(),
                          s_naive.sorted_slot.data(), s_naive.dst_pos.data(),
                          s_naive.counts.data());
    launch_dispatch_opt(s_opt.X.data(), s_opt.expert_ids.data(), c.T, c.H,
                        c.K, c.E, cap, s_opt.X_e.data(),
                        s_opt.sorted_token.data(), s_opt.sorted_slot.data(),
                        s_opt.dst_pos.data(), s_opt.counts.data(),
                        s_opt.scratch.data());
  }
  cudaDeviceSynchronize();

  const int iters = 50;
  std::vector<float> tn, to;
  CudaTimer t;
  for (int i = 0; i < iters; ++i) {
    t.start();
    launch_dispatch_naive(s_naive.X.data(), s_naive.expert_ids.data(), c.T,
                          c.H, c.K, c.E, cap, s_naive.X_e.data(),
                          s_naive.sorted_token.data(),
                          s_naive.sorted_slot.data(), s_naive.dst_pos.data(),
                          s_naive.counts.data());
    tn.push_back(t.stop());
    t.start();
    launch_dispatch_opt(s_opt.X.data(), s_opt.expert_ids.data(), c.T, c.H,
                        c.K, c.E, cap, s_opt.X_e.data(),
                        s_opt.sorted_token.data(), s_opt.sorted_slot.data(),
                        s_opt.dst_pos.data(), s_opt.counts.data(),
                        s_opt.scratch.data());
    to.push_back(t.stop());
  }

  std::sort(tn.begin(), tn.end());
  std::sort(to.begin(), to.end());
  float n_med = tn[tn.size() / 2];
  float n_p10 = percentile(tn, 0.10);
  float n_p90 = percentile(tn, 0.90);
  float o_med = to[to.size() / 2];
  float o_p10 = percentile(to, 0.10);
  float o_p90 = percentile(to, 0.90);

  std::printf("T=%6d  naive %7.3f ms  opt %7.3f ms  speedup %.2fx\n",
              T_value, n_med, o_med, n_med / o_med);
  std::fprintf(csv, "%d,%f,%f,%f,%f,%f,%f\n", T_value, n_med, n_p10, n_p90,
               o_med, o_p10, o_p90);
}

}  // namespace

int main(int argc, char** argv) {
  const char* outpath = (argc > 1) ? argv[1] : "results/dispatch.csv";
  FILE* csv = std::fopen(outpath, "w");
  if (!csv) {
    std::perror(outpath);
    return 1;
  }
  std::fprintf(csv,
               "T,naive_median_ms,naive_p10_ms,naive_p90_ms,"
               "opt_median_ms,opt_p10_ms,opt_p90_ms\n");
  for (int T : {512, 2048, 8192, 32768}) {
    run_one(T, csv);
  }
  std::fclose(csv);
  std::printf("Wrote %s\n", outpath);
  return 0;
}
