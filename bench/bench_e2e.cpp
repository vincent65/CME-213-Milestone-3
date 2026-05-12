// End-to-end MoE forward, Mixtral-scale, per-stage timing.
// Writes results/e2e.csv:
//   T,dispatch_kind,gating_ms,dispatch_ms,gemm1_ms,silu_ms,gemm2_ms,combine_ms,total_ms

#include <cstdio>
#include <random>
#include <vector>

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include "../common.h"
#include "../device_buffer.h"
#include "../moe_config.h"
#include "../src/moe_forward.h"

namespace {

void random_fill(std::vector<float>& v, unsigned seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> N(0.f, 1.f);
  for (auto& x : v) x = N(rng) * 0.05f;
}

}  // namespace

int main(int argc, char** argv) {
  const char* outpath = (argc > 1) ? argv[1] : "results/e2e.csv";
  FILE* csv = std::fopen(outpath, "w");
  if (!csv) {
    std::perror(outpath);
    return 1;
  }
  std::fprintf(csv,
               "T,dispatch_kind,gating_ms,dispatch_ms,gemm1_ms,silu_ms,"
               "gemm2_ms,combine_ms,total_ms\n");

  cublasHandle_t h;
  cublasCreate(&h);

  for (int T : {512, 2048, 8192}) {
    MoEConfig c = mixtral_like(T);
    MoEDeviceState s;
    s.allocate(c);

    std::vector<float> hX(size_t(c.T) * c.H);
    std::vector<float> hWg(size_t(c.H) * c.E);
    std::vector<float> hW1(size_t(c.E) * c.H * c.I);
    std::vector<float> hW2(size_t(c.E) * c.I * c.H);
    random_fill(hX, 1);
    random_fill(hWg, 2);
    random_fill(hW1, 3);
    random_fill(hW2, 4);
    s.X.copy_from_host(hX);
    s.Wg.copy_from_host(hWg);
    s.W1_all.copy_from_host(hW1);
    s.W2_all.copy_from_host(hW2);

    // Warmup
    for (int i = 0; i < 3; ++i) {
      moe_forward(h, s, 0);
      moe_forward(h, s, 1);
    }
    cudaDeviceSynchronize();

    const int iters = 10;
    auto accumulate = [&](int kind) {
      StageTimes acc{};
      for (int i = 0; i < iters; ++i) {
        StageTimes t = moe_forward(h, s, kind);
        acc.gating_ms   += t.gating_ms;
        acc.dispatch_ms += t.dispatch_ms;
        acc.gemm1_ms    += t.gemm1_ms;
        acc.silu_ms     += t.silu_ms;
        acc.gemm2_ms    += t.gemm2_ms;
        acc.combine_ms  += t.combine_ms;
        acc.total_ms    += t.total_ms;
      }
      acc.gating_ms /= iters;
      acc.dispatch_ms /= iters;
      acc.gemm1_ms /= iters;
      acc.silu_ms /= iters;
      acc.gemm2_ms /= iters;
      acc.combine_ms /= iters;
      acc.total_ms /= iters;
      return acc;
    };

    StageTimes n = accumulate(0);
    StageTimes o = accumulate(1);
    std::printf("T=%5d naive total %7.2f ms (disp %6.2f) | opt total %7.2f ms (disp %6.2f)\n",
                T, n.total_ms, n.dispatch_ms, o.total_ms, o.dispatch_ms);
    std::fprintf(csv, "%d,naive,%f,%f,%f,%f,%f,%f,%f\n", T, n.gating_ms,
                 n.dispatch_ms, n.gemm1_ms, n.silu_ms, n.gemm2_ms,
                 n.combine_ms, n.total_ms);
    std::fprintf(csv, "%d,opt,%f,%f,%f,%f,%f,%f,%f\n", T, o.gating_ms,
                 o.dispatch_ms, o.gemm1_ms, o.silu_ms, o.gemm2_ms,
                 o.combine_ms, o.total_ms);
  }

  cublasDestroy(h);
  std::fclose(csv);
  std::printf("Wrote %s\n", outpath);
  return 0;
}
