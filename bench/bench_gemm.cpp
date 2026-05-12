// GEMM tile-size sweep for the custom tiled FP32 kernel, plus cuBLAS sgemm
// reference. Square problem at M=N=K=4096. Writes results/gemm.csv:
//   kernel,M,N,K,latency_ms,tflops

#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include "../common.h"
#include "../device_buffer.h"
#include "../src/gemm.h"
#include "../timing.h"

namespace {

void random_fill(std::vector<float>& v, unsigned seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> N(0.f, 1.f);
  for (auto& x : v) x = N(rng);
}

float run_kernel(int tile_or_zero, cublasHandle_t h, const float* dA,
                 const float* dB, float* dC, int M, int N, int K, int iters) {
  CudaTimer t;
  // Warmup
  for (int i = 0; i < 3; ++i) {
    if (tile_or_zero == 0) {
      cublas_sgemm_strided_batched_row_major(h, dA, dB, dC, M, N, K,
                                              M * K, K * N, M * N, 1, 1.f,
                                              0.f);
    } else {
      launch_gemm_tiled_by_size(tile_or_zero, dA, dB, dC, M, N, K);
    }
  }
  cudaDeviceSynchronize();
  std::vector<float> times;
  for (int i = 0; i < iters; ++i) {
    t.start();
    if (tile_or_zero == 0) {
      cublas_sgemm_strided_batched_row_major(h, dA, dB, dC, M, N, K,
                                              M * K, K * N, M * N, 1, 1.f,
                                              0.f);
    } else {
      launch_gemm_tiled_by_size(tile_or_zero, dA, dB, dC, M, N, K);
    }
    times.push_back(t.stop());
  }
  std::sort(times.begin(), times.end());
  return times[times.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
  const char* outpath = (argc > 1) ? argv[1] : "results/gemm.csv";
  FILE* csv = std::fopen(outpath, "w");
  if (!csv) {
    std::perror(outpath);
    return 1;
  }
  std::fprintf(csv, "kernel,M,N,K,latency_ms,tflops\n");

  const int M = 4096, N = 4096, K = 4096;
  std::vector<float> hA(size_t(M) * K), hB(size_t(K) * N);
  random_fill(hA, 1);
  random_fill(hB, 2);

  DeviceBuffer<float> dA(M * K), dB(K * N), dC(M * N);
  dA.copy_from_host(hA);
  dB.copy_from_host(hB);

  cublasHandle_t h;
  cublasCreate(&h);

  double flops = 2.0 * double(M) * N * K;

  // cuBLAS reference
  {
    float ms = run_kernel(0, h, dA.data(), dB.data(), dC.data(), M, N, K, 20);
    double tflops = flops / (ms * 1e-3) * 1e-12;
    std::printf("cuBLAS sgemm   %7.3f ms  %6.2f TFLOPS\n", ms, tflops);
    std::fprintf(csv, "cublas_sgemm,%d,%d,%d,%f,%f\n", M, N, K, ms, tflops);
  }
  for (int tile : {16, 32, 64, 128}) {
    float ms = run_kernel(tile, h, dA.data(), dB.data(), dC.data(), M, N, K, 20);
    double tflops = flops / (ms * 1e-3) * 1e-12;
    std::printf("tiled  %3d     %7.3f ms  %6.2f TFLOPS\n", tile, ms, tflops);
    std::fprintf(csv, "tiled_%d,%d,%d,%d,%f,%f\n", tile, M, N, K, ms, tflops);
  }

  std::fclose(csv);
  cublasDestroy(h);
  std::printf("Wrote %s\n", outpath);
  return 0;
}
