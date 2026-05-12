#ifndef MOE_TIMING_H_
#define MOE_TIMING_H_

#include <cuda_runtime.h>

#include "common.h"

struct CudaTimer {
  cudaEvent_t start_, stop_;
  CudaTimer() {
    CUDA_CHECK(cudaEventCreate(&start_));
    CUDA_CHECK(cudaEventCreate(&stop_));
  }
  ~CudaTimer() {
    cudaEventDestroy(start_);
    cudaEventDestroy(stop_);
  }
  void start() { CUDA_CHECK(cudaEventRecord(start_)); }
  // returns elapsed ms since start()
  float stop() {
    CUDA_CHECK(cudaEventRecord(stop_));
    CUDA_CHECK(cudaEventSynchronize(stop_));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start_, stop_));
    return ms;
  }
};

#endif  // MOE_TIMING_H_
