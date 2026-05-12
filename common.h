#ifndef MOE_COMMON_H_
#define MOE_COMMON_H_

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>

#include <cuda_runtime.h>

using nn_real = float;

#define CUDA_CHECK(call)                                                     \
  do {                                                                       \
    cudaError_t _err = (call);                                               \
    if (_err != cudaSuccess) {                                               \
      std::cerr << "CUDA Error: " << cudaGetErrorString(_err) << " at "      \
                << __FILE__ << ":" << __LINE__ << std::endl;                 \
      std::exit(int(_err));                                                  \
    }                                                                        \
  } while (0)

#define CHECK_LAUNCH(msg)                                                    \
  do {                                                                       \
    cudaError_t _err = cudaGetLastError();                                   \
    if (_err != cudaSuccess) {                                               \
      std::cerr << "Launch error (" << (msg) << "): "                        \
                << cudaGetErrorString(_err) << " at " << __FILE__ << ":"     \
                << __LINE__ << std::endl;                                    \
      std::exit(int(_err));                                                  \
    }                                                                        \
  } while (0)

#define CUBLAS_CHECK(call)                                                   \
  do {                                                                       \
    cublasStatus_t _s = (call);                                              \
    if (_s != CUBLAS_STATUS_SUCCESS) {                                       \
      std::cerr << "cuBLAS error " << int(_s) << " at " << __FILE__ << ":"   \
                << __LINE__ << std::endl;                                    \
      std::exit(1);                                                          \
    }                                                                        \
  } while (0)

#endif  // MOE_COMMON_H_
