#ifndef MOE_GEMM_H_
#define MOE_GEMM_H_

#include <cublas_v2.h>

#include "../common.h"

// Strided-batched FP32 GEMM, row-major:
//   For each b in [0, batch):
//     C[b] = alpha * A[b] @ B[b]   (M x N)
//   A[b] : M x K,  B[b] : K x N,  C[b] : M x N
//   strides are in elements (row-major stride = M*K, K*N, M*N).
void cublas_sgemm_strided_batched_row_major(cublasHandle_t h,
                                            const float* A, const float* B,
                                            float* C, int M, int N, int K,
                                            long long strideA, long long strideB,
                                            long long strideC, int batch,
                                            float alpha, float beta);

// Custom shared-memory tiled FP32 GEMM (row-major). Templated tile size.
//   M, N, K are the global dims. M,N do NOT need to be multiples of BM,BN
//   (boundaries are masked).
template <int BM, int BN, int BK, int TR>
void launch_gemm_tiled(const float* A, const float* B, float* C, int M, int N,
                       int K, cudaStream_t stream = 0);

// Convenience selector: tile ∈ {16,32,64,128}.
void launch_gemm_tiled_by_size(int tile, const float* A, const float* B,
                               float* C, int M, int N, int K,
                               cudaStream_t stream = 0);

#endif  // MOE_GEMM_H_
