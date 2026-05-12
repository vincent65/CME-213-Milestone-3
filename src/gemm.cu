#include <cublas_v2.h>
#include <cuda_runtime.h>

#include "../common.h"
#include "gemm.h"

// =============================================================================
// cuBLAS strided-batched FP32 GEMM, row-major.
//
// Row-major C[M,N] = A[M,K] @ B[K,N] is equivalent (in column-major) to
//   C^T = B^T @ A^T.
// So we swap A and B and the dims when calling cuBLAS (which is column-major).
// =============================================================================
void cublas_sgemm_strided_batched_row_major(cublasHandle_t h,
                                            const float* A, const float* B,
                                            float* C, int M, int N, int K,
                                            long long strideA, long long strideB,
                                            long long strideC, int batch,
                                            float alpha, float beta) {
  // cuBLAS sees: op_A_cm = N, op_B_cm = N
  //   m_cublas = N (rows of B_cm), n_cublas = M (cols of A_cm),
  //   k_cublas = K (shared dim).
  //   lda = N (rows of B_cm = K's "ld" for B passed as A_cm)
  //   ldb = K (rows of A_cm)
  //   ldc = N
  CUBLAS_CHECK(cublasSgemmStridedBatched(
      h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha,
      /* A_cm = B_rm */ B, /*lda=*/N, /*strideA=*/strideB,
      /* B_cm = A_rm */ A, /*ldb=*/K, /*strideB=*/strideA, &beta,
      C, /*ldc=*/N, /*strideC=*/strideC, batch));
}

// =============================================================================
// Custom tiled FP32 GEMM, row-major.
// Block dimensions: blockDim = (BN/TR, BM/TR), so each thread computes a
// TR×TR sub-tile of C in registers. BK is the K-dimension tile (set to 16).
// =============================================================================
template <int BM, int BN, int BK, int TR>
__global__ void k_gemm_tiled(const float* __restrict__ A,
                             const float* __restrict__ B,
                             float* __restrict__ C, int M, int N, int K) {
  __shared__ float sA[BM][BK];
  __shared__ float sB[BK][BN];

  int tx = threadIdx.x;   // 0..(BN/TR - 1)
  int ty = threadIdx.y;   // 0..(BM/TR - 1)
  int bx = blockIdx.x;    // tile column
  int by = blockIdx.y;    // tile row
  int nthreads = (BM / TR) * (BN / TR);
  int tid = ty * (BN / TR) + tx;

  float acc[TR][TR];
  #pragma unroll
  for (int i = 0; i < TR; ++i)
    #pragma unroll
    for (int j = 0; j < TR; ++j) acc[i][j] = 0.f;

  for (int kb = 0; kb < K; kb += BK) {
    // Load A tile (BM × BK) cooperatively.
    constexpr int A_tile = BM * BK;
    #pragma unroll
    for (int idx = tid; idx < A_tile; idx += nthreads) {
      int r = idx / BK;
      int c = idx % BK;
      int gr = by * BM + r;
      int gc = kb + c;
      sA[r][c] = (gr < M && gc < K) ? A[size_t(gr) * K + gc] : 0.f;
    }
    // Load B tile (BK × BN) cooperatively.
    constexpr int B_tile = BK * BN;
    #pragma unroll
    for (int idx = tid; idx < B_tile; idx += nthreads) {
      int r = idx / BN;
      int c = idx % BN;
      int gr = kb + r;
      int gc = bx * BN + c;
      sB[r][c] = (gr < K && gc < N) ? B[size_t(gr) * N + gc] : 0.f;
    }
    __syncthreads();

    #pragma unroll
    for (int kk = 0; kk < BK; ++kk) {
      float a_reg[TR], b_reg[TR];
      #pragma unroll
      for (int i = 0; i < TR; ++i) a_reg[i] = sA[ty * TR + i][kk];
      #pragma unroll
      for (int j = 0; j < TR; ++j) b_reg[j] = sB[kk][tx * TR + j];
      #pragma unroll
      for (int i = 0; i < TR; ++i)
        #pragma unroll
        for (int j = 0; j < TR; ++j) acc[i][j] += a_reg[i] * b_reg[j];
    }
    __syncthreads();
  }

  int row0 = by * BM + ty * TR;
  int col0 = bx * BN + tx * TR;
  #pragma unroll
  for (int i = 0; i < TR; ++i) {
    int r = row0 + i;
    if (r >= M) break;
    #pragma unroll
    for (int j = 0; j < TR; ++j) {
      int c = col0 + j;
      if (c < N) C[size_t(r) * N + c] = acc[i][j];
    }
  }
}

template <int BM, int BN, int BK, int TR>
void launch_gemm_tiled(const float* A, const float* B, float* C, int M, int N,
                       int K, cudaStream_t stream) {
  dim3 block(BN / TR, BM / TR, 1);
  dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM, 1);
  k_gemm_tiled<BM, BN, BK, TR>
      <<<grid, block, 0, stream>>>(A, B, C, M, N, K);
  CHECK_LAUNCH("gemm_tiled");
}

// Explicit instantiations for tile sweep.
template void launch_gemm_tiled<16, 16, 16, 1>(const float*, const float*,
                                               float*, int, int, int,
                                               cudaStream_t);
template void launch_gemm_tiled<32, 32, 16, 1>(const float*, const float*,
                                               float*, int, int, int,
                                               cudaStream_t);
template void launch_gemm_tiled<64, 64, 16, 2>(const float*, const float*,
                                               float*, int, int, int,
                                               cudaStream_t);
template void launch_gemm_tiled<128, 128, 16, 4>(const float*, const float*,
                                                 float*, int, int, int,
                                                 cudaStream_t);

void launch_gemm_tiled_by_size(int tile, const float* A, const float* B,
                               float* C, int M, int N, int K,
                               cudaStream_t stream) {
  switch (tile) {
    case 16:
      launch_gemm_tiled<16, 16, 16, 1>(A, B, C, M, N, K, stream);
      break;
    case 32:
      launch_gemm_tiled<32, 32, 16, 1>(A, B, C, M, N, K, stream);
      break;
    case 64:
      launch_gemm_tiled<64, 64, 16, 2>(A, B, C, M, N, K, stream);
      break;
    case 128:
      launch_gemm_tiled<128, 128, 16, 4>(A, B, C, M, N, K, stream);
      break;
    default:
      std::cerr << "Unsupported tile size " << tile << std::endl;
      std::exit(1);
  }
}
