// ===========================================================================
// main.cu -- 여러분이 수정하는 유일한 파일 / the only file you edit
// ===========================================================================
//
// [한국어]
// 이 파일은 파이프라인 전체(단계 1~4)를 계산합니다.
// 처음 상태는 이미 정답을 내는 naive 구현입니다.
// 목표: 결과를 바꾸지 않고, 여러분의 GPU에서 더 빠르게 만드는 것.
//
// 입력 (GPU 메모리, row-major, FP32)
//   X : N x D  (16384 x 1024)
//   W : D x D  (1024 x 1024)
//   b : D      (1024)
//
// 단계
//   1. 행렬 곱    Y[i][j] = X[i][0]*W[0][j] + ... + X[i][D-1]*W[D-1][j]   (N x D)
//   2. 게이트     Z[i][j] = Y[i][j] * sigmoid(Y[i][j] + b[j])              (N x D)
//                 sigmoid(x) = 1 / (1 + e^(-x))  -> 항상 0과 1 사이
//   3. 행 정규화  R[i][j] = Z[i][j] / max_k |Z[i][k]|                      (N x D)
//                 (각 행을 그 행의 절댓값 최댓값으로 나눔 -> -1 ~ 1)
//   4. 열 합      out[j]  = R[0][j] + R[1][j] + ... + R[N-1][j]            (D)
//
// run()에 대한 약속
//   - 최종 결과 out(D개)만 검사합니다. Y, Z, R은 검사하지 않습니다.
//   - out과 ws는 매 호출 전에 쓰레기 값으로 채워집니다. 필요한 값은
//     run() 안에서 직접 써야 합니다 (예: 합을 구하기 전에 out을 0으로).
//   - ws: 자유롭게 쓸 수 있는 작업 공간 (3*N*D + N 개의 float).
//   - 시간은 run() 호출부터 GPU 작업이 모두 끝날 때까지(end-to-end) 잽니다.
//     커널 사이의 빈 시간도 포함됩니다.
//
// 규칙
//   - 이 파일만 수정합니다. judge.cuh는 수정하지 않습니다.
//   - 직접 작성한 CUDA 커널만 사용합니다 (cuBLAS, CUTLASS, CUB, Thrust 등 금지).
//   - judge.cuh의 naive_* 함수와 baseline_run()을 호출하지 않습니다.
//   - 모든 계산은 FP32로 합니다.
//
// 디버깅 팁
//   결과가 FAIL이면, 의심되는 단계만 처음의 naive 코드로 되돌려 보세요.
//   (원래 코드는 judge.cuh의 2번 구역에 그대로 있습니다.)
//   그러면 어느 단계에서 틀렸는지 좁혀 갈 수 있습니다.
//
// [English]
// This file computes the whole pipeline (stages 1-4) above.
// It starts as a naive implementation that already produces the right answer.
// Goal: make it faster on your GPU without changing the result.
//   - Only the final out (D values) is checked; Y, Z and R are not.
//   - out and ws are filled with garbage before every call; write everything
//     you need inside run() (e.g. zero out before summing into it).
//   - ws is free scratch space: 3*N*D + N floats.
//   - Time is end-to-end: from calling run() until all GPU work has finished.
//   - Edit only this file. No libraries. Do not call naive_* or baseline_run().
//     FP32 only.
//   - If you get FAIL, put the naive code back for the stage you suspect
//     (it is in section 2 of judge.cuh) to find which stage is wrong.
//
// Build & run:  nvcc -O3 -arch=native -lineinfo -o main main.cu && ./main
// ===========================================================================
#include "judge.cuh"

// 2026-12-10 optimization candidate for Colab T4 (sm_75).
// Sources: Henry S. Warren Jr., Hacker's Delight, 2nd ed., Chapters 2, 7, 10
// (bit operations, index transformations, division by powers of two):
// https://www.informit.com/store/hackers-delight-9780133085037
// The XOR shared-memory layout below is our application of these ideas,
// not a CUDA algorithm copied from the book. Constant shifts/masks alone
// are not claimed as a speedup: compilers already simplify such arithmetic.
// NVIDIA CUDA C++ Best Practices Guide, shared-memory banks:
// https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/
// Team references: haikal's warp-per-row reduction; wamos's vectorized
// GEMM/register prefetch. This version uses a 128x64 tile, an XOR X layout,
// and four warps per reduction block. AI assistance: OpenAI Codex.
// Keep expf, FP32 FMA, the denominator floor, and the no-atomic final sum.
// GPU correctness and timing must be measured on T4 before claiming gains.

// ---------------------------------------------------------------------------
// 단계 1: 행렬 곱 / Stage 1: matrix multiply      Y = X * W
// 출력 원소 하나당 스레드 하나. 각 스레드가 X의 한 행과 W의 한 열을
// global memory에서 직접 읽어 1024번 곱하고 더합니다.
// One thread per output element; each reads a row of X and a column of W.
// ---------------------------------------------------------------------------
// Original scaffold comments are preserved verbatim, including baseline-specific
// descriptions. Additional English comments describe the optimized implementation.
// One block computes 128x64 outputs; each thread owns two 4x4 groups.
// 32 accumulators/thread trade reuse against register pressure on Turing.
constexpr int GEMM_M = 128, GEMM_N = 64, GEMM_K = 8;
constexpr int GEMM_THREADS = 256;
static_assert(N % GEMM_M == 0 && D % GEMM_N == 0 && D % GEMM_K == 0,
              "Fixed-size GEMM tiles must divide the problem");

// XOR is its own inverse. For each k, this permutes [0,128) without aliasing
// and preserves the low two bits, so every group of four stays aligned.
// For cooperative X stores, even/odd lanes load k groups separated by four;
// XOR moves those groups into different halves of the 32 shared banks.
__device__ __forceinline__ unsigned x_slot(unsigned row, unsigned k) {
    return row ^ ((k & 7u) << 2);
}

__global__ void __launch_bounds__(GEMM_THREADS)
gemm_gate_kernel(const float* __restrict__ X, const float* __restrict__ W,
                 const float* __restrict__ bias, float* __restrict__ Z) {
    __shared__ __align__(16) float xs[GEMM_K][GEMM_M];
    __shared__ __align__(16) float ws[GEMM_K][GEMM_N];
    const unsigned tid = threadIdx.x;
    const unsigned tx = tid & 15u, ty = tid >> 4;
    const unsigned row0 = blockIdx.y * GEMM_M, col0 = blockIdx.x * GEMM_N;
    const unsigned xr = tid >> 1, xk = (tid & 1u) << 2;
    const unsigned wk = tid >> 4, wc = (tid & 15u) << 2;
    const float* xp = X + (size_t)(row0 + xr) * D + xk;
    float4 next_x = *reinterpret_cast<const float4*>(xp);
    float4 next_w = make_float4(0.f, 0.f, 0.f, 0.f);
    if (tid < 128u)
        next_w = *reinterpret_cast<const float4*>(W + (size_t)wk * D + col0 + wc);
    float acc[8][4] = {};
    for (unsigned k0 = 0; k0 < D; k0 += GEMM_K) {
        xs[xk + 0][x_slot(xr, xk + 0)] = next_x.x;
        xs[xk + 1][x_slot(xr, xk + 1)] = next_x.y;
        xs[xk + 2][x_slot(xr, xk + 2)] = next_x.z;
        xs[xk + 3][x_slot(xr, xk + 3)] = next_x.w;
        if (tid < 128u)
            *reinterpret_cast<float4*>(&ws[wk][wc]) = next_w;
        __syncthreads();
        // Prefetch into registers; shared memory remains single-buffered.
        if (k0 + GEMM_K < D) {
            next_x = *reinterpret_cast<const float4*>(xp + k0 + GEMM_K);
            if (tid < 128u)
                next_w = *reinterpret_cast<const float4*>(
                    W + (size_t)(k0 + GEMM_K + wk) * D + col0 + wc);
        }
        #pragma unroll
        for (unsigned k = 0; k < GEMM_K; ++k) {
            const float4 a0 = *reinterpret_cast<const float4*>(&xs[k][x_slot(ty * 4, k)]);
            const float4 a1 = *reinterpret_cast<const float4*>(&xs[k][x_slot(64 + ty * 4, k)]);
            const float4 bv = *reinterpret_cast<const float4*>(&ws[k][tx * 4]);
            const float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const float b[4] = {bv.x, bv.y, bv.z, bv.w};
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
// ---------------------------------------------------------------------------
// 단계 2: 게이트 / Stage 2: gate      Z = Y * sigmoid(Y + b)
// 원소 하나당 스레드 하나. 원소마다 독립적인 계산입니다.
// y / (1 + e^-(y+b)) 는 y * sigmoid(y + b) 와 같습니다.
// One thread per element; every element is independent.
// ---------------------------------------------------------------------------
    // Optimized implementation: the gate is fused into the GEMM epilogue.
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float values[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = col0 + tx * 4 + j;  // 열 번호 / column index
            const float y = acc[i][j];
            values[j] = y / (1.0f + expf(-(y + bias[col])));
        }
        const unsigned row = row0 + ty * 4 + (i & 3) + ((i >> 2) << 6);
        *reinterpret_cast<float4*>(Z + (size_t)row * D + col0 + tx * 4) =
            make_float4(values[0], values[1], values[2], values[3]);
    }
}
// ---------------------------------------------------------------------------
// 단계 3-1: 행별 최댓값 / Stage 3a: row maximum      m[i] = max_j |Z[i][j]|
// 행 하나당 스레드 하나. 각 스레드가 자기 행의 1024개 값을 순서대로 훑습니다.
// One thread per row; each walks its 1024 values in order.
// ---------------------------------------------------------------------------
// Optimized implementation: warp reductions replace the serial row scan.
// All 32 lanes participate; XOR butterfly partners give every lane the maximum.
__device__ __forceinline__ float warp_max(float x) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, offset));
    return x;
}

// ---------------------------------------------------------------------------
// 단계 3-2: 행 정규화 / Stage 3b: normalize      R[i][j] = Z[i][j] / m[i]
// 원소 하나당 스레드 하나. 행 전체가 0인 경우를 대비해 1e-12보다 작게 나누지 않습니다.
// One thread per element; never divides by less than 1e-12.
// ---------------------------------------------------------------------------
// Optimized implementation: normalization feeds partial sums without storing R.
// A block handles 64 rows. Values stay in registers until normalized;
// only the 1024 column partial sums are written to global memory.
constexpr int ROWS_PER_PART = 64;
constexpr int REDUCE_WARPS = 4;
constexpr int REDUCE_THREADS = REDUCE_WARPS * 32;
constexpr int VECTORS_PER_LANE = D / (32 * 4);
constexpr int PARTS = N / ROWS_PER_PART;
static_assert(D == 1024 && N % ROWS_PER_PART == 0, "Reduction assumes the fixed course shape");
static_assert(ND + (size_t)PARTS * D <= WS_ELEMS, "Workspace must fit");
__global__ void __launch_bounds__(REDUCE_THREADS)
normalize_partial_kernel(const float* __restrict__ Z, float* __restrict__ partial) {
    __shared__ __align__(16) float warp_sums[REDUCE_WARPS][D];
    const unsigned t = threadIdx.x, lane = t & 31u, warp = t >> 5;
    float4 sums[VECTORS_PER_LANE];
    #pragma unroll
    for (int q = 0; q < VECTORS_PER_LANE; ++q)
        sums[q] = make_float4(0.f, 0.f, 0.f, 0.f);
    // Each warp processes independent rows: no block barrier inside this loop.
    for (unsigned r = warp; r < ROWS_PER_PART; r += REDUCE_WARPS) {
        const int row = blockIdx.x * ROWS_PER_PART + r;  // 행 번호 / row index
        const float4* zr = reinterpret_cast<const float4*>(Z + (size_t)row * D);
        float4 values[VECTORS_PER_LANE];
        float mx = 0.0f;
        #pragma unroll
        for (int q = 0; q < VECTORS_PER_LANE; ++q) {
            const float4 v = zr[lane + 32 * q];
            values[q] = v;
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)),
                                 fmaxf(fabsf(v.z), fabsf(v.w))));
        }
        mx = warp_max(mx);
        const float scale = 1.0f / fmaxf(mx, 1e-12f);
        #pragma unroll
        for (int q = 0; q < VECTORS_PER_LANE; ++q) {
            sums[q].x = fmaf(values[q].x, scale, sums[q].x);
            sums[q].y = fmaf(values[q].y, scale, sums[q].y);
            sums[q].z = fmaf(values[q].z, scale, sums[q].z);
            sums[q].w = fmaf(values[q].w, scale, sums[q].w);
        }
    }
    #pragma unroll
    for (int q = 0; q < VECTORS_PER_LANE; ++q)
        *reinterpret_cast<float4*>(&warp_sums[warp][(lane + 32 * q) * 4]) = sums[q];
    __syncthreads();
    for (unsigned col = t; col < D; col += REDUCE_THREADS) {
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < REDUCE_WARPS; ++w) total += warp_sums[w][col];
        partial[(size_t)blockIdx.x * D + col] = total;
    }
}

// ---------------------------------------------------------------------------
// 단계 4: 열 합 / Stage 4: column sum      out[j] = R[0][j] + ... + R[N-1][j]
// 원소 하나당 스레드 하나가 atomicAdd로 자기 열의 합에 더합니다.
// out은 미리 0으로 초기화되어 있어야 합니다 (run()에서 처리).
// One thread per element adds into its column with atomicAdd;
// out must be zeroed first (done in run()).
// ---------------------------------------------------------------------------
// Optimized implementation: reduce partial sums and overwrite out; no atomics or memset.
// Eight warps cooperate on 32 adjacent columns. Each out element is
// overwritten once, so poisoned out needs no memset and no atomics.
__global__ void finish_columns_kernel(const float* partial, float* out) {
    __shared__ float sums[8][32];
    const int lane = threadIdx.x, warp = threadIdx.y;
    const int col = blockIdx.x * 32 + lane;
    float sum = 0.0f;
    for (int p = warp; p < PARTS; p += 8)
        sum += partial[p * D + col];
    sums[warp][lane] = sum;
    __syncthreads();
    if (warp == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) total += sums[w][lane];
        out[col] = total;
    }
}

// ---------------------------------------------------------------------------
// run(): 하니스가 호출하는 함수. 단계 1~4를 계산해 out(D개)에 씁니다.
// Called by the harness. Computes stages 1-4 and writes out (D floats).
// ---------------------------------------------------------------------------
void run(const Inputs& in, float* out, float* ws) {
    // Original run() annotations retained as baseline reference; the optimized
    // workspace and launches are documented directly below this reference block.
    // 블록당 스레드 / threads per block
    // 원소당 스레드 하나 / one per element
    // 행당 스레드 하나 / one per row
    // 작업 공간 배치 / workspace layout
    // N x D
    // N x D
    // N x D
    // N  (행별 최댓값 / row maxima)
    // 단계 1 / stage 1: 16 x 16 스레드 블록이 Y의 16 x 16 조각을 맡음
    // 단계 2 / stage 2
    // 단계 3 / stage 3: 최댓값을 모두 구한 뒤에 나누기 시작
    // 단계 4 / stage 4: out은 쓰레기 값으로 시작하므로 먼저 0으로

    // Z: N*D floats; partial: (N/64)*D floats (65 MiB total).
    // All required workspace and output elements are written afresh every call.
    // Default-stream kernel ordering makes each producer finish before its consumer.
    float* Z = ws;
    float* partial = ws + ND;
    gemm_gate_kernel<<<dim3(D / GEMM_N, N / GEMM_M), GEMM_THREADS>>>(in.X, in.W, in.b, Z);
    normalize_partial_kernel<<<PARTS,REDUCE_THREADS>>>(Z,partial);
    finish_columns_kernel<<<D/32,dim3(32,8)>>>(partial,out);
}
int main() { return harness_main(run); }
