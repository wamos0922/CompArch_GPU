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

// ---------------------------------------------------------------------------
// 단계 1: 행렬 곱 / Stage 1: matrix multiply      Y = X * W
// 출력 원소 하나당 스레드 하나. 각 스레드가 X의 한 행과 W의 한 열을
// global memory에서 직접 읽어 1024번 곱하고 더합니다.
// One thread per output element; each reads a row of X and a column of W.
// ---------------------------------------------------------------------------
// Original scaffold comments are preserved verbatim, including baseline-specific
// descriptions. Additional English comments describe the optimized implementation.
// A block computes a 64x64 output tile; each thread owns 4x4 outputs.
// X and W tiles are reused in shared memory. X is transposed with padding
// to avoid bank conflicts during the cooperative load.
static_assert(N % 64 == 0 && D % 64 == 0, "Fixed-size tiling requires multiples of 64");
__global__ void gemm_gate_kernel(const float* X, const float* W, const float* bias, float* Z) {
    __shared__ float xs[16][65];
    __shared__ float ws[16][64];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int tid = ty * 16 + tx;
    const int row0 = blockIdx.y * 64, col0 = blockIdx.x * 64;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < D; k0 += 16) {
        #pragma unroll
        for (int e = tid; e < 64 * 16; e += 256) {
            const int r = e / 16, k = e % 16;
            xs[k][r] = X[(row0 + r) * D + k0 + k];
            const int wk = e / 64, c = e % 64;
            ws[wk][c] = W[(k0 + wk) * D + col0 + c];
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            float a[4], b[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                a[i] = xs[k][ty + 16 * i];
                b[i] = ws[k][tx + 16 * i];
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i)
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
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = col0 + tx + 16 * j;  // 열 번호 / column index
            const float y = acc[i][j];
            Z[(row0 + ty + 16 * i) * D + col] = y / (1.0f + expf(-(y + bias[col])));
        }
}
// ---------------------------------------------------------------------------
// 단계 3-1: 행별 최댓값 / Stage 3a: row maximum      m[i] = max_j |Z[i][j]|
// 행 하나당 스레드 하나. 각 스레드가 자기 행의 1024개 값을 순서대로 훑습니다.
// One thread per row; each walks its 1024 values in order.
// ---------------------------------------------------------------------------
// Optimized implementation: warp reductions replace the serial row scan.
// All 32 lanes participate; the maximum is returned in lane 0.
__device__ __forceinline__ float warp_max(float x) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        x = fmaxf(x, __shfl_down_sync(0xffffffffu, x, offset));
    return x;
}

// ---------------------------------------------------------------------------
// 단계 3-2: 행 정규화 / Stage 3b: normalize      R[i][j] = Z[i][j] / m[i]
// 원소 하나당 스레드 하나. 행 전체가 0인 경우를 대비해 1e-12보다 작게 나누지 않습니다.
// One thread per element; never divides by less than 1e-12.
// ---------------------------------------------------------------------------
// Optimized implementation: normalization feeds partial sums without storing R.
// A block handles 16 rows. Values stay in registers until normalized;
// only the 1024 column partial sums are written to global memory.
constexpr int ROWS_PER_PART = 16;
constexpr int PARTS = N / ROWS_PER_PART;
static_assert(D == 1024 && N % ROWS_PER_PART == 0, "Reduction assumes the fixed course shape");
static_assert(ND + (size_t)PARTS * D <= WS_ELEMS, "Workspace must fit");
__global__ void normalize_partial_kernel(const float* Z, float* partial) {
    __shared__ float maxima[8];
    const int t = threadIdx.x, lane = t % 32, warp = t / 32;
    float sums[4] = {};
    for (int r = 0; r < ROWS_PER_PART; ++r) {
        const int row = blockIdx.x * ROWS_PER_PART + r;  // 행 번호 / row index
        float values[4], mx = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            values[j] = Z[row * D + t + j * 256];
            mx = fmaxf(mx, fabsf(values[j]));
        }
        mx = warp_max(mx);
        if (lane == 0) maxima[warp] = mx;
        __syncthreads();
        // Every warp independently reduces the eight warp maxima.
        mx = warp_max(lane < 8 ? maxima[lane] : 0.0f);
        const float scale = 1.0f / fmaxf(__shfl_sync(0xffffffffu, mx, 0), 1e-12f);
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            sums[j] = fmaf(values[j], scale, sums[j]);
        // All warps must finish reading maxima before the next row overwrites it.
        __syncthreads();
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        partial[blockIdx.x * D + t + j * 256] = sums[j];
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

    // Z: N*D floats; partial: (N/16)*D floats. Written afresh every call.
    // Default-stream kernel ordering makes each producer finish before its consumer.
    float* Z = ws;
    float* partial = ws + ND;
    gemm_gate_kernel<<<dim3(D / 64, N / 64), dim3(16,16)>>>(in.X, in.W, in.b, Z);
    normalize_partial_kernel<<<PARTS,256>>>(Z,partial);
    finish_columns_kernel<<<D/32,dim3(32,8)>>>(partial,out);
}
int main() { return harness_main(run); }