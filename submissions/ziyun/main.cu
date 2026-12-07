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
#include <cstdint>

// ---------------------------------------------------------------------------
// 단계 1: 행렬 곱 / Stage 1: matrix multiply      Y = X * W
// 출력 원소 하나당 스레드 하나. 각 스레드가 X의 한 행과 W의 한 열을
// global memory에서 직접 읽어 1024번 곱하고 더합니다.
// One thread per output element; each reads a row of X and a column of W.
// ---------------------------------------------------------------------------
__global__ void gemm_kernel(const float* X, const float* W, float* Y) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N && col < D) {
        float acc = 0.0f;
        for (int k = 0; k < D; ++k)
            acc += X[(size_t)row * D + k] * W[(size_t)k * D + col];
        Y[(size_t)row * D + col] = acc;
    }
}

// ---------------------------------------------------------------------------
// 단계 2: 게이트 / Stage 2: gate      Z = Y * sigmoid(Y + b)
// 원소 하나당 스레드 하나. 원소마다 독립적인 계산입니다.
// y / (1 + e^-(y+b)) 는 y * sigmoid(y + b) 와 같습니다.
// One thread per element; every element is independent.
// ---------------------------------------------------------------------------
__global__ void gate_kernel(const float* Y, const float* b, float* Z) {
    size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (e < ND) {
        int j = (int)(e % D);  // 열 번호 / column index
        float y = Y[e];
        Z[e] = y / (1.0f + expf(-(y + b[j])));
    }
}

// ---------------------------------------------------------------------------
// 단계 3-1: 행별 최댓값 / Stage 3a: row maximum      m[i] = max_j |Z[i][j]|
// 행 하나당 스레드 하나. 각 스레드가 자기 행의 1024개 값을 순서대로 훑습니다.
// One thread per row; each walks its 1024 values in order.
// ---------------------------------------------------------------------------
__global__ void rowmax_kernel(const float* Z, float* m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float mx = 0.0f;
        for (int j = 0; j < D; ++j)
            mx = fmaxf(mx, fabsf(Z[(size_t)i * D + j]));
        m[i] = mx;
    }
}

// ---------------------------------------------------------------------------
// 단계 3-2: 행 정규화 / Stage 3b: normalize      R[i][j] = Z[i][j] / m[i]
// 원소 하나당 스레드 하나. 행 전체가 0인 경우를 대비해 1e-12보다 작게 나누지 않습니다.
// One thread per element; never divides by less than 1e-12.
// ---------------------------------------------------------------------------
__global__ void rownorm_kernel(const float* Z, const float* m, float* R) {
    size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (e < ND) {
        int i = (int)(e / D);  // 행 번호 / row index
        R[e] = Z[e] / fmaxf(m[i], 1e-12f);
    }
}

// ---------------------------------------------------------------------------
// 단계 4: 열 합 / Stage 4: column sum      out[j] = R[0][j] + ... + R[N-1][j]
// 원소 하나당 스레드 하나가 atomicAdd로 자기 열의 합에 더합니다.
// out은 미리 0으로 초기화되어 있어야 합니다 (run()에서 처리).
// One thread per element adds into its column with atomicAdd;
// out must be zeroed first (done in run()).
// ---------------------------------------------------------------------------
__global__ void colsum_kernel(const float* R, float* out) {
    size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (e < ND) {
        int j = (int)(e % D);
        atomicAdd(&out[j], R[e]);
    }
}

// ---------------------------------------------------------------------------
// run(): 하니스가 호출하는 함수. 단계 1~4를 계산해 out(D개)에 씁니다.
// Called by the harness. Computes stages 1-4 and writes out (D floats).
// ---------------------------------------------------------------------------
constexpr int GEMM_TILE = 64;
constexpr int GEMM_K_TILE = 16;
constexpr int GEMM_BLOCK_SIDE = 16;
constexpr int GEMM_THREAD_TILE = 4;
static_assert(GEMM_TILE == GEMM_BLOCK_SIDE * GEMM_THREAD_TILE);
static_assert(N % GEMM_TILE == 0 && D % GEMM_TILE == 0);
static_assert(D % GEMM_K_TILE == 0);

// Each thread holds a 4x4 tile in registers. Each block writes 64x64.
__global__ __launch_bounds__(256, 2)
void register_gemm_64(const float* X, const float* W, float* Y) {
    // Transpose X into shared memory. Padding separates adjacent k slots in banks.
    __shared__ float x_tile[GEMM_K_TILE][GEMM_TILE + 4];
    __shared__ float w_tile[GEMM_K_TILE][GEMM_TILE];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int lane = ty * GEMM_BLOCK_SIDE + tx;
    const int row_base = blockIdx.y * GEMM_TILE;
    const int col_base = blockIdx.x * GEMM_TILE;
    float acc[GEMM_THREAD_TILE][GEMM_THREAD_TILE] = {};

    for (int k_base = 0; k_base < D; k_base += GEMM_K_TILE) {
        #pragma unroll
        for (int i = lane; i < GEMM_TILE * GEMM_K_TILE; i += 256) {
            const int x_row = i / GEMM_K_TILE;
            const int x_k = i % GEMM_K_TILE;
            x_tile[x_k][x_row] = X[(size_t)(row_base + x_row) * D + k_base + x_k];

            const int w_k = i / GEMM_TILE;
            const int w_col = i % GEMM_TILE;
            w_tile[w_k][w_col] = W[(size_t)(k_base + w_k) * D + col_base + w_col];
        }
        __syncthreads();

        // Reuse 4 X values and 4 W values across 16 multiply-adds at each k.
        #pragma unroll 1
        for (int k = 0; k < GEMM_K_TILE; ++k) {
            float a[GEMM_THREAD_TILE], b[GEMM_THREAD_TILE];
            #pragma unroll
            for (int i = 0; i < GEMM_THREAD_TILE; ++i) {
                a[i] = x_tile[k][ty + i * GEMM_BLOCK_SIDE];
                b[i] = w_tile[k][tx + i * GEMM_BLOCK_SIDE];
            }
            #pragma unroll
            for (int r = 0; r < GEMM_THREAD_TILE; ++r) {
                #pragma unroll
                for (int c = 0; c < GEMM_THREAD_TILE; ++c) {
                    acc[r][c] = fmaf(a[r], b[c], acc[r][c]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < GEMM_THREAD_TILE; ++r) {
        const int row = row_base + ty + r * GEMM_BLOCK_SIDE;
        #pragma unroll
        for (int c = 0; c < GEMM_THREAD_TILE; ++c) {
            const int col = col_base + tx + c * GEMM_BLOCK_SIDE;
            Y[(size_t)row * D + col] = acc[r][c];
        }
    }
}

__device__ __forceinline__ float gate_value(float y, float bias) {
    return y / (1.0f + expf(-(y + bias)));
}

// Stage 2: vectorize Y/Z reads and writes, keeping each lane's bias and expf.
__global__ void vector_gate_kernel(const float* Y, const float* b, float* Z) {
    const size_t e = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (e + 3 < ND) {
        const float4 y = reinterpret_cast<const float4*>(Y)[e / 4];
        const float4 z = make_float4(
            gate_value(y.x, b[e % D]),
            gate_value(y.y, b[(e + 1) % D]),
            gate_value(y.z, b[(e + 2) % D]),
            gate_value(y.w, b[(e + 3) % D]));
        reinterpret_cast<float4*>(Z)[e / 4] = z;
    } else {
        for (size_t i = e; i < ND && i < e + 4; ++i) {
            Z[i] = gate_value(Y[i], b[i % D]);
        }
    }
}


constexpr int ROW_THREADS = 256;

// Stage 3: reduce a row within one block, then scale the row in that block.
__global__ void block_rownorm_kernel(const float* Z, float* R) {
    __shared__ float partial_max[ROW_THREADS];
    const int tid = threadIdx.x;
    const size_t row_base = (size_t)blockIdx.x * D;
    float local_max = 0.0f;
    for (int j = tid; j < D; j += ROW_THREADS) {
        local_max = fmaxf(local_max, fabsf(Z[row_base + j]));
    }
    partial_max[tid] = local_max;
    __syncthreads();

    for (int stride = ROW_THREADS / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            partial_max[tid] = fmaxf(partial_max[tid], partial_max[tid + stride]);
        }
        __syncthreads();
    }

    const float denominator = fmaxf(partial_max[0], 1e-12f);
    for (int j = tid; j < D; j += ROW_THREADS) {
        R[row_base + j] = Z[row_base + j] / denominator;
    }
}


constexpr int SUM_THREADS = 128;
constexpr int SUM_ROWS = 32;

// Stage 4: sum 32 consecutive rows per column before each atomic update.
__global__ void grouped_colsum_kernel(const float* R, float* out) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= D) return;

    const int first_row = blockIdx.y * SUM_ROWS;
    float partial_sum = 0.0f;
    for (int offset = 0; offset < SUM_ROWS && first_row + offset < N; ++offset) {
        partial_sum += R[(size_t)(first_row + offset) * D + col];
    }
    atomicAdd(out + col, partial_sum);
}


void run(const Inputs& in, float* out, float* ws) {
    const int T = 256;                                            // 블록당 스레드 / threads per block
    const unsigned elem_blocks = (unsigned)((ND + T - 1) / T);    // 원소당 스레드 하나 / one per element

    // 작업 공간 배치 / workspace layout
    float* Y = ws;           // N x D
    float* Z = ws + ND;      // N x D
    float* R = ws + 2 * ND;  // N x D

    // Stage 1: each 16x16 thread block computes 64x64 outputs.
    const dim3 gemm_grid(D / GEMM_TILE, N / GEMM_TILE);
    register_gemm_64<<<gemm_grid, dim3(GEMM_BLOCK_SIDE, GEMM_BLOCK_SIDE)>>>(in.X, in.W, Y);

    // 단계 2 / stage 2
    const bool aligned = reinterpret_cast<std::uintptr_t>(Y) % alignof(float4) == 0 &&
                         reinterpret_cast<std::uintptr_t>(Z) % alignof(float4) == 0;
    if (aligned) {
        vector_gate_kernel<<<(ND + 4 * T - 1) / (4 * T), T>>>(Y, in.b, Z);
    } else {
        gate_kernel<<<elem_blocks, T>>>(Y, in.b, Z);
    }

    // 단계 3 / stage 3: 최댓값을 모두 구한 뒤에 나누기 시작
    block_rownorm_kernel<<<N, ROW_THREADS>>>(Z, R);

    // 단계 4 / stage 4: out은 쓰레기 값으로 시작하므로 먼저 0으로
    cudaMemsetAsync(out, 0, D * sizeof(float));
    const dim3 sum_grid((D + SUM_THREADS - 1) / SUM_THREADS,
                        (N + SUM_ROWS - 1) / SUM_ROWS);
    grouped_colsum_kernel<<<sum_grid, SUM_THREADS>>>(R, out);
}

int main() { return harness_main(run); }
