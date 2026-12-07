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

// ===================== Stage1 分块矩阵乘法（瓦片共享内存优化）=====================
__global__ void gemm_tiled_kernel(const float* X, const float* W, float* Y) {
    const int TILE = 16;
    __shared__ float sX[TILE][TILE];
    __shared__ float sW[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float acc = 0.0f;

    for (int kTile = 0; kTile < D / TILE; kTile++) {
        // 往共享内存加载一小块
        sX[threadIdx.y][threadIdx.x] = 0.0f;
        sW[threadIdx.y][threadIdx.x] = 0.0f;

        int xk = kTile * TILE + threadIdx.x;
        int wk = kTile * TILE + threadIdx.y;
        if (row < N && xk < D) {
            sX[threadIdx.y][threadIdx.x] = X[(size_t)row * D + xk];
        }
        if (wk < D && col < D) {
            sW[threadIdx.y][threadIdx.x] = W[(size_t)wk * D + col];
        }
        __syncthreads();

        for (int k = 0; k < TILE; k++) {
            acc += sX[threadIdx.y][k] * sW[k][threadIdx.x];
        }
        __syncthreads();
    }
    if (row < N && col < D) {
        Y[(size_t)row * D + col] = acc;
    }
}

// ===================== Stage2 gate 合并版 =====================
__global__ void gate_kernel(const float* Y, const float* b, float* Z) {
    size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (e < ND) {
        int j = (int)(e % D);
        float y = Y[e];
        float val = y / (1.0f + expf(-(y + b[j])));
        Z[e] = val;
    }
}

// ===================== Stage3a 行最大值 =====================
__global__ void rowmax_kernel(const float* Z, float* m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float mx = 0.0f;
        for (int j = 0; j < D; j++) {
            mx = fmaxf(mx, fabsf(Z[(size_t)i * D + j]));
        }
        m[i] = mx;
    }
}

// ===================== Stage3b 行归一化 =====================
__global__ void rownorm_kernel(const float* Z, const float* m, float* R) {
    size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (e < ND) {
        int i = (int)(e / D);
        R[e] = Z[e] / fmaxf(m[i], 1e-12f);
    }
}

// ===================== Stage4 列求和规约（替代大量 atomicAdd）=====================
__global__ void col_sum_reduce_kernel(const float* R, float* out) {
    int j = blockIdx.x;   // 一列一个 block
    int tid = threadIdx.x;
    __shared__ float s[1024];

    s[tid] = 0.0f;
    for (int i = tid; i < N; i += blockDim.x) {
        s[tid] += R[(size_t)i * D + j];
    }
    __syncthreads();

    for (int s = 512; s > 0; s >>= 1) {
        if (tid < s) {
            s[tid] += s[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out[j] = s[0];
    }
}

void run(const Inputs& in, float* out, float* ws) {
    const int T = 256;
    const unsigned elem_blocks = (unsigned)((ND + T - 1) / T);
    const unsigned row_blocks  = (unsigned)((N + T - 1) / T);

    float* Y = ws;
    float* Z = ws + ND;
    float* R = ws + 2 * ND;
    float* m = ws + 3 * ND;

    // 1. 分块矩阵乘法
    dim3 gemmGrid(D / 16, N / 16);
    dim3 gemmBlock(16, 16);
    gemm_tiled_kernel<<<gemmGrid, gemmBlock>>>(in.X, in.W, Y);

    // 2. gate
    gate_kernel<<<elem_blocks, T>>>(Y, in.b, Z);

    // 3. 每行最大绝对值 + 归一化
    rowmax_kernel<<<row_blocks, T>>>(Z, m);
    rownorm_kernel<<<elem_blocks, T>>>(Z, m, R);

    // 4. 列求和规约，不再疯狂 atomicAdd
    dim3 sumGrid(D);
    dim3 sumBlock(1024);
    col_sum_reduce_kernel<<<sumGrid, sumBlock>>>(R, out);
}

int main() {
    return harness_main(run);
}
