// P4: tile and launch-bound sweep derived from v1_base.cu and v5_warptile_bk16.cu.
// Each .cu supplies BM, BN, BK, WM, WN, MIN_BLOCKS and the two optional switches.
// WM = WN = 0 selects v1's 16 x 16 thread grid. Otherwise use v5's warp grid.
#pragma once
#include "judge.cuh"

constexpr int THREADS = 256;
constexpr bool WARP_TILED = WM != 0;
constexpr int STEP_M = WARP_TILED ? 16 : 64;
constexpr int STEP_N = WARP_TILED ? 32 : 64;
constexpr int M_GROUPS = (WARP_TILED ? WM : BM) / STEP_M;
constexpr int N_GROUPS = (WARP_TILED ? WN : BN) / STEP_N;
constexpr int TM = M_GROUPS * 4;
constexpr int TN = N_GROUPS * 4;
constexpr int WARPS_N = WARP_TILED ? BN / WN : 1;
constexpr int A_COUNT = BM * BK / 4;
constexpr int B_COUNT = BK * BN / 4;
constexpr int A_ROUNDS = (A_COUNT + THREADS - 1) / THREADS;
constexpr int B_ROUNDS = (B_COUNT + THREADS - 1) / THREADS;

static_assert(N % BM == 0 && D % BN == 0 && D % BK == 0, "tiles must divide the input");
static_assert(BK % 4 == 0 && BN % 4 == 0 && BM % 4 == 0, "unaligned vector");
static_assert((WM == 0) == (WN == 0), "both warp dimensions are required");
static_assert(!WARP_TILED || (BM % WM == 0 && BN % WN == 0 &&
              WM % STEP_M == 0 && WN % STEP_N == 0 && BM * BN == 8 * WM * WN),
              "eight whole warp tiles per block");
static_assert(TM * TN * THREADS == BM * BN, "output coverage");

// An input tile can have 128, 256 or 512 vectors. In the smallest case
// only the first 128 threads read it. Every thread reaches both barriers.
template<int Width, int Count, int Rounds>
__device__ __forceinline__ void prefetch(const float* base, float4 (&v)[Rounds]) {
#pragma unroll
    for (int q = 0; q < Rounds; ++q) {
        const int index = threadIdx.x + q * THREADS;
        if (index < Count) {
            const int row = index / (Width / 4);
            const int col = index % (Width / 4) * 4;
            v[q] = *reinterpret_cast<const float4*>(base + (size_t)row * D + col);
        }
    }
}

__global__ void __launch_bounds__(THREADS, MIN_BLOCKS)
matmul_gate_kernel(const float* __restrict__ X, const float* __restrict__ W,
                   const float* __restrict__ b, float* __restrict__ Z) {
    __shared__ __align__(16) float As[BK][BM + 4];
    __shared__ __align__(16) float Bs[BK][BN];
    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid % 32;
    const int a_off = WARP_TILED ? (warp / WARPS_N) * WM + (lane / 8) * 4 : (tid / 16) * 4;
    const int b_off = WARP_TILED ? (warp % WARPS_N) * WN + (lane % 8) * 4 : (tid % 16) * 4;
    const int row0 = blockIdx.y * BM;
    const int col0 = blockIdx.x * BN;
    const float* Xp = X + (size_t)row0 * D;
    const float* Wp = W + col0;
    float acc[TM][TN] = {};
    float4 a_next[A_ROUNDS], b_next[B_ROUNDS];
    prefetch<BK, A_COUNT>(Xp, a_next);
    prefetch<BN, B_COUNT>(Wp, b_next);

    for (int k0 = 0; k0 < D; k0 += BK) {
#pragma unroll
        for (int q = 0; q < A_ROUNDS; ++q) {
            const int index = tid + q * THREADS;
            if (index < A_COUNT) {
                const int row = index / (BK / 4);
                const int k = index % (BK / 4) * 4;
                As[k + 0][row] = a_next[q].x;
                As[k + 1][row] = a_next[q].y;
                As[k + 2][row] = a_next[q].z;
                As[k + 3][row] = a_next[q].w;
            }
        }
#pragma unroll
        for (int q = 0; q < B_ROUNDS; ++q) {
            const int index = tid + q * THREADS;
            if (index < B_COUNT) {
                const int k = index / (BN / 4);
                const int col = index % (BN / 4) * 4;
                *reinterpret_cast<float4*>(&Bs[k][col]) = b_next[q];
            }
        }
        __syncthreads();
        if (k0 + BK < D) {
            prefetch<BK, A_COUNT>(Xp + k0 + BK, a_next);
            prefetch<BN, B_COUNT>(Wp + (size_t)(k0 + BK) * D, b_next);
        }
#pragma unroll
        for (int k = 0; k < BK; ++k) {
            float ar[TM], br[TN];
#pragma unroll
            for (int i = 0; i < M_GROUPS; ++i) {
                const float4 a = *reinterpret_cast<const float4*>(&As[k][a_off + i * STEP_M]);
                ar[4*i] = a.x; ar[4*i+1] = a.y; ar[4*i+2] = a.z; ar[4*i+3] = a.w;
            }
#pragma unroll
            for (int j = 0; j < N_GROUPS; ++j) {
                const float4 w = *reinterpret_cast<const float4*>(&Bs[k][b_off + j * STEP_N]);
                br[4*j] = w.x; br[4*j+1] = w.y; br[4*j+2] = w.z; br[4*j+3] = w.w;
            }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = fmaf(ar[i], br[j], acc[i][j]);
        }
        __syncthreads();
    }

    float bias[TN];
#pragma unroll
    for (int g = 0; g < N_GROUPS; ++g)
#pragma unroll
        for (int j = 0; j < 4; ++j) bias[4*g+j] = b[col0 + b_off + g * STEP_N + j];
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int row = row0 + a_off + (i / 4) * STEP_M + i % 4;
#pragma unroll
        for (int g = 0; g < N_GROUPS; ++g) {
            float z[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float y = acc[i][4*g+j];
                const float x = -(y + bias[4*g+j]);
                z[j] = y / (1.0f + (FAST_EXP ? __expf(x) : expf(x)));
            }
            *reinterpret_cast<float4*>(&Z[(size_t)row * D + col0 + b_off + g * STEP_N]) =
                make_float4(z[0], z[1], z[2], z[3]);
        }
    }
}

// ---- Kernel 2: row max + normalize + per-block column partial sums --------
constexpr int K2_WARPS    = 8;
constexpr int K2_THREADS  = K2_WARPS * 32;      // 256
constexpr int K2_ROWS     = 64;                 // rows per block -> N/64 = 256 blocks
constexpr int K2_BLOCKS   = N / K2_ROWS;
constexpr int V4_PER_LANE = D / 4 / 32;         // 8 float4 = 32 columns per lane

static_assert(N % K2_ROWS == 0 && D % 128 == 0, "kernel 2 assumes the fixed course shape");
static_assert((size_t)ND + (size_t)K2_BLOCKS * D <= WS_ELEMS, "workspace too small");

__global__ void __launch_bounds__(K2_THREADS)
rownorm_partial_kernel(const float* __restrict__ Z, float* __restrict__ partial) {
    __shared__ __align__(16) float part[K2_WARPS][D];   // 32 KB

    const int lane = threadIdx.x & 31;
    const int w    = threadIdx.x >> 5;
    const int rowStart = blockIdx.x * K2_ROWS;

    float4 acc[V4_PER_LANE];
#pragma unroll
    for (int q = 0; q < V4_PER_LANE; ++q) acc[q] = make_float4(0.f, 0.f, 0.f, 0.f);

    for (int r = w; r < K2_ROWS; r += K2_WARPS) {
        const float4* zr = reinterpret_cast<const float4*>(Z + (size_t)(rowStart + r) * D);
        float4 v[V4_PER_LANE];
        float mx = 0.0f;
#pragma unroll
        for (int q = 0; q < V4_PER_LANE; ++q) {          // coalesced: lane, lane+32, ...
            v[q] = zr[lane + 32 * q];
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v[q].x), fabsf(v[q].y)),
                                 fmaxf(fabsf(v[q].z), fabsf(v[q].w))));
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)            // warp max, all lanes get it
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        const float inv = 1.0f / fmaxf(mx, 1e-12f);       // same 1e-12 floor as the naive code
#pragma unroll
        for (int q = 0; q < V4_PER_LANE; ++q) {
            acc[q].x = fmaf(v[q].x, inv, acc[q].x);
            acc[q].y = fmaf(v[q].y, inv, acc[q].y);
            acc[q].z = fmaf(v[q].z, inv, acc[q].z);
            acc[q].w = fmaf(v[q].w, inv, acc[q].w);
        }
    }

#pragma unroll
    for (int q = 0; q < V4_PER_LANE; ++q)
        *reinterpret_cast<float4*>(&part[w][(lane + 32 * q) * 4]) = acc[q];
    __syncthreads();

    // Combine the 8 warps and write this block's 1024 partial sums.
    for (int c = threadIdx.x; c < D; c += K2_THREADS) {
        float s = 0.0f;
#pragma unroll
        for (int ww = 0; ww < K2_WARPS; ++ww) s += part[ww][c];
        if (FUSE_SUM) atomicAdd(&partial[c], s);
        else partial[(size_t)blockIdx.x * D + c] = s;
    }
}

// ---- Kernel 3: add the partial sums, overwrite out -------------------------
// Block = 32 columns x 8 warps. Each warp sums every 8th partial row for its
// 32 columns (coalesced), then warp 0 adds the 8 results and writes out.
__global__ void finish_columns_kernel(const float* __restrict__ partial, float* __restrict__ out) {
    __shared__ float sums[8][32];
    const int lane = threadIdx.x;      // 0..31 -> column inside the group
    const int w    = threadIdx.y;      // 0..7
    const int col  = blockIdx.x * 32 + lane;
    float s = 0.0f;
    for (int p = w; p < K2_BLOCKS; p += 8) s += partial[(size_t)p * D + col];
    sums[w][lane] = s;
    __syncthreads();
    if (w == 0) {
        float t = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) t += sums[i][lane];
        out[col] = t;                  // every out element written exactly once
    }
}

// ---------------------------------------------------------------------------
// run(): called by the harness. Writes everything it needs every call.
// ---------------------------------------------------------------------------
void run(const Inputs& in, float* out, float* ws) {
    float* Z       = ws;           // N x D, fully overwritten by kernel 1
    float* partial = ws + ND;      // K2_BLOCKS x D, fully overwritten by kernel 2

    matmul_gate_kernel<<<dim3(D / BN, N / BM), THREADS>>>(in.X, in.W, in.b, Z);
    if (FUSE_SUM) {
        // One FP32 atomic addition per block and column. Clear poisoned output
        // on every invocation, including the timed ones.
        CUDA_CHECK(cudaMemsetAsync(out, 0, D * sizeof(float)));
        rownorm_partial_kernel<<<K2_BLOCKS, K2_THREADS>>>(Z, out);
    } else {
        rownorm_partial_kernel<<<K2_BLOCKS, K2_THREADS>>>(Z, partial);
        finish_columns_kernel<<<D / 32, dim3(32, 8)>>>(partial, out);
    }
}

int main() { return harness_main(run); }
