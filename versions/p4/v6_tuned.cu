// P4, Dec 14: configurable v6 for GTX 1660 SUPER. Derived from Wam's
// versions/v6_combined.cu at ecf8834. See docs/REFERENCES.md and results/RESULTS.md.
// Kernel 1 keeps register prefetch, two shared tiles and one barrier per step.
// Defaults select the lowest v6 variant median in the 12-round confirmation.
// Override settings with nvcc -DP4_BK=16 etc. The team sources stay unchanged.
#include "judge.cuh"

#ifndef P4_BM
#define P4_BM 128
#endif
#ifndef P4_BN
#define P4_BN 128
#endif
#ifndef P4_BK
#define P4_BK 8
#endif
#ifndef P4_WM
#define P4_WM 32
#endif
#ifndef P4_WN
#define P4_WN 64
#endif
#ifndef P4_MIN_BLOCKS
#define P4_MIN_BLOCKS 1
#endif
#ifndef P4_FAST_EXP
#define P4_FAST_EXP 0
#endif
#ifndef P4_FUSE
#define P4_FUSE 1
#endif

constexpr int BM = P4_BM, BN = P4_BN, BK = P4_BK;
constexpr int WM = P4_WM, WN = P4_WN;
constexpr int K1_THREADS = 256;
// Removing padding trades a different shared-memory access pattern for
// exactly 32 KiB per block at 128 x 128, BK16.
#ifndef P4_PAD
#define P4_PAD 4
#endif
static_assert(P4_PAD == 0 || P4_PAD == 4, "X tile rows must be float4 aligned");
constexpr int AS_LD = BM + P4_PAD;
constexpr int WARPS_N = BN / WN;
constexpr int T_ROWS = 4, T_COLS = 8, TSUB = 4;
constexpr int SUB_M = T_ROWS * TSUB, SUB_N = T_COLS * TSUB;
constexpr int WMITER = WM / SUB_M, WNITER = WN / SUB_N;
constexpr int TM = WMITER * TSUB, TN = WNITER * TSUB;

static_assert((BM == 64 || BM == 128) && (BN == 64 || BN == 128) &&
              (BK == 8 || BK == 16), "unsupported block tile");
static_assert(BM % WM == 0 && BN % WN == 0, "whole warp tiles required");
static_assert(N % BM == 0 && D % BN == 0 && D % BK == 0, "tiles must divide the problem");
static_assert(P4_MIN_BLOCKS == 1 || P4_MIN_BLOCKS == 2, "unsupported launch bound");

// 128, 256 or 512 float4 vectors per operand. A half round uses the
// first 128 threads only. All 256 threads still compute and synchronize.
constexpr int A_COUNT = BM * BK / 4, B_COUNT = BK * BN / 4;
constexpr int A_ACTIVE = A_COUNT < K1_THREADS ? A_COUNT : K1_THREADS;
constexpr int B_ACTIVE = B_COUNT < K1_THREADS ? B_COUNT : K1_THREADS;
constexpr int A_VECTORS = A_COUNT / A_ACTIVE, B_VECTORS = B_COUNT / B_ACTIVE;
constexpr int A_ROW_STRIDE = A_ACTIVE / (BK / 4);
constexpr int B_K_STRIDE = B_ACTIVE / (BN / 4);
static_assert(A_VECTORS * A_ROW_STRIDE == BM && B_VECTORS * B_K_STRIDE == BK,
              "load rounds must cover the whole tile");
static_assert((BM / WM) * (BN / WN) * 32 == K1_THREADS, "warp tiles must cover the block tile");
static_assert(T_ROWS * T_COLS == 32, "thread grid must be one warp");
static_assert(WM % SUB_M == 0 && WN % SUB_N == 0, "warp tile must be whole pieces");
static_assert(TM * TN * K1_THREADS == BM * BN, "every output owned by exactly one thread");

// Thread (warp w, lane l) owns, inside the block tile:
//   rows  wr*WM + mi*SUB_M + tr*4 + {0..3},  mi = 0..WMITER-1
//   cols  wc*WN + ni*SUB_N + tc*4 + {0..3},  ni = 0..WNITER-1
// with wr = w / WARPS_N, wc = w % WARPS_N, tr = l / T_COLS, tc = l % T_COLS.
// Per k, one As float4 read is shared by the 8 threads of a thread-row
// (broadcast) and one Bs float4 read by the 4 threads of a thread-column:
// a warp touches 4 x 16 B of As and 8 x 16 B = 128 B of Bs per read.
// Stores: per float4 store the warp writes 4 rows x 128 B -> coalesced.
__global__ void __launch_bounds__(K1_THREADS, P4_MIN_BLOCKS)
matmul_gate_kernel(const float* __restrict__ X, const float* __restrict__ W,
                   const float* __restrict__ b, float* __restrict__ Z) {
    // Double buffer (P3): buffer cur is read by the math, buffer cur^1 is filled.
    __shared__ __align__(16) float As[2][BK][AS_LD];   // X tiles, transposed: As[buf][k][row]
    __shared__ __align__(16) float Bs[2][BK][BN];      // W tiles:             Bs[buf][k][col]

    const int tid  = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid % 32;
    const int wr   = warp / WARPS_N;     // warp's row in the block
    const int wc   = warp % WARPS_N;     // warp's col
    const int tr   = lane / T_COLS;      // thread's row in the 4 x 8 grid (0..3)
    const int tc   = lane % T_COLS;      // thread's col (0..7)
    const int a_off = wr * WM + tr * TSUB;   // first row this thread uses (piece mi = 0)
    const int b_off = wc * WN + tc * TSUB;   // first col this thread uses (piece ni = 0)
    const int row0 = blockIdx.y * BM;
    const int col0 = blockIdx.x * BN;

    // Inactive lanes form valid addresses but never touch the operand.
    const int a_row = (tid % A_ACTIVE) / (BK / 4);
    const int a_k4  = (tid % (BK / 4)) * 4;
    const int b_k   = (tid % B_ACTIVE) / (BN / 4);
    const int b_c4  = (tid % (BN / 4)) * 4;

    const float* Xp = X + (size_t)(row0 + a_row) * D + a_k4;
    const float* Wp = W + (size_t)b_k * D + col0 + b_c4;

    float acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;

    // Load the first tile into registers.
    float4 a_next[A_VECTORS];
    float4 b_next[B_VECTORS];
    if (tid < A_ACTIVE) {
#pragma unroll
        for (int q = 0; q < A_VECTORS; ++q)
            a_next[q] = *reinterpret_cast<const float4*>(Xp + (size_t)q * A_ROW_STRIDE * D);
    }
    if (tid < B_ACTIVE) {
#pragma unroll
        for (int q = 0; q < B_VECTORS; ++q)
            b_next[q] = *reinterpret_cast<const float4*>(Wp + (size_t)q * B_K_STRIDE * D);
    }

    // Tile 0: registers -> buffer 0 (transposed X with optional padding).
    if (tid < A_ACTIVE) {
#pragma unroll
        for (int q = 0; q < A_VECTORS; ++q) {
            const int row = a_row + q * A_ROW_STRIDE;
            As[0][a_k4 + 0][row] = a_next[q].x;
            As[0][a_k4 + 1][row] = a_next[q].y;
            As[0][a_k4 + 2][row] = a_next[q].z;
            As[0][a_k4 + 3][row] = a_next[q].w;
        }
    }
    if (tid < B_ACTIVE) {
#pragma unroll
        for (int q = 0; q < B_VECTORS; ++q)
            *reinterpret_cast<float4*>(&Bs[0][b_k + q * B_K_STRIDE][b_c4]) = b_next[q];
    }
    __syncthreads();

    int cur = 0;
    for (int k0 = 0; k0 < D; k0 += BK) {
        const bool has_next = (k0 + BK < D);

        // 1) Issue the global loads of the next tile; they overlap the math below.
        if (has_next) {
            if (tid < A_ACTIVE) {
#pragma unroll
                for (int q = 0; q < A_VECTORS; ++q)
                    a_next[q] = *reinterpret_cast<const float4*>(Xp + (size_t)q * A_ROW_STRIDE * D + k0 + BK);
            }
            if (tid < B_ACTIVE) {
#pragma unroll
                for (int q = 0; q < B_VECTORS; ++q)
                    b_next[q] = *reinterpret_cast<const float4*>(Wp + (size_t)(k0 + BK + q * B_K_STRIDE) * D);
            }
        }

        // 2) Math on buffer cur (same warp tiling as v3/v5).
#pragma unroll
        for (int k = 0; k < BK; ++k) {
            float ar[TM], br[TN];
#pragma unroll
            for (int mi = 0; mi < WMITER; ++mi) {
                const float4 a = *reinterpret_cast<const float4*>(&As[cur][k][a_off + mi * SUB_M]);
                ar[mi * 4 + 0] = a.x; ar[mi * 4 + 1] = a.y; ar[mi * 4 + 2] = a.z; ar[mi * 4 + 3] = a.w;
            }
#pragma unroll
            for (int ni = 0; ni < WNITER; ++ni) {
                const float4 bv = *reinterpret_cast<const float4*>(&Bs[cur][k][b_off + ni * SUB_N]);
                br[ni * 4 + 0] = bv.x; br[ni * 4 + 1] = bv.y; br[ni * 4 + 2] = bv.z; br[ni * 4 + 3] = bv.w;
            }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = fmaf(ar[i], br[j], acc[i][j]);
        }

        // 3) Registers -> the other buffer. Nobody reads it now: its last readers
        //    finished before the barrier at the end of the previous tile.
        if (has_next) {
            const int nxt = cur ^ 1;
            if (tid < A_ACTIVE) {
#pragma unroll
                for (int q = 0; q < A_VECTORS; ++q) {
                    const int row = a_row + q * A_ROW_STRIDE;
                    As[nxt][a_k4 + 0][row] = a_next[q].x;
                    As[nxt][a_k4 + 1][row] = a_next[q].y;
                    As[nxt][a_k4 + 2][row] = a_next[q].z;
                    As[nxt][a_k4 + 3][row] = a_next[q].w;
                }
            }
            if (tid < B_ACTIVE) {
#pragma unroll
                for (int q = 0; q < B_VECTORS; ++q)
                    *reinterpret_cast<float4*>(&Bs[nxt][b_k + q * B_K_STRIDE][b_c4]) = b_next[q];
            }
        }

        // 4) ONE barrier per tile: the next tile is complete, and everyone is
        //    done reading buffer cur before it gets overwritten next iteration.
        __syncthreads();
        cur ^= 1;
    }

    // Epilogue: gate z = y * sigmoid(y + b) = y / (1 + exp(-(y + b))), stored as float4.
    // Indexing follows the warp tile: acc[i][j] is row a_off + (i/4)*SUB_M + i%4,
    // col b_off + (j/4)*SUB_N + j%4 of the block tile.
    float bias[TN];
#pragma unroll
    for (int ni = 0; ni < WNITER; ++ni)
#pragma unroll
        for (int j = 0; j < 4; ++j) bias[ni * 4 + j] = b[col0 + b_off + ni * SUB_N + j];

#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int row = row0 + a_off + (i / 4) * SUB_M + (i % 4);
#pragma unroll
        for (int ni = 0; ni < WNITER; ++ni) {
            float z[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float y = acc[i][ni * 4 + j];
                const float x = -(y + bias[ni * 4 + j]);
                z[j] = y / (1.0f + (P4_FAST_EXP ? __expf(x) : expf(x)));
            }
            *reinterpret_cast<float4*>(&Z[(size_t)row * D + col0 + b_off + ni * SUB_N]) =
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
        if (P4_FUSE) atomicAdd(&partial[c], s);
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
    float* partial = ws + ND;      // K2_BLOCKS x D, unused in fused mode

    matmul_gate_kernel<<<dim3(D / BN, N / BM), K1_THREADS>>>(in.X, in.W, in.b, Z);
    if (P4_FUSE) {
        // Clear the output on every timed call before accumulating K2 partials.
        CUDA_CHECK(cudaMemsetAsync(out, 0, D * sizeof(float)));
        rownorm_partial_kernel<<<K2_BLOCKS, K2_THREADS>>>(Z, out);
    } else {
        rownorm_partial_kernel<<<K2_BLOCKS, K2_THREADS>>>(Z, partial);
        finish_columns_kernel<<<D / 32, dim3(32, 8)>>>(partial, out);
    }
}

int main() { return harness_main(run); }
