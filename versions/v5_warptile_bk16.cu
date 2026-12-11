// ===========================================================================
// v5_warptile_bk16.cu -- P1 (Wam) integration draft: P2 warp tiling + P4 BK16.
// STATUS (Dec 11): PARTIAL combine of P2 (warp tiling) + P4 (BK16) only.
//   P3 double buffering (v4) is NOT included yet; the final combine will be v6.
// Measured: RTX 3050 Laptop 7.730 ms, 9.51x, PASS 5/5 (v1 same session 8.350 ms, 8.93x).
//           Colab T4 ~8.2 ms, ~8.4x (about the same as v2 there).
// Based on: versions/v3_warptile.cu (Haikal, p2/warptile) with the BK = 16
//           tile loading from versions/v2_bk16.cu (So Deung Yon, p4/tuning).
// Measured alone: v3 = v1 within noise (Colab T4), v2 = v1 within noise
//           (GTX 1660 SUPER). This file tests whether the two help together:
//           warp tiling cuts shared-memory reads per k, BK16 halves the number
//           of __syncthreads / tile swaps per k-loop.
//
// Changes vs v3 (kernel 1 only; kernels 2-3 identical to v1/v3):
//   * BK 8 -> 16: As/Bs tiles are 16 deep (smem 16640 B instead of 8320 B).
//   * Each thread loads 2 float4 of X and 2 float4 of W per tile (v2 scheme):
//     X: 4 float4 per row, 2nd load covers rows 64..127;
//     W: 32 float4 per row, 2nd load covers k rows 8..15.
//   * Compute loop and epilogue: v3 warp tiling unchanged (8 warps as 4 x 2,
//     each 32 x 64; threads 4 x 8; 2 x 2 pieces of 4 x 4 -> 8 x 8 per thread).
//
// Pipeline (N = 16384, D = 1024, FP32):
//   1. Y = X * W            2. Z = Y * sigmoid(Y + b)
//   3. R = Z / max|row Z|   4. out[j] = sum_i R[i][j]
// 3 kernels, no memset, no atomics. K1 = matmul + gate, K2 = row max/normalize
// + per-block column partial sums, K3 = add partials and overwrite out.
//
// Rules kept: only this file edited, no libraries, FP32 only, no cudaMalloc
// in run(), everything written inside run() every call, naive_* /
// baseline_run() not called. Sources and AI tools: see docs/REFERENCES.md
// (Boehm SGEMM Kernels 9/10; integration written with Claude, Anthropic).
//
// Build & run: scripts\run.bat versions\v5_warptile_bk16.cu
//              (Linux/WSL/Colab: ./scripts/run.sh versions/v5_warptile_bk16.cu)
// ===========================================================================
#include "judge.cuh"

// ---- Kernel 1: matmul + gate ----------------------------------------------
constexpr int BM = 128;              // output rows per block
constexpr int BN = 128;              // output cols per block
constexpr int BK = 16;               // k-step per shared-memory tile (P4: was 8)
constexpr int K1_THREADS = 256;      // 8 warps
constexpr int AS_LD = BM + 4;        // padded row length of the transposed X tile

// Warp tiling (new in v3). Change WM/WN to try other warp shapes, e.g.
// WM = 64, WN = 32 (gives WMITER = 4, WNITER = 1); the asserts check the rest.
constexpr int WM = 32;               // rows of the block tile owned by one warp
constexpr int WN = 64;               // cols of the block tile owned by one warp
constexpr int WARPS_N = BN / WN;     // 2 warps across, BM / WM = 4 warps down
constexpr int T_ROWS = 4;            // a warp's 32 threads as a 4 x 8 grid
constexpr int T_COLS = 8;
constexpr int TSUB = 4;              // each piece is 4 x 4 (one float4 each way)
constexpr int SUB_M = T_ROWS * TSUB; // 16 rows covered by the warp in one piece
constexpr int SUB_N = T_COLS * TSUB; // 32 cols covered by the warp in one piece
constexpr int WMITER = WM / SUB_M;   // 2 pieces down
constexpr int WNITER = WN / SUB_N;   // 2 pieces across
constexpr int TM = WMITER * TSUB;    // 8 outputs per thread (rows)
constexpr int TN = WNITER * TSUB;    // 8 outputs per thread (cols)

static_assert(N % BM == 0 && D % BN == 0 && D % BK == 0, "tile sizes must divide the problem");
// BK16 loading (from v2): each thread loads A_VECTORS float4 of X and
// B_VECTORS float4 of W per tile.
constexpr int A_VECTORS = BM * BK / (4 * K1_THREADS);   // 2
constexpr int B_VECTORS = BK * BN / (4 * K1_THREADS);   // 2
constexpr int A_ROW_STRIDE = K1_THREADS / (BK / 4);     // 64 rows between X loads
constexpr int B_K_STRIDE   = K1_THREADS / (BN / 4);     // 8 k-rows between W loads
static_assert(BK % 4 == 0 && BN % 4 == 0, "float4-aligned tile dimensions");
static_assert(BM * BK % (4 * K1_THREADS) == 0 && BK * BN % (4 * K1_THREADS) == 0,
              "each thread must load an equal number of float4 vectors");
static_assert(K1_THREADS % (BK / 4) == 0 && K1_THREADS % (BN / 4) == 0,
              "vector rounds must advance by whole rows");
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
__global__ void __launch_bounds__(K1_THREADS, 2)
matmul_gate_kernel(const float* __restrict__ X, const float* __restrict__ W,
                   const float* __restrict__ b, float* __restrict__ Z) {
    __shared__ __align__(16) float As[BK][AS_LD];   // X tile, transposed: As[k][row]
    __shared__ __align__(16) float Bs[BK][BN];      // W tile:             Bs[k][col]

    const int tid  = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid % 32;
    const int wr   = warp / WARPS_N;     // warp's row in the 4 x 2 warp grid
    const int wc   = warp % WARPS_N;     // warp's col
    const int tr   = lane / T_COLS;      // thread's row in the 4 x 8 grid (0..3)
    const int tc   = lane % T_COLS;      // thread's col (0..7)
    const int a_off = wr * WM + tr * TSUB;   // first row this thread uses (piece mi = 0)
    const int b_off = wc * WN + tc * TSUB;   // first col this thread uses (piece ni = 0)
    const int row0 = blockIdx.y * BM;
    const int col0 = blockIdx.x * BN;

    // Which float4s this thread loads for each tile (v2 BK16 scheme):
    // round q covers X rows a_row + q*64 and W k-rows b_k + q*8.
    const int a_row = tid / (BK / 4);    // 0..63   (row of the X tile, round 0)
    const int a_k4  = (tid % (BK / 4)) * 4;  // 0,4,8,12 (k offset inside the tile)
    const int b_k   = tid / (BN / 4);    // 0..7    (k-row of the W tile, round 0)
    const int b_c4  = (tid % (BN / 4)) * 4;  // 0..124 (column inside the tile)

    const float* Xp = X + (size_t)(row0 + a_row) * D + a_k4;
    const float* Wp = W + (size_t)b_k * D + col0 + b_c4;

    float acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;

    // Load both rounds of the first tile into registers.
    float4 a_next[A_VECTORS];
    float4 b_next[B_VECTORS];
#pragma unroll
    for (int q = 0; q < A_VECTORS; ++q)
        a_next[q] = *reinterpret_cast<const float4*>(Xp + (size_t)q * A_ROW_STRIDE * D);
#pragma unroll
    for (int q = 0; q < B_VECTORS; ++q)
        b_next[q] = *reinterpret_cast<const float4*>(Wp + (size_t)q * B_K_STRIDE * D);

    for (int k0 = 0; k0 < D; k0 += BK) {
        // Registers -> shared memory (X transposed; +4 padding avoids bank conflicts).
#pragma unroll
        for (int q = 0; q < A_VECTORS; ++q) {
            const int row = a_row + q * A_ROW_STRIDE;
            As[a_k4 + 0][row] = a_next[q].x;
            As[a_k4 + 1][row] = a_next[q].y;
            As[a_k4 + 2][row] = a_next[q].z;
            As[a_k4 + 3][row] = a_next[q].w;
        }
#pragma unroll
        for (int q = 0; q < B_VECTORS; ++q)
            *reinterpret_cast<float4*>(&Bs[b_k + q * B_K_STRIDE][b_c4]) = b_next[q];
        __syncthreads();

        // Prefetch the next tile into registers; the loads overlap the math below.
        if (k0 + BK < D) {
#pragma unroll
            for (int q = 0; q < A_VECTORS; ++q)
                a_next[q] = *reinterpret_cast<const float4*>(Xp + (size_t)q * A_ROW_STRIDE * D + k0 + BK);
#pragma unroll
            for (int q = 0; q < B_VECTORS; ++q)
                b_next[q] = *reinterpret_cast<const float4*>(Wp + (size_t)(k0 + BK + q * B_K_STRIDE) * D);
        }

#pragma unroll
        for (int k = 0; k < BK; ++k) {
            // Warp tiling: load this thread's pieces of the warp tile into registers.
            float ar[TM], br[TN];
#pragma unroll
            for (int mi = 0; mi < WMITER; ++mi) {
                const float4 a = *reinterpret_cast<const float4*>(&As[k][a_off + mi * SUB_M]);
                ar[mi * 4 + 0] = a.x; ar[mi * 4 + 1] = a.y; ar[mi * 4 + 2] = a.z; ar[mi * 4 + 3] = a.w;
            }
#pragma unroll
            for (int ni = 0; ni < WNITER; ++ni) {
                const float4 bv = *reinterpret_cast<const float4*>(&Bs[k][b_off + ni * SUB_N]);
                br[ni * 4 + 0] = bv.x; br[ni * 4 + 1] = bv.y; br[ni * 4 + 2] = bv.z; br[ni * 4 + 3] = bv.w;
            }
            // Same 8 x 8 outer product as v1: acc[mi*4 + r][ni*4 + c].
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = fmaf(ar[i], br[j], acc[i][j]);
        }
        __syncthreads();   // everyone done reading before the next tile is written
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
                z[j] = y / (1.0f + expf(-(y + bias[ni * 4 + j])));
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
        partial[(size_t)blockIdx.x * D + c] = s;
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

    matmul_gate_kernel<<<dim3(D / BN, N / BM), K1_THREADS>>>(in.X, in.W, in.b, Z);
    rownorm_partial_kernel<<<K2_BLOCKS, K2_THREADS>>>(Z, partial);
    finish_columns_kernel<<<D / 32, dim3(32, 8)>>>(partial, out);
}

int main() { return harness_main(run); }
