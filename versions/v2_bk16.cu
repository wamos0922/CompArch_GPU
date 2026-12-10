// ===========================================================================
// v2_bk16.cu -- P4 BK16 experiment by dy_seo, based on wamos v1_base.cu.
// Change: BK 8 -> 16; two float4 loads per thread for each input tile.
// Measurements and GPU details: see results/RESULTS.md and results/logs/.
//
// Pipeline (N = 16384, D = 1024, FP32):
//   1. Y = X * W            2. Z = Y * sigmoid(Y + b)
//   3. R = Z / max|row Z|   4. out[j] = sum_i R[i][j]
//
// 3 kernels, no memset, no atomics (5 kernels + memset in the naive code):
//   K1 matmul_gate_kernel : stages 1+2. 128x128 output tile per block,
//        8x8 outputs per thread in registers, shared-memory tiles (BK = 16),
//        float4 loads, next tile prefetched into registers while computing
//        the current one. Gate applied before storing, so Y never hits DRAM.
//   K2 rownorm_partial_kernel : stages 3+4 (part 1). One warp per row:
//        row max with warp shuffles, then Z * (1/max) added into per-column
//        partial sums kept in registers. R is never stored.
//   K3 finish_columns_kernel  : stages 4 (part 2). Adds the per-block
//        partial sums and OVERWRITES out, so out needs no memset and the
//        result is the same on every run (no atomics).
//
// Rules kept: only this file edited, no libraries, FP32 only, no cudaMalloc
// in run(), everything written inside run() every call, naive_* /
// baseline_run() not called. Sources and AI tools: see docs/REFERENCES.md.
//
// Build & run: scripts\run.bat versions\v2_bk16.cu   (Linux/WSL/Colab: ./scripts/run.sh versions/v2_bk16.cu)
// ===========================================================================
#include "judge.cuh"

// ---- Kernel 1: matmul + gate ----------------------------------------------
constexpr int BM = 128;              // output rows per block
constexpr int BN = 128;              // output cols per block
constexpr int BK = 16;                // k-step per shared-memory tile
constexpr int TM = 8;                // outputs per thread (rows)  = 2 groups of 4
constexpr int TN = 8;                // outputs per thread (cols)  = 2 groups of 4
constexpr int K1_THREADS = (BM / TM) * (BN / TN);   // 16 x 16 = 256
constexpr int AS_LD = BM + 4;        // padded row length of the transposed X tile

static_assert(N % BM == 0 && D % BN == 0 && D % BK == 0, "tile sizes must divide the problem");
constexpr int A_VECTORS = BM * BK / (4 * K1_THREADS);
constexpr int B_VECTORS = BK * BN / (4 * K1_THREADS);
static_assert(BK % 4 == 0 && BN % 4 == 0, "float4-aligned tile dimensions");
static_assert(BM * BK % (4 * K1_THREADS) == 0 && BK * BN % (4 * K1_THREADS) == 0,
              "each thread must load an equal number of float4 vectors");
static_assert(A_VECTORS == 2 && B_VECTORS == 2, "BK16 uses two float4 loads per input per thread");

// Each thread owns rows {ty*4 .. ty*4+3} and {64+ty*4 .. 64+ty*4+3} of the
// block tile, and the same pattern for columns with tx. Splitting the 8
// outputs into two groups of 4 that are 64 apart means the 16 threads that
// read a row of a shared tile read 64 consecutive floats -> no bank conflicts,
// and the final float4 stores of a warp are contiguous (coalesced).
__global__ void __launch_bounds__(K1_THREADS, 2)
matmul_gate_kernel(const float* __restrict__ X, const float* __restrict__ W,
                   const float* __restrict__ b, float* __restrict__ Z) {
    __shared__ __align__(16) float As[BK][AS_LD];   // X tile, transposed: As[k][row]
    __shared__ __align__(16) float Bs[BK][BN];      // W tile:             Bs[k][col]

    const int tid  = threadIdx.x;
    const int tx   = tid % 16;
    const int ty   = tid / 16;
    const int row0 = blockIdx.y * BM;
    const int col0 = blockIdx.x * BN;

    // Enumerate float4 vectors with tid + q * K1_THREADS, q = 0, 1.
    // X: four vectors per row; the second load covers rows 64..127.
    // W: 32 vectors per row; the second load covers k rows 8..15.
    const int a_row = tid / (BK / 4);
    const int a_k4  = (tid % (BK / 4)) * 4;
    const int b_k   = tid / (BN / 4);
    const int b_c4  = (tid % (BN / 4)) * 4;
    constexpr int A_ROW_STRIDE = K1_THREADS / (BK / 4);
    constexpr int B_K_STRIDE = K1_THREADS / (BN / 4);
    static_assert(K1_THREADS % (BK / 4) == 0 && K1_THREADS % (BN / 4) == 0,
                  "vector rounds must advance by whole rows");

    const float* Xp = X + (size_t)(row0 + a_row) * D + a_k4;
    const float* Wp = W + (size_t)b_k * D + col0 + b_c4;

    float acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;

    // Load both vector rounds for the first tile into registers.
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
            const float4 a0 = *reinterpret_cast<const float4*>(&As[k][ty * 4]);
            const float4 a1 = *reinterpret_cast<const float4*>(&As[k][64 + ty * 4]);
            const float4 b0 = *reinterpret_cast<const float4*>(&Bs[k][tx * 4]);
            const float4 b1 = *reinterpret_cast<const float4*>(&Bs[k][64 + tx * 4]);
            const float ar[TM] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const float br[TN] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = fmaf(ar[i], br[j], acc[i][j]);
        }
        __syncthreads();   // everyone done reading before the next tile is written
    }

    // Epilogue: gate z = y * sigmoid(y + b) = y / (1 + exp(-(y + b))), stored as float4.
    float bias[TN];
#pragma unroll
    for (int g = 0; g < 2; ++g)
#pragma unroll
        for (int j = 0; j < 4; ++j) bias[g * 4 + j] = b[col0 + g * 64 + tx * 4 + j];

#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int row = row0 + (i / 4) * 64 + ty * 4 + (i % 4);
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            float z[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float y = acc[i][g * 4 + j];
                z[j] = y / (1.0f + expf(-(y + bias[g * 4 + j])));
            }
            *reinterpret_cast<float4*>(&Z[(size_t)row * D + col0 + g * 64 + tx * 4]) =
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
